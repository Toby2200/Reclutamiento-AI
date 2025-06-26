from flask import Flask, request, jsonify, render_template, send_file, redirect
import os
import json
import PyPDF2
import docx
from datetime import datetime
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import openai
from transformers import pipeline
import logging
from werkzeug.utils import secure_filename
import uuid
from dotenv import load_dotenv
from auth import AuthManager
from mongo import get_company_data, save_company_data
from auth_decorators import require_auth, require_admin

app = Flask(__name__)

auth_manager = AuthManager()
app.config['AUTH_MANAGER'] = auth_manager 

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('data', exist_ok=True)

class SmartRecruitmentAI:
    def __init__(self):
        self.job_data_list = []
        self.candidates = []
        self.vectorizer = TfidfVectorizer(stop_words='spanish', max_features=1000, ngram_range=(1,2))
        self.setup_ai_models()
        self.load_data_from_disk()  # ✅ cargar si existen
    
    def load_data_from_disk(self):
        try:
            self.job_data_list = []
            self.candidates = []
            # Esto solo mantiene compatibilidad con data vieja, pero el sistema actual ya usa archivos por empresa
            logger.info("Modo multiempresa: los datos se cargan dinámicamente por empresa.")
        except Exception as e:
            logger.error(f"Error cargando datos persistidos: {e}")

    def get_top_skills_analysis(self):
        all_skills = []
        for candidate in self.candidates:
            all_skills.extend(candidate.get('candidate_analysis', {}).get('habilidades_tecnicas', []))
        from collections import Counter
        return dict(Counter(all_skills).most_common(10))

    def get_recommendations_summary(self):
        recommendations = []
        for candidate in self.candidates:
            for match in candidate.get("mejores_puestos", []):
                recommendations.append(match.get("match_result", {}).get("recommendation", ""))
        from collections import Counter
        return dict(Counter(recommendations))
        
    def setup_ai_models(self):
        """Configurar modelos de IA"""
        try:
            # Usar OpenAI GPT para análisis inteligente
            openai.api_key = os.getenv('OPENAI_API_KEY')
            
            # Modelo local para embeddings
            self.embedder = pipeline("feature-extraction", model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            logger.info("Modelos AI configurados")
        except Exception as e:
            logger.error(f"Error configurando modelos: {e}")
            self.embedder = None

    def extract_text_from_file(self, file_path):
        """Extraer texto de archivos"""
        try:
            if file_path.endswith('.pdf'):
                with open(file_path, 'rb') as file:
                    return "\n".join([page.extract_text() for page in PyPDF2.PdfReader(file).pages])
            elif file_path.endswith('.docx'):
                return "\n".join([p.text for p in docx.Document(file_path).paragraphs])
            elif file_path.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as file:
                    return file.read()
        except Exception as e:
            logger.error(f"Error extrayendo texto: {e}")
            return ""

    def smart_extract_info(self, text, info_type):
        """Extracción inteligente usando IA"""
        prompts = {
            'job_analysis': f"""
            Analiza esta descripción de trabajo y extrae la información en formato JSON:
            {{
                "puesto": "título del puesto",
                "resumen": "descripción breve",
                "responsabilidades": ["lista de responsabilidades"],
                "requisitos": ["requisitos técnicos y experiencia"],
                "habilidades": ["habilidades técnicas requeridas"],
                "años_experiencia": número,
                "educacion_requerida": "nivel educativo",
                "sector": "sector de la industria",
                "nivel_puesto": "junior/mid/senior/gerencial",
                "keywords": ["palabras clave técnicas"]
            }}
            
            Texto: {text[:2000]}
            """,
            
            'resume_analysis': f"""
            Analiza este CV y extrae la información en formato JSON:
            {{
                "nombre": "nombre completo",
                "email": "email",
                "telefono": "teléfono",
                "resumen_profesional": "resumen del perfil",
                "años_experiencia": número total de años,
                "educacion": ["títulos académicos"],
                "nivel_educativo": "bachillerato/técnico/licenciatura/maestría/doctorado",
                "experiencia": [
                    {{"empresa": "nombre", "puesto": "cargo", "periodo": "fechas", "descripcion": "funciones"}}
                ],
                "habilidades_tecnicas": ["lista de habilidades técnicas"],
                "habilidades_blandas": ["lista de habilidades blandas"],
                "certificaciones": ["certificaciones"],
                "idiomas": ["idiomas"],
                "sectores_experiencia": ["sectores donde ha trabajado"],
                "keywords": ["palabras clave del perfil"]
            }}
            
            Texto: {text[:2000]}
            """
        }
        
        try:
            # Si tienes OpenAI configurado, usa GPT
            if hasattr(openai, 'api_key') and openai.api_key:
                response = openai.ChatCompletion.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompts[info_type]}],
                    temperature=0.1
                )
                return json.loads(response.choices[0].message.content)
        except:
            pass
        
        # Fallback a método híbrido (regex + heurísticas)
        return self.hybrid_extraction(text, info_type)

    def hybrid_extraction(self, text, info_type):
        """Método híbrido cuando no hay acceso a GPT"""
        if info_type == 'job_analysis':
            return self.extract_job_smart(text)
        else:
            return self.extract_resume_smart(text)

    def extract_job_smart(self, text):
        """Extracción inteligente de información del trabajo"""
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        # Usar TF-IDF para encontrar términos importantes
        try:
            tfidf = self.vectorizer.fit_transform([text])
            keywords = [self.vectorizer.get_feature_names_out()[i] 
                       for i in tfidf.toarray()[0].argsort()[-20:][::-1]]
        except:
            keywords = []

        # Detectar título del puesto (primera línea significativa)
        puesto = next((line for line in lines[:3] if 5 < len(line) < 100), "Puesto no especificado")
        
        # Extraer experiencia requerida
        exp_match = re.search(r'(\d+)[-\s]*(?:años?|years?)', text.lower())
        años_exp = int(exp_match.group(1)) if exp_match else 0
        
        # Detectar nivel del puesto
        text_lower = text.lower()
        if any(w in text_lower for w in ['senior', 'lead', 'principal']):
            nivel = 'senior'
        elif any(w in text_lower for w in ['junior', 'trainee', 'entry']):
            nivel = 'junior'
        elif any(w in text_lower for w in ['manager', 'director', 'jefe']):
            nivel = 'gerencial'
        else:
            nivel = 'mid'

        # Detectar sector
        sector_map = {
            'tecnología': ['software', 'tech', 'desarrollo', 'IT'],
            'finanzas': ['banco', 'financiero', 'fintech'],
            'salud': ['hospital', 'médico', 'salud'],
            'educación': ['universidad', 'educación'],
            'retail': ['ventas', 'comercio', 'retail']
        }
        
        sector = 'general'
        for s, keywords_list in sector_map.items():
            if any(k in text_lower for k in keywords_list):
                sector = s
                break

        return {
            'puesto': puesto,
            'resumen': ' '.join(lines[:3]),
            'años_experiencia': años_exp,
            'nivel_puesto': nivel,
            'sector': sector,
            'keywords': keywords,
            'habilidades': self.extract_skills_from_text(text),
            'educacion_requerida': self.extract_education_requirement(text)
        }

    def extract_resume_smart(self, text):
        """Extracción inteligente de información del CV"""
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        # Extraer información básica con regex mejorado
        email = self.extract_with_regex(text, r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        telefono = self.extract_with_regex(text, r'[\+]?[\d\s\-\(\)]{8,15}')
        
        # Nombre (primera línea que parece nombre)
        nombre = next((line for line in lines[:3] 
                      if re.match(r'^[A-Za-záéíóúÁÉÍÓÚñÑ\s]{3,50}$', line) and '@' not in line), 
                     "No especificado")

        # Calcular años de experiencia
        current_year = datetime.now().year
        years_found = re.findall(r'\b(19|20)\d{2}\b', text)
        if len(years_found) >= 2:
            years = sorted([int(y) for y in years_found])
            años_exp = current_year - years[0] if years[0] > 1990 else 0
        else:
            años_exp = 0

        # Detectar nivel educativo
        edu_text = text.lower()
        if any(w in edu_text for w in ['doctorado', 'phd']):
            nivel_edu = 'doctorado'
        elif any(w in edu_text for w in ['maestría', 'master', 'mba']):
            nivel_edu = 'maestría'
        elif any(w in edu_text for w in ['licenciatura', 'ingeniería', 'bachelor']):
            nivel_edu = 'licenciatura'
        elif any(w in edu_text for w in ['técnico', 'tecnólogo']):
            nivel_edu = 'técnico'
        else:
            nivel_edu = 'bachillerato'

        return {
            'nombre': nombre,
            'email': email,
            'telefono': telefono,
            'años_experiencia': años_exp,
            'nivel_educativo': nivel_edu,
            'habilidades_tecnicas': self.extract_skills_from_text(text),
            'sectores_experiencia': self.detect_work_sectors(text),
            'keywords': self.extract_keywords_tfidf(text)
        }

    def extract_with_regex(self, text, pattern):
        """Extraer usando regex con fallback"""
        match = re.search(pattern, text)
        return match.group(0) if match else ""

    def extract_skills_from_text(self, text):
        """Extraer habilidades técnicas del texto"""
        common_skills = [
            'python', 'java', 'javascript', 'react', 'angular', 'vue', 'node.js', 'express',
            'html', 'css', 'sql', 'mysql', 'postgresql', 'mongodb', 'redis',
            'docker', 'kubernetes', 'aws', 'azure', 'gcp', 'git', 'jenkins',
            'django', 'flask', 'spring', 'laravel', 'php', 'c#', 'c++',
            'tableau', 'power bi', 'excel', 'photoshop', 'figma', 'autocad'
        ]
        
        text_lower = text.lower()
        return [skill for skill in common_skills if skill in text_lower]

    def detect_work_sectors(self, text):
        """Detectar sectores de experiencia"""
        sectors = {
            'tecnología': ['software', 'tech', 'desarrollo', 'programación'],
            'finanzas': ['banco', 'financiero', 'contabilidad'],
            'salud': ['hospital', 'clínica', 'médico'],
            'educación': ['universidad', 'colegio', 'educación'],
            'retail': ['ventas', 'comercio', 'tienda']
        }
        
        text_lower = text.lower()
        detected = []
        for sector, keywords in sectors.items():
            if any(k in text_lower for k in keywords):
                detected.append(sector)
        return detected

    def extract_education_requirement(self, text):
        """Extraer requisito de educación"""
        edu_text = text.lower()
        if any(w in edu_text for w in ['doctorado', 'phd']):
            return 'doctorado'
        elif any(w in edu_text for w in ['maestría', 'master']):
            return 'maestría'
        elif any(w in edu_text for w in ['licenciatura', 'ingeniería']):
            return 'licenciatura'
        elif any(w in edu_text for w in ['técnico']):
            return 'técnico'
        return 'bachillerato'

    def extract_keywords_tfidf(self, text):
        """Extraer keywords usando TF-IDF"""
        try:
            tfidf = self.vectorizer.fit_transform([text])
            feature_names = self.vectorizer.get_feature_names_out()
            scores = tfidf.toarray()[0]
            top_indices = scores.argsort()[-15:][::-1]
            return [feature_names[i] for i in top_indices if scores[i] > 0]
        except:
            return []

    def calculate_semantic_similarity(self, text1, text2):
        """Calcular similitud semántica"""
        try:
            if self.embedder:
                emb1 = np.mean(self.embedder(text1[:512])[0], axis=0)
                emb2 = np.mean(self.embedder(text2[:512])[0], axis=0)
                return float(cosine_similarity([emb1], [emb2])[0][0])
        except:
            pass
        
        # Fallback: similitud basada en TF-IDF
        try:
            vectors = self.vectorizer.fit_transform([text1, text2])
            return float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0])
        except:
            return 0.5

    def smart_match_candidate(self, candidate, job):
        try:
            # Definir los pesos (personalizados por puesto si existen)
            default_weights = {'semantic': 0.25, 'skills': 0.30, 'experience': 0.25, 'education': 0.10, 'sector': 0.10}
            weights = job.get("weights") or default_weights
            weights = {k: weights.get(k, default_weights[k]) for k in default_weights}

            # 1. Similitud semántica
            job_text = job["analisis"].get("texto_completo", "")
            candidate_text = candidate.get("texto_completo", "")
            semantic_score = self.calculate_semantic_similarity(job_text, candidate_text) * 100

            # 2. Habilidades técnicas
            job_skills = set(skill.lower() for skill in job["analisis"].get("habilidades", []))
            candidate_skills = set(skill.lower() for skill in candidate.get("habilidades_tecnicas", []))
            skills_score = len(job_skills & candidate_skills) / max(len(job_skills), 1) * 100

            # 3. Años de experiencia
            required_exp = job["analisis"].get("años_experiencia", 0)
            candidate_exp = candidate.get("años_experiencia", 0)
            if required_exp == 0:
                experience_score = 80
            elif candidate_exp >= required_exp:
                experience_score = 100
            elif candidate_exp >= required_exp * 0.7:
                experience_score = 80
            else:
                experience_score = 40

            # 4. Nivel educativo
            edu_levels = {'bachillerato': 1, 'técnico': 2, 'licenciatura': 3, 'maestría': 4, 'doctorado': 5}
            required_edu = edu_levels.get(job["analisis"].get("educacion_requerida", 'bachillerato').lower(), 1)
            candidate_edu = edu_levels.get(candidate.get("nivel_educativo", 'bachillerato').lower(), 1)
            education_score = min(1.0, candidate_edu / required_edu) * 100

            # 5. Sector
            job_sector = job["analisis"].get("sector", "general").lower()
            candidate_sectors = [s.lower() for s in candidate.get("sectores_experiencia", [])]
            sector_score = 100 if job_sector in candidate_sectors or job_sector == "general" else 50

            # Total con pesos
            scores = {
                "semantic": semantic_score,
                "skills": skills_score,
                "experience": experience_score,
                "education": education_score,
                "sector": sector_score
            }

            total_score = sum(scores[k] * weights[k] for k in scores)

            # Recomendación básica
            if total_score >= 85:
                rec = "Excelente candidato - Altamente recomendado"
            elif total_score >= 70:
                rec = "Buen candidato"
            elif total_score >= 50:
                rec = "Puede considerarse"
            else:
                rec = "No recomendado"

            return {
                "total_score": round(total_score, 2),
                "details": scores,
                "recommendation": rec,
                "strengths": self.identify_strengths(scores),
                "weaknesses": self.identify_weaknesses(scores)
            }

        except Exception as e:
            return {
                "total_score": 0,
                "details": {},
                "recommendation": "Error al evaluar candidato",
                "error": str(e)
            }


    def get_recommendation(self, score):
        """Generar recomendación"""
        if score >= 85: return "Candidato excepcional - Contratar inmediatamente"
        elif score >= 75: return "Excelente candidato - Altamente recomendado"
        elif score >= 65: return "Buen candidato - Recomendado para entrevista"
        elif score >= 50: return "Candidato promedio - Considerar"
        else: return "Por debajo del perfil - No recomendado"

    def identify_strengths(self, scores):
        """Identificar fortalezas del candidato"""
        strengths = []
        if scores.get('skills', 0) >= 80: strengths.append("Excelentes habilidades técnicas")
        if scores.get('experience', 0) >= 80: strengths.append("Experiencia sólida")
        if scores.get('education', 0) >= 90: strengths.append("Educación superior al requerido")
        if scores.get('semantic', 0) >= 70: strengths.append("Perfil muy alineado al puesto")
        return strengths

    def identify_weaknesses(self, scores):
        """Identificar áreas de mejora"""
        weaknesses = []
        if scores.get('skills', 0) < 50: weaknesses.append("Habilidades técnicas limitadas")
        if scores.get('experience', 0) < 60: weaknesses.append("Experiencia insuficiente")
        if scores.get('education', 0) < 70: weaknesses.append("Educación por debajo del requerido")
        return weaknesses

# Instancia global
recruitment_ai = SmartRecruitmentAI()
auth_manager = AuthManager()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login')
def login_page():
    return render_template('login.html')

@app.route('/admin/users')
@require_auth
@require_admin
def users_page():
    return render_template('users.html')


import uuid

@app.route('/upload_job', methods=['POST'])
@require_auth
@require_admin
def upload_job():
    try:
        company_id = request.current_user['company_id']

        if 'job_file' not in request.files:
            return jsonify({'error': 'No se encontró archivo'}), 400

        file = request.files['job_file']
        if file.filename == '':
            return jsonify({'error': 'No se seleccionó archivo'}), 400

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        job_text = recruitment_ai.extract_text_from_file(file_path)
        job_analysis = recruitment_ai.smart_extract_info(job_text, 'job_analysis')
        job_analysis["texto_completo"] = job_text  # Guardar texto completo

        weights = {}
        for k in ['semantic', 'skills', 'experience', 'education', 'sector']:
            v = request.form.get(f'weights[{k}]')
            if v:
                try:
                    weights[k] = float(v)
                except:
                    continue

        job_entry = {
            "id": str(uuid.uuid4()),
            "nombre_archivo": filename,
            "analisis": job_analysis,
            "weights": weights
        }

        # Guardar en data/companies/<company_id>/job_data_list.json
        job_list = get_company_data(company_id, 'job_data_list')
        job_list.append(job_entry)
        save_company_data(company_id, 'job_data_list', job_list)

        job_entry.pop("_id", None)

        return jsonify({
            'success': True,
            'job': job_entry,
            'total_puestos': len(job_list),
            'message': 'Puesto agregado exitosamente'
        })

    except Exception as e:
        logger.error(f"Error en upload_job: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/upload_resumes', methods=['POST'])
@require_auth
def upload_resumes():
    try:
        company_id = request.current_user['company_id']

        files = request.files.getlist('resume_files')
        if not files:
            return jsonify({'error': 'No se recibieron archivos'}), 400

        candidate_entries = []

        job_list = get_company_data(company_id, 'job_data_list')

        for file in files:
            filename = secure_filename(file.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(path)
            text = recruitment_ai.extract_text_from_file(path)
            info = recruitment_ai.smart_extract_info(text, 'resume_analysis')
            info["texto_completo"] = text

            entry = {
                "id": str(uuid.uuid4()),
                "nombre_archivo": filename,
                "candidate_analysis": info
            }

            entry["mejores_puestos"] = []
            for job in job_list:
                resultado = recruitment_ai.smart_match_candidate(info, job)
                entry["mejores_puestos"].append({
                    "puesto_id": job["id"],
                    "puesto_nombre": job["analisis"].get("puesto", job["nombre_archivo"]),
                    "score": resultado["total_score"],
                    "match_result": resultado
                })
            entry["mejores_puestos"].sort(key=lambda r: r["score"], reverse=True)

            candidate_entries.append(entry)

        # Guardar en data/companies/<company_id>/candidates.json
        save_company_data(company_id, 'candidates', candidate_entries)

        for c in candidate_entries:
            c.pop("_id", None)

        return jsonify({
            'success': True,
            'candidates': candidate_entries
        })

    except Exception as e:
        logger.error(f"Error en upload_resumes: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_results')
@require_auth
def get_results():
    try:
        if not recruitment_ai.candidates:
            return jsonify({'error': 'No hay candidatos analizados'}), 400

        all_scores = [m["score"] for c in recruitment_ai.candidates for m in c["mejores_puestos"]]

        for p in recruitment_ai.job_data_list:
            p.pop('_id', None)

        for c in recruitment_ai.candidates:
            c.pop('_id', None)

        return jsonify({
            'puestos': recruitment_ai.job_data_list,
            'candidatos': recruitment_ai.candidates,
            'total_candidatos': len(recruitment_ai.candidates),
            'analytics': {
                'promedio_scores': round(np.mean(all_scores), 2) if all_scores else 0,
                'top_skills': recruitment_ai.get_top_skills_analysis(),
                'recomendaciones': recruitment_ai.get_recommendations_summary()
            }
        })
        
    except Exception as e:
        logger.error(f"Error en get_results: {e}")
        return jsonify({'error': str(e)}), 500

# Métodos adicionales para analytics

@app.route('/download_report')
@require_auth
def download_report():
    try:
        report_path = 'data/reporte_reclutamiento.json'
        report_data = {
            "puestos": recruitment_ai.job_data_list,
            "candidatos": recruitment_ai.candidates
        }

        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)

        return send_file(report_path, as_attachment=True)

    except Exception as e:
        logger.error(f"Error al descargar reporte: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/reset')
@require_auth
@require_admin
def reset():
    try:
        company_id = request.current_user['company_id']

        recruitment_ai.job_data_list = []
        recruitment_ai.candidates = []

        # Borrar archivos subidos
        for filename in os.listdir(app.config['UPLOAD_FOLDER']):
            if filename != '.gitkeep':
                os.remove(os.path.join(app.config['UPLOAD_FOLDER'], filename))

        # Borrar datos específicos de la empresa
        save_company_data(company_id, 'job_data_list', [])
        save_company_data(company_id, 'candidates', [])

        return jsonify({'success': True, 'message': 'Sistema reiniciado para la empresa actual'})
    except Exception as e:
        logger.error(f"Error en reset: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/job_results/<job_id>')
@require_auth
def job_results(job_id):
    try:
        company_id = request.current_user['company_id']
        
        # 🔁 Cargar puestos reales desde el archivo de la empresa
        job_list = get_company_data(company_id, 'job_data_list')
        candidates = get_company_data(company_id, 'candidates')

        job = next((j for j in job_list if j["id"] == job_id), None)
        if not job:
            return jsonify({'error': 'Puesto no encontrado'}), 404

        resultados = []
        for c in candidates:
            match = next((m for m in c.get("mejores_puestos", []) if m["puesto_id"] == job_id), None)
            if match:
                resultados.append({
                    'nombre': c["candidate_analysis"]["nombre"],
                    'email': c["candidate_analysis"].get("email", ""),
                    'score': match["score"],
                    'recomendacion': match["match_result"]["recommendation"]
                })

        resultados = sorted(resultados, key=lambda r: r["score"], reverse=True)

        job.pop('_id', None)

        return jsonify({
            'job': job,
            'resultados': resultados
        })

    except Exception as e:
        logger.error(f"Error en job_results: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/register_company', methods=['POST'])
def register_company():
    data = request.get_json()
    success, result = auth_manager.register_company(data)
    if success:
        return jsonify({'success': True, 'data': result})
    return jsonify({'success': False, 'error': result}), 400

@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json()
    email = data.get('email')
    password = data.get('password')

    if not email or not password:
        return jsonify({'success': False, 'error': 'Email y contraseña requeridos'}), 400

    success, result = auth_manager.login_user(email, password)
    if success:
        return jsonify({'success': True, 'data': result})
    else:
        return jsonify({'success': False, 'error': result}), 401

@app.route('/api/logout', methods=['POST'])
@require_auth
def api_logout():
    token = request.headers.get('Authorization').split()[1]
    success, msg = auth_manager.logout_user(token)
    return jsonify({'success': success, 'message': msg})

@app.route('/api/add_user', methods=['POST'])
@require_auth
@require_admin
def api_add_user():
    data = request.get_json()
    token = request.headers.get('Authorization').split()[1]
    success, result = auth_manager.add_user_to_company(token, data)
    if success:
        return jsonify({'success': True, 'data': result})
    else:
        return jsonify({'success': False, 'error': result})
    
@app.route('/api/company_users')
@require_auth
@require_admin
def api_company_users():
    company_id = request.current_user['company_id']
    users = auth_manager.get_company_users(company_id)
    return jsonify({'success': True, 'users': users})

@app.route('/admin/users')
@require_auth
@require_admin
def admin_users_page():
    return render_template('users.html')

@app.route('/api/validate_token')
def validate_token():
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    if not token or not auth_manager.is_token_valid(token):
        return jsonify({'valid': False}), 401
    return jsonify({'valid': True})

@app.route('/api/init')
@require_auth
def api_init():
    try:
        company_id = request.current_user['company_id']
        jobs = get_company_data(company_id, 'job_data_list')
        candidates = get_company_data(company_id, 'candidates')

        for j in jobs:
            j.pop('_id', None)
        for c in candidates:
            c.pop('_id', None)
            
        return jsonify({
            'puestos': jobs,
            'candidatos': candidates
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)