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
from mongo import get_company_data, save_company_data, get_collection
from auth_decorators import require_auth, require_admin
import requests
from datetime import datetime, timezone
from io import BytesIO
from utils.email_utils import enviar_correo

app = Flask(__name__)

auth_manager = AuthManager()
app.config['AUTH_MANAGER'] = auth_manager 

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SmartRecruitmentAI:
    def __init__(self):
        self.logger = logging.getLogger(__name__)  # ✅ Añadir esta línea
        self.job_data_list = []
        self.candidates = []
        self.vectorizer = TfidfVectorizer(stop_words='spanish', max_features=1000, ngram_range=(1,2))
        self.setup_ai_models()
        self.load_data_from_disk()
    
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
            self.embedder = pipeline(
                "feature-extraction",
                model="./models/paraphrase-multilingual-MiniLM-L12-v2",  # ruta local
                tokenizer="./models/paraphrase-multilingual-MiniLM-L12-v2",
                local_files_only=True
            )
            logger.info("Modelos AI configurados")
        except Exception as e:
            logger.error(f"Error configurando modelos: {e}")
            self.embedder = None

    def extract_text_from_file(self, file):
        try:
            filename = file.filename.lower()
            if filename.endswith('.pdf'):
                reader = PyPDF2.PdfReader(file.stream)
                return "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
            elif filename.endswith('.docx'):
                doc = docx.Document(file.stream)
                return "\n".join([p.text for p in doc.paragraphs])
            elif filename.endswith('.txt'):
                return file.read().decode('utf-8')
        except Exception as e:
            logger.error(f"Error extrayendo texto: {e}")
            return ""

    def analyze_with_local_model(self, text, info_type):
        """Analiza texto usando Hugging Face por defecto si es corto, o como fallback si Ollama falla"""
        word_count = len(text.split())

        if word_count < 69:
            self.logger.info("✅ Usando modelo Hugging Face por texto corto")
            summarizer = pipeline(
                "summarization",
                model="./models/xlsum",  # ruta local donde descargaste el modelo
                tokenizer="./models/xlsum",
                local_files_only=True
            )
            resumen = summarizer(text[:1024], max_length=256, do_sample=False)[0]["summary_text"]
            return {
                "resumen_profesional": resumen,
                "habilidades_tecnicas": self.extract_skills_from_text(text),
                "años_experiencia": self.extract_resume_smart(text).get("años_experiencia", 0),
                "nivel_educativo": self.extract_resume_smart(text).get("nivel_educativo", "bachillerato"),
                "keywords": self.extract_keywords_tfidf(text),
                "sectores_experiencia": self.detect_work_sectors(text),
                "nombre": self.extract_resume_smart(text).get("nombre", ""),
                "email": self.extract_resume_smart(text).get("email", ""),
                "telefono": self.extract_resume_smart(text).get("telefono", "")
            }

        # ✅ Texto largo: primero intentar con modelo local Gemma
        self.logger.info("✅ Usando modelo local Gemma:2b vía Ollama")
        prompt = self.build_prompt_for(info_type, text[:3000])
        try:
            self.logger.info(f"📨 Prompt enviado a Gemma:\n{prompt}")
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": "gemma:2b", "prompt": prompt, "stream": False}
            )

            if response.status_code != 200:
                self.logger.error(f"❌ Ollama respondió con código {response.status_code}")
                self.logger.error(f"Respuesta de Ollama: {response.text}")
                raise Exception("Respuesta inválida de Ollama")

            result_json = response.json()
            result = result_json.get("response", "")

            if result.strip().startswith("```json"):
                result = result.strip().removeprefix("```json").removesuffix("```").strip()

            parsed = json.loads(result)

            # ⚠️ Fallback automático si la respuesta es vacía o inútil
            if not any(parsed.values()) or all(v in ("", [], 0) for v in parsed.values()):
                self.logger.warning("⚠️ Respuesta de Gemma:2b fue vacía o incompleta. Usando Hugging Face como fallback.")
                return self.hybrid_extraction(text, info_type)

            return parsed

        except Exception as e:
            self.logger.error(f"❌ Error usando Gemma:2b con Ollama: {e}")
            self.logger.info("🔁 Usando Hugging Face como último recurso")
            return self.hybrid_extraction(text, info_type)

    def smart_extract_info(self, text, info_type):
        """
        Extracción inteligente con revisión secundaria de Hugging Face si se usa Ollama.
        Prioriza Ollama pero rellena campos faltantes con Hugging Face.
        Usa OpenAI solo si FORZADO vía FORCE_OPENAI=true
        """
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

        usar_openai = os.getenv("FORCE_OPENAI", "false").lower() == "true"
        data = {}

        try:
            if usar_openai and openai.api_key:
                from openai import OpenAI
                client = OpenAI()
                self.logger.info("🧠 Usando GPT-3.5 de OpenAI (forzado por config)")
                response = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompts[info_type]}],
                    temperature=0.1
                )
                data = json.loads(response.choices[0].message.content)

            else:
                # 🧠 Modelo local (Gemma 2B vía Ollama por defecto)
                self.logger.info("🧠 Usando modelo local por defecto (Ollama o HF)")
                data = self.analyze_with_local_model(text, info_type)

                # 🧩 Revisión secundaria con Hugging Face si el modelo principal fue Ollama
                data_hf = self.hybrid_extraction(text, info_type)

                # 🔁 Completar campos faltantes
                for k, v in data_hf.items():
                    if k not in data or data[k] in (None, '', [], {}, 0):
                        data[k] = v
                    elif k == "años_experiencia":
                        if not isinstance(data[k], int) or data[k] <= 0:
                            data[k] = v

        except Exception as e:
            self.logger.error(f"❌ Error en smart_extract_info: {e}")
            self.logger.info("🔁 Usando método híbrido como respaldo")
            data = self.hybrid_extraction(text, info_type)

        # ✅ Asegurar que siempre existan los campos mínimos para mostrar en la interfaz
        obligatorio = [
            "nombre", "email", "telefono", "resumen_profesional",
            "años_experiencia", "nivel_educativo", "habilidades_tecnicas",
            "sectores_experiencia", "idiomas"
        ]
        for campo in obligatorio:
            if campo not in data:
                data[campo] = "" if isinstance(campo, str) else []
            elif data[campo] is None:
                data[campo] = "" if isinstance(data[campo], str) else []

        return data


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

            # 1. Similitud semántica con Hugging Face
            job_text = job["analisis"].get("texto_completo", "")
            candidate_text = candidate.get("texto_completo", "")
            self.logger.info("🔍 Usando Hugging Face para similitud semántica entre CV y puesto")

            semantic_score = self.match_with_huggingface(candidate_text, job_text).get("puntaje", 0)

            # 2. Habilidades técnicas
            job_skills = set(skill.lower() for skill in job["analisis"].get("habilidades", []))
            candidate_skills = set(skill.lower() for skill in candidate.get("habilidades_tecnicas", []))
            skills_score = len(job_skills & candidate_skills) / max(len(job_skills), 1) * 100

            # 3. Años de experiencia
            required_exp = job["analisis"].get("años_experiencia", 0)
            try:
                candidate_exp = int(candidate.get("años_experiencia", 0) or 0)
            except:
                candidate_exp = 0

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
            self.logger.error(f"❌ Error en smart_match_candidate: {e}")
            return {
                "total_score": 0,
                "details": {},
                "recommendation": "Error al evaluar candidato",
                "error": str(e)
            }
    
    def match_with_huggingface(self, cv_text, job_text):
        """Calcula similitud semántica usando Hugging Face (transformers)"""
        try:
            from sentence_transformers import SentenceTransformer, util

            model = SentenceTransformer("./models/paraphrase-MiniLM-L6-v2")
            embeddings = model.encode([cv_text, job_text], convert_to_tensor=True)

            similarity = util.pytorch_cos_sim(embeddings[0], embeddings[1]).item()
            puntaje = round(similarity * 100, 2)

            return {"puntaje": puntaje}

        except Exception as e:
            self.logger.error(f"❌ Error en match_with_huggingface: {e}")
            return {"puntaje": 0}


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
    
    def build_prompt_for(self, info_type, text):
        if info_type == 'job_analysis':
            return f"""
    Eres un experto en recursos humanos. Analiza la siguiente descripción de puesto y responde en JSON:

    {{
    "puesto": "",
    "resumen": "",
    "responsabilidades": [],
    "requisitos": [],
    "habilidades": [],
    "años_experiencia": 0,
    "educacion_requerida": "",
    "sector": "",
    "nivel_puesto": "",
    "keywords": []
    }}

    Texto: {text}
    """
        else:
            return f"""
    Eres un experto en reclutamiento. Analiza el siguiente CV y responde en JSON:

    {{
    "nombre": "",
    "email": "",
    "telefono": "",
    "resumen_profesional": "",
    "años_experiencia": 0,
    "educacion": [],
    "nivel_educativo": "",
    "experiencia": [],
    "habilidades_tecnicas": [],
    "habilidades_blandas": [],
    "certificaciones": [],
    "idiomas": [],
    "sectores_experiencia": [],
    "keywords": []
    }}

    Texto: {text}
    """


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
        job_text = recruitment_ai.extract_text_from_file(file)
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

@app.route('/api/delete_job', methods=['POST'])
@require_auth
def delete_job():
    try:
        company_id = request.current_user['company_id']
        data = request.get_json()
        job_id = data.get("job_id")

        if not job_id:
            return jsonify({'success': False, 'error': 'ID de puesto requerido'}), 400

        jobs = get_company_data(company_id, 'job_data_list')
        updated_jobs = [j for j in jobs if j["id"] != job_id]

        if len(jobs) == len(updated_jobs):
            return jsonify({'success': False, 'error': 'No se encontró el puesto'}), 404

        save_company_data(company_id, 'job_data_list', updated_jobs)
        return jsonify({'success': True, 'message': 'Puesto eliminado correctamente'})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/upload_resumes', methods=['POST'])
@require_auth
def upload_resumes():
    try:
        company_id = request.current_user['company_id']
        files = request.files.getlist('resume_files')
        if not files:
            return jsonify({'error': 'No se recibieron archivos'}), 400

        job_list = get_company_data(company_id, 'job_data_list')
        collection = get_collection(company_id, 'candidates')

        puestos_seleccionados_json = request.form.get('puestos_seleccionados')
        if not puestos_seleccionados_json:
            return jsonify({'error': 'Debes seleccionar al menos un puesto'}), 400

        try:
            selected_job_ids = json.loads(puestos_seleccionados_json)
        except Exception as e:
            logger.error(f"❌ Error al procesar puestos seleccionados: {e}")
            return jsonify({'error': 'Formato inválido de puestos seleccionados'}), 400

        if not selected_job_ids:
            return jsonify({'error': 'Debes seleccionar al menos un puesto'}), 400

        selected_jobs = [job for job in job_list if job['id'] in selected_job_ids]

        uploaded_candidates = []

        for file in files:
            unique_filename = f"{uuid.uuid4()}_{secure_filename(file.filename)}"
            text = recruitment_ai.extract_text_from_file(file)
            info = recruitment_ai.smart_extract_info(text, 'resume_analysis')
            info["texto_completo"] = text

            print("✅ Resultado final del análisis del CV:", info)

            entry = {
                "id": str(uuid.uuid4()),
                "nombre_archivo": unique_filename,
                "candidate_analysis": info,
                "fecha_subida": datetime.now(timezone.utc),
                "mejores_puestos": [],
                "aptitude_test": {
                "estado": "no_aplica",
                "fecha_envio": None,
                "fecha_respuesta": None,
                "puntuacion": None,
                "total": None,
                "respuestas": {}
                }
            }

            for job in selected_jobs:
                resultado = recruitment_ai.smart_match_candidate(info, job)
                entry["mejores_puestos"].append({
                    "puesto_id": job["id"],
                    "puesto_nombre": job["analisis"].get("puesto", job["nombre_archivo"]),
                    "score": resultado["total_score"],
                    "match_result": resultado
                })

            entry["mejores_puestos"].sort(key=lambda r: r["score"], reverse=True)

            collection.insert_one(entry)
            entry.pop("_id", None)
            uploaded_candidates.append(entry)

        return jsonify({
            "success": True,
            "candidates": uploaded_candidates
        })

    except Exception as e:
        logger.error(f"❌ Error en upload_resumes: {e}")
        return jsonify({"error": str(e)}), 500
    
from aptitude import generar_link_prueba, registrar_prueba

@app.route('/api/send_test_link', methods=['POST'])
@require_auth
def send_test_link():
    try:
        company_id = request.current_user['company_id']
        data = request.get_json()
        candidato_id = data.get("candidato_id")

        if not candidato_id:
            return jsonify({'success': False, 'error': 'ID del candidato requerido'}), 400

        candidates_col = get_collection(company_id, "candidates")
        tests_col = get_collection(company_id, "aptitude_tests")

        candidato = candidates_col.find_one({'id': candidato_id})
        if not candidato:
            return jsonify({'success': False, 'error': 'Candidato no encontrado'}), 404

        candidate_analysis = candidato.get("candidate_analysis") or {}
        email = candidate_analysis.get("email")
        nombre = candidate_analysis.get("nombre")

        if not email:
            return jsonify({'success': False, 'error': 'El candidato no tiene email registrado'}), 400

        # Verificar si ya existe una prueba para ese candidato
        test_existente = tests_col.find_one({"candidato_id": candidato_id})
        if test_existente:
            return jsonify({
                'success': True,
                'message': 'Ya se había enviado la prueba',
                'link': test_existente["link"],
                'estado': test_existente["estado"]
            })

        token, link = generar_link_prueba(candidato_id)
        doc = registrar_prueba(company_id, candidato_id, email, nombre, link)

        # Actualizar candidato
        candidates_col.update_one(
            {'id': candidato_id},
            {'$set': {
                'aptitude_test.estado': 'pendiente',
                'aptitude_test.fecha_envio': datetime.now(timezone.utc)
            }}
        )

        # Aquí llama a la función que envía correo (ajusta si tienes otra función)
        exito = enviar_correo(
            destinatario=email,
            asunto="Prueba de Aptitud - Reclutador Inteligente",
            cuerpo=f"Hola {nombre or 'Candidato'},<br><br>Por favor realiza la prueba de aptitud en el siguiente enlace:<br><a href='{link}'>{link}</a><br><br>Gracias."
        )

        if not exito:
            # Loguea pero no bloquea envío exitoso (o ajusta según quieras)
            logger.warning("⚠️ No se pudo enviar el correo al candidato")

        return jsonify({
            'success': True,
            'message': 'Prueba enviada correctamente',
            'link': link,
            'estado': doc['estado']
        })

    except Exception as e:
        logger.error(f"❌ Error enviando prueba: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500
    
@app.route('/api/delete_resume', methods=['POST'])
@require_auth
def delete_resume():
    try:
        company_id = request.current_user['company_id']
        data = request.get_json()
        resume_id = data.get("resume_id")

        if not resume_id:
            return jsonify({'success': False, 'error': 'ID de CV requerido'}), 400

        collection = get_collection(company_id, "candidates")
        result = collection.delete_one({'id': resume_id})

        if result.deleted_count == 0:
            return jsonify({'success': False, 'error': 'No se encontró el CV'}), 404

        return jsonify({'success': True, 'message': 'CV eliminado correctamente'})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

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
        report_data = {
            "puestos": recruitment_ai.job_data_list,
            "candidatos": recruitment_ai.candidates
        }

        report_io = BytesIO()
        report_io.write(json.dumps(report_data, indent=2, ensure_ascii=False).encode('utf-8'))
        report_io.seek(0)

        return send_file(
            report_io,
            as_attachment=True,
            download_name='reporte_reclutamiento.json',
            mimetype='application/json'
        )

    except Exception as e:
        logger.error(f"Error al descargar reporte: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/reset', methods=['POST'])
@require_auth
@require_admin
def reset():
    try:
        company_id = request.current_user['company_id']

        # 🧼 Borrar datos de MongoDB (puestos y candidatos)
        save_company_data(company_id, 'job_data_list', [])
        save_company_data(company_id, 'candidates', [])

        logger.info(f"✅ Sistema reiniciado para la empresa {company_id}")
        return jsonify({'success': True, 'message': 'Sistema reiniciado correctamente'})
    
    except Exception as e:
        logger.error(f"❌ Error en reset: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/job_results/<job_id>')
@require_auth
def job_results(job_id):
    try:
        company_id = request.current_user['company_id']
        
        # 🔁 Cargar puestos desde la empresa
        job_list = get_company_data(company_id, 'job_data_list')
        candidates = list(get_collection(company_id, "candidates").find())

        job = next((j for j in job_list if j["id"] == job_id), None)
        if not job:
            return jsonify({'error': 'Puesto no encontrado'}), 404

        resultados = []
        for c in candidates:
            candidate_analysis = c.get("candidate_analysis")
            if not candidate_analysis:
                continue  # ❌ Saltar si no tiene análisis

            mejores_puestos = c.get("mejores_puestos", [])
            match = next((m for m in mejores_puestos if m.get("puesto_id") == job_id), None)
            if match:
                resultados.append({
                    'nombre': candidate_analysis.get("nombre", "Candidato"),
                    'email': candidate_analysis.get("email", ""),
                    'score': match.get("score", 0),
                    'recomendacion': match.get("match_result", {}).get("recommendation", "")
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

@app.route('/api/delete_user', methods=['POST'])
@require_auth
@require_admin
def delete_user():
    try:
        current_email = request.current_user['email']
        data = request.get_json()
        email_to_delete = data.get("email")

        if not email_to_delete:
            return jsonify({'success': False, 'error': 'Email requerido'}), 400
        if email_to_delete == current_email:
            return jsonify({'success': False, 'error': 'No puedes eliminarte a ti mismo'}), 400

        # Eliminar el usuario de la colección 'users'
        from mongo import delete_item
        deleted = delete_item('users', {'email': email_to_delete})
        if deleted:
            return jsonify({'success': True, 'message': 'Usuario eliminado'})
        else:
            return jsonify({'success': False, 'error': 'No se encontró el usuario'})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
    
@app.route('/api/update_user', methods=['POST'])
@require_auth
@require_admin
def update_user():
    try:
        data = request.get_json()

        target_email = data.get("email")
        new_name = data.get("name")
        new_password = data.get("password")
        new_role = data.get("role")

        if not target_email:
            return jsonify({'success': False, 'error': 'Email requerido'}), 400

        if new_role not in ['user', 'admin']:
            return jsonify({'success': False, 'error': 'Rol inválido'}), 400

        from mongo import get_item, update_item
        from werkzeug.security import generate_password_hash

        existing_user = get_item('users', {'email': target_email})
        if not existing_user:
            return jsonify({'success': False, 'error': 'Usuario no encontrado'}), 404

        if existing_user['company_id'] != request.current_user['company_id']:
            return jsonify({'success': False, 'error': 'No puedes modificar usuarios de otra empresa'}), 403

        update_fields = {}
        if new_name:
            update_fields['name'] = new_name

        if new_password and new_password.strip():
            update_fields['password_hash'] = generate_password_hash(new_password)

        if new_role:
            update_fields['role'] = new_role

        if update_fields:
            update_item('users', {'email': target_email}, update_fields)

        return jsonify({'success': True, 'message': 'Usuario actualizado'})

    except Exception as e:
        print("ERROR update_user:", str(e))
        return jsonify({'success': False, 'error': str(e)}), 500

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
        candidates = list(get_collection(company_id, 'candidates').find())  # ✅ lee desde Mongo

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
    
from aptitude import obtener_preguntas, guardar_respuestas
from flask import render_template

@app.route('/prueba/<token>')
def mostrar_prueba(token):
    try:
        # Puedes también validar el token en la DB si quieres
        preguntas = obtener_preguntas()
        return render_template("aptitude_test.html", token=token, preguntas=preguntas)
    except Exception as e:
        return f"Error cargando prueba: {str(e)}", 500

@app.route('/submit_test', methods=['POST'])
def submit_test():
    try:
        data = request.form
        token = data.get("token")
        respuestas = {key: data[key] for key in data if key != "token"}

        # Buscar token en la DB, asegurándose de que exista
        token_doc = get_collection("metadata", "tokens").find_one({"token": token})
        if not token_doc:
            return "Token inválido o expirado", 400
        
        company_id = token_doc["company_id"]

        ok, score = guardar_respuestas(company_id, token, respuestas)
        if not ok:
            return "Error al guardar respuestas", 500

        return render_template("test_submitted.html", score=score, total=3)

    except Exception as e:
        return f"Error enviando prueba: {str(e)}", 500

@app.route('/api/test_status/<candidato_id>')
@require_auth
def test_status(candidato_id):
    try:
        company_id = request.current_user['company_id']
        col = get_collection(company_id, 'aptitude_tests')
        doc = col.find_one({"candidato_id": candidato_id}, {'_id': 0})
        if not doc:
            return jsonify({'exists': False})
        return jsonify({
            'exists': True,
            'estado': doc.get('estado'),
            'link': doc.get('link'),
            'token': doc.get('token')  # ✅ AÑADIDO para poder redirigir a /ver_respuestas/<token>
        })
    except Exception as e:
        logger.error(f"❌ Error consultando test_status: {e}")
        return jsonify({'exists': False, 'error': str(e)})

@app.route("/api/ver_respuestas/<token>")
@require_auth  # ✅ Solo usuarios autenticados
def api_ver_respuestas(token):
    from mongo import get_collection
    from aptitude import obtener_preguntas

    meta_col = get_collection("metadata", "tokens")
    token_doc = meta_col.find_one({"token": token})
    if not token_doc:
        return jsonify({"success": False, "error": "Token inválido"}), 404

    company_id = token_doc["company_id"]
    test_col = get_collection(company_id, "aptitude_tests")
    test = test_col.find_one({"token": token})
    if not test or test.get("estado") != "completado":
        return jsonify({"success": False, "error": "Prueba no completada o inexistente"}), 400

    preguntas = obtener_preguntas()
    respuestas = test.get("respuestas", {})

    return jsonify({
        "success": True,
        "preguntas": preguntas,
        "respuestas": respuestas
    })

if __name__ == '__main__':
    # Debug y host configurables por variables de entorno (por defecto: seguro para uso local)
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    app.run(debug=debug_mode, host=host, port=port)