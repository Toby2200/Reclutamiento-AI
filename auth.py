import hashlib
import secrets
import jwt
import os
from datetime import datetime, timedelta
from functools import wraps
from flask import request, jsonify, session
import json
import re
from werkzeug.security import generate_password_hash, check_password_hash

class AuthManager:
    def __init__(self):
        self.secret_key = os.getenv('JWT_SECRET_KEY', secrets.token_hex(32))
        self.users_file = 'data/users.json'
        self.companies_file = 'data/companies.json'
        self.sessions_file = 'data/active_sessions.json'
        self.ensure_data_files()
        
    def ensure_data_files(self):
        """Crear archivos de datos si no existen"""
        os.makedirs('data', exist_ok=True)
        
        if not os.path.exists(self.users_file):
            with open(self.users_file, 'w', encoding='utf-8') as f:
                json.dump({}, f)
                
        if not os.path.exists(self.companies_file):
            with open(self.companies_file, 'w', encoding='utf-8') as f:
                json.dump({}, f)
                
        if not os.path.exists(self.sessions_file):
            with open(self.sessions_file, 'w', encoding='utf-8') as f:
                json.dump({}, f)
    
    def load_users(self):
        """Cargar usuarios desde archivo"""
        try:
            with open(self.users_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {}
    
    def save_users(self, users):
        """Guardar usuarios en archivo"""
        with open(self.users_file, 'w', encoding='utf-8') as f:
            json.dump(users, f, indent=2, ensure_ascii=False)
    
    def load_companies(self):
        """Cargar empresas desde archivo"""
        try:
            with open(self.companies_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {}
    
    def save_companies(self, companies):
        """Guardar empresas en archivo"""
        with open(self.companies_file, 'w', encoding='utf-8') as f:
            json.dump(companies, f, indent=2, ensure_ascii=False)
    
    def load_sessions(self):
        """Cargar sesiones activas"""
        try:
            with open(self.sessions_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {}
    
    def save_sessions(self, sessions):
        """Guardar sesiones activas"""
        with open(self.sessions_file, 'w', encoding='utf-8') as f:
            json.dump(sessions, f, indent=2, ensure_ascii=False)
    
    def validate_email(self, email):
        """Validar formato de email"""
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return re.match(pattern, email) is not None
    
    def validate_password_strength(self, password):
        """Validar fortaleza de contraseña"""
        if len(password) < 8:
            return False, "La contraseña debe tener al menos 8 caracteres"
        if not re.search(r'[A-Z]', password):
            return False, "La contraseña debe contener al menos una mayúscula"
        if not re.search(r'[a-z]', password):
            return False, "La contraseña debe contener al menos una minúscula"
        if not re.search(r'\d', password):
            return False, "La contraseña debe contener al menos un número"
        if not re.search(r'[!@#$%^&*(),.?":{}|<>]', password):
            return False, "La contraseña debe contener al menos un carácter especial"
        return True, "Contraseña válida"
    
    def generate_company_id(self, company_name):
        """Generar ID único para empresa"""
        base_id = re.sub(r'[^a-zA-Z0-9]', '', company_name.lower())[:10]
        timestamp = str(int(datetime.now().timestamp()))[-6:]
        return f"{base_id}_{timestamp}"
    
    def register_company(self, company_data):
        """Registrar nueva empresa"""
        required_fields = ['company_name', 'admin_email', 'admin_password', 'admin_name']
        
        # Validar campos requeridos
        for field in required_fields:
            if not company_data.get(field):
                return False, f"Campo requerido: {field}"
        
        # Validar email
        if not self.validate_email(company_data['admin_email']):
            return False, "Email inválido"
        
        # Validar contraseña
        is_valid, message = self.validate_password_strength(company_data['admin_password'])
        if not is_valid:
            return False, message
        
        users = self.load_users()
        companies = self.load_companies()
        
        # Verificar si el email ya existe
        if company_data['admin_email'] in users:
            return False, "El email ya está registrado"
        
        # Generar IDs únicos
        company_id = self.generate_company_id(company_data['company_name'])
        user_id = f"admin_{company_id}"
        
        # Crear empresa
        companies[company_id] = {
            'company_name': company_data['company_name'],
            'company_id': company_id,
            'created_at': datetime.now().isoformat(),
            'plan': company_data.get('plan', 'free'),
            'settings': {
                'max_users': 5 if company_data.get('plan') == 'free' else 50,
                'max_jobs': 10 if company_data.get('plan') == 'free' else 1000,
                'max_candidates': 100 if company_data.get('plan') == 'free' else 10000
            }
        }
        
        # Crear usuario administrador
        users[company_data['admin_email']] = {
            'user_id': user_id,
            'name': company_data['admin_name'],
            'email': company_data['admin_email'],
            'password_hash': generate_password_hash(company_data['admin_password']),
            'company_id': company_id,
            'role': 'admin',
            'created_at': datetime.now().isoformat(),
            'last_login': None,
            'is_active': True
        }
        
        # Guardar datos
        self.save_companies(companies)
        self.save_users(users)
        
        # Crear directorio de datos para la empresa
        company_data_dir = f'data/companies/{company_id}'
        os.makedirs(company_data_dir, exist_ok=True)
        os.makedirs(f'{company_data_dir}/uploads', exist_ok=True)
        
        # Inicializar archivos de datos de la empresa
        with open(f'{company_data_dir}/job_data_list.json', 'w', encoding='utf-8') as f:
            json.dump([], f)
        with open(f'{company_data_dir}/candidates.json', 'w', encoding='utf-8') as f:
            json.dump([], f)
        
        return True, {
            'company_id': company_id,
            'admin_user_id': user_id,
            'message': 'Empresa registrada exitosamente'
        }
    
    def login_user(self, email, password):
        """Autenticar usuario"""
        users = self.load_users()
        
        if email not in users:
            return False, "Credenciales inválidas"
        
        user = users[email]
        
        if not user.get('is_active', True):
            return False, "Cuenta desactivada"
        
        if not check_password_hash(user['password_hash'], password):
            return False, "Credenciales inválidas"
        
        # Actualizar último login
        user['last_login'] = datetime.now().isoformat()
        users[email] = user
        self.save_users(users)
        
        # Generar token JWT
        token_payload = {
            'user_id': user['user_id'],
            'email': user['email'],
            'company_id': user['company_id'],
            'role': user['role'],
            'exp': datetime.utcnow() + timedelta(hours=24)
        }
        
        token = jwt.encode(token_payload, self.secret_key, algorithm='HS256')
        
        # Guardar sesión activa
        sessions = self.load_sessions()
        session_id = secrets.token_hex(16)
        sessions[session_id] = {
            'user_id': user['user_id'],
            'company_id': user['company_id'],
            'token': token,
            'created_at': datetime.now().isoformat(),
            'expires_at': (datetime.now() + timedelta(hours=24)).isoformat()
        }
        self.save_sessions(sessions)
        
        return True, {
            'token': token,
            'session_id': session_id,
            'user': {
                'user_id': user['user_id'],
                'name': user['name'],
                'email': user['email'],
                'company_id': user['company_id'],
                'role': user['role']
            }
        }
    
    def verify_token(self, token):
        """Verificar token JWT"""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=['HS256'])
            
            # Verificar si la sesión sigue activa
            sessions = self.load_sessions()
            active_session = None
            for session_id, session_data in sessions.items():
                if session_data.get('token') == token:
                    active_session = session_data
                    break
            
            if not active_session:
                return False, "Sesión inválida"
            
            # Verificar expiración
            if datetime.now() > datetime.fromisoformat(active_session['expires_at']):
                return False, "Sesión expirada"
            
            return True, payload
            
        except jwt.ExpiredSignatureError:
            return False, "Token expirado"
        except jwt.InvalidTokenError:
            return False, "Token inválido"
    
    def logout_user(self, token):
        """Cerrar sesión de usuario"""
        sessions = self.load_sessions()
        
        # Encontrar y eliminar la sesión
        session_to_remove = None
        for session_id, session_data in sessions.items():
            if session_data.get('token') == token:
                session_to_remove = session_id
                break
        
        if session_to_remove:
            del sessions[session_to_remove]
            self.save_sessions(sessions)
            return True, "Sesión cerrada exitosamente"
        
        return False, "Sesión no encontrada"
    
    def add_user_to_company(self, admin_token, user_data):
        """Agregar usuario a empresa (solo admin)"""
        # Verificar que quien agrega es admin
        is_valid, payload = self.verify_token(admin_token)
        if not is_valid:
            return False, "Token inválido"
        
        if payload.get('role') != 'admin':
            return False, "Solo administradores pueden agregar usuarios"
        
        # Validar datos del nuevo usuario
        required_fields = ['name', 'email', 'password', 'role']
        for field in required_fields:
            if not user_data.get(field):
                return False, f"Campo requerido: {field}"
        
        if not self.validate_email(user_data['email']):
            return False, "Email inválido"
        
        is_valid, message = self.validate_password_strength(user_data['password'])
        if not is_valid:
            return False, message
        
        users = self.load_users()
        companies = self.load_companies()
        
        if user_data['email'] in users:
            return False, "El email ya está registrado"
        
        company_id = payload['company_id']
        company = companies.get(company_id)
        
        if not company:
            return False, "Empresa no encontrada"
        
        # Verificar límite de usuarios
        company_users = [u for u in users.values() if u.get('company_id') == company_id]
        max_users = company.get('settings', {}).get('max_users', 5)
        
        if len(company_users) >= max_users:
            return False, f"Límite de usuarios alcanzado ({max_users})"
        
        # Crear nuevo usuario
        user_id = f"user_{company_id}_{len(company_users) + 1}"
        users[user_data['email']] = {
            'user_id': user_id,
            'name': user_data['name'],
            'email': user_data['email'],
            'password_hash': generate_password_hash(user_data['password']),
            'company_id': company_id,
            'role': user_data['role'],
            'created_at': datetime.now().isoformat(),
            'last_login': None,
            'is_active': True,
            'created_by': payload['user_id']
        }
        
        self.save_users(users)
        
        return True, {
            'user_id': user_id,
            'message': 'Usuario agregado exitosamente'
        }
    
    def get_company_data_path(self, company_id):
        """Obtener ruta de datos de la empresa"""
        return f'data/companies/{company_id}'
    
    def get_company_users(self, company_id):
        """Obtener todos los usuarios de una empresa"""
        users = self.load_users()
        return [u for u in users.values() if u.get('company_id') == company_id]
    
    def cleanup_expired_sessions(self):
        """Limpiar sesiones expiradas"""
        sessions = self.load_sessions()
        current_time = datetime.now()
        
        expired_sessions = []
        for session_id, session_data in sessions.items():
            if current_time > datetime.fromisoformat(session_data['expires_at']):
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            del sessions[session_id]
        
        if expired_sessions:
            self.save_sessions(sessions)
        
        return len(expired_sessions)

# Decorador para rutas protegidas
def require_auth(f):
    """Decorador para requerir autenticación"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        auth_header = request.headers.get('Authorization')
        if not auth_header:
            return jsonify({'error': 'Token de autorización requerido'}), 401
        
        try:
            token = auth_header.split(' ')[1]  # Bearer <token>
        except IndexError:
            return jsonify({'error': 'Formato de token inválido'}), 401
        
        auth_manager = AuthManager()
        is_valid, result = auth_manager.verify_token(token)
        
        if not is_valid:
            return jsonify({'error': result}), 401
        
        # Agregar información del usuario a la request
        request.current_user = result
        return f(*args, **kwargs)
    
    return decorated_function

# Decorador para rutas que requieren rol de admin
def require_admin(f):
    """Decorador para requerir rol de administrador"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not hasattr(request, 'current_user'):
            return jsonify({'error': 'Usuario no autenticado'}), 401
        
        if request.current_user.get('role') != 'admin':
            return jsonify({'error': 'Acceso denegado: se requiere rol de administrador'}), 403
        
        return f(*args, **kwargs)
    
    return decorated_function

# Función helper para obtener datos específicos de la empresa
def get_company_specific_data(data_type, company_id):
    """Obtener datos específicos de una empresa"""
    auth_manager = AuthManager()
    company_path = auth_manager.get_company_data_path(company_id)
    file_path = f"{company_path}/{data_type}.json"
    
    try:
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    except Exception:
        return []

def save_company_specific_data(data_type, company_id, data):
    """Guardar datos específicos de una empresa"""
    auth_manager = AuthManager()
    company_path = auth_manager.get_company_data_path(company_id)
    os.makedirs(company_path, exist_ok=True)
    file_path = f"{company_path}/{data_type}.json"
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)