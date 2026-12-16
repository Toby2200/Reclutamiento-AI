# auth.py (versión MongoDB)
import hashlib
import secrets
import jwt
import os
from datetime import datetime, timedelta
import re
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv
from mongo import (
    get_item, insert_item, update_item, delete_item, get_all_items
)

load_dotenv()

class AuthManager:
    def __init__(self):
        self.secret_key = os.getenv('JWT_SECRET_KEY')
        if not self.secret_key:
            raise RuntimeError(
                "JWT_SECRET_KEY no está definida. Añádela a tu archivo .env (ver .env.example)."
            )

    def validate_email(self, email):
        return re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email) is not None

    def validate_password_strength(self, password):
        if len(password) < 8:
            return False, "Debe tener al menos 8 caracteres"
        if not re.search(r'[A-Z]', password):
            return False, "Debe tener al menos una mayúscula"
        if not re.search(r'[a-z]', password):
            return False, "Debe tener al menos una minúscula"
        if not re.search(r'\d', password):
            return False, "Debe tener al menos un número"
        if not re.search(r'[!@#$%^&*(),.?\":{}|<>]', password):
            return False, "Debe tener al menos un carácter especial"
        return True, "OK"

    def generate_company_id(self, name):
        slug = re.sub(r'[^a-zA-Z0-9]', '', name.lower())[:10]
        ts = str(int(datetime.now().timestamp()))[-6:]
        return f"{slug}_{ts}"

    def register_company(self, data):
        required = ['company_name', 'admin_email', 'admin_password', 'admin_name']
        for field in required:
            if not data.get(field):
                return False, f"Falta el campo: {field}"

        if not self.validate_email(data['admin_email']):
            return False, "Email inválido"

        ok, msg = self.validate_password_strength(data['admin_password'])
        if not ok:
            return False, msg

        if get_item('users', {'email': data['admin_email']}):
            return False, "Email ya registrado"

        company_id = self.generate_company_id(data['company_name'])
        user_id = f"admin_{company_id}"
        plan = data.get('plan', 'free')

        company = {
            'company_id': company_id,
            'company_name': data['company_name'],
            'created_at': datetime.now().isoformat(),
            'plan': plan,
            'settings': {
                'max_users': 5 if plan == 'free' else 50,
                'max_jobs': 5 if plan == 'free' else 1000,
                'max_candidates': 10 if plan == 'free' else 10000
            }
        }

        user = {
            'user_id': user_id,
            'name': data['admin_name'],
            'email': data['admin_email'],
            'password_hash': generate_password_hash(data['admin_password']),
            'company_id': company_id,
            'role': 'admin',
            'created_at': datetime.now().isoformat(),
            'last_login': None,
            'is_active': True
        }

        insert_item('companies', company)
        insert_item('users', user)

        return True, {
            'company_id': company_id,
            'admin_user_id': user_id,
            'message': 'Empresa registrada exitosamente'
        }

    def login_user(self, email, password):
        user = get_item('users', {'email': email})
        if not user or not user.get('is_active', True):
            return False, "Credenciales inválidas"

        if not check_password_hash(user['password_hash'], password):
            return False, "Credenciales inválidas"

        user['last_login'] = datetime.now().isoformat()
        update_item('users', {'email': email}, {'last_login': user['last_login']})

        token_data = {
            'user_id': user['user_id'],
            'email': user['email'],
            'company_id': user['company_id'],
            'role': user['role'],
            'exp': datetime.utcnow() + timedelta(hours=24)
        }

        token = jwt.encode(token_data, self.secret_key, algorithm='HS256')
        session_id = secrets.token_hex(16)

        session_data = {
            'session_id': session_id,
            'user_id': user['user_id'],
            'company_id': user['company_id'],
            'token': token,
            'created_at': datetime.now().isoformat(),
            'expires_at': (datetime.now() + timedelta(hours=24)).isoformat()
        }

        insert_item('sessions', session_data)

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
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=['HS256'])
            session = get_item('sessions', {'token': token})
            if not session:
                return False, "Sesión inválida"
            if datetime.now() > datetime.fromisoformat(session['expires_at']):
                return False, "Sesión expirada"
            return True, payload
        except jwt.ExpiredSignatureError:
            return False, "Token expirado"
        except jwt.InvalidTokenError:
            return False, "Token inválido"

    def logout_user(self, token):
        session = get_item('sessions', {'token': token})
        if not session:
            return False, "Sesión no encontrada"
        delete_item('sessions', {'token': token})
        return True, "Sesión cerrada"

    def is_token_valid(self, token):
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=["HS256"])
            session = get_item('sessions', {'token': token})
            if not session:
                return False
            expires = datetime.fromisoformat(session['expires_at'])
            return datetime.utcnow() < expires
        except Exception:
            return False

    def add_user_to_company(self, admin_token, user_data):
        is_valid, payload = self.verify_token(admin_token)
        if not is_valid or payload.get('role') != 'admin':
            return False, "No autorizado"

        for f in ['name', 'email', 'password', 'role']:
            if not user_data.get(f):
                return False, f"Campo requerido: {f}"

        if not self.validate_email(user_data['email']):
            return False, "Email inválido"

        ok, msg = self.validate_password_strength(user_data['password'])
        if not ok:
            return False, msg

        if get_item('users', {'email': user_data['email']}):
            return False, "Email ya registrado"

        company_id = payload['company_id']
        company = get_item('companies', {'company_id': company_id})
        if not company:
            return False, "Empresa no encontrada"

        usuarios = get_all_items('users', {'company_id': company_id})
        if len(usuarios) >= company['settings']['max_users']:
            return False, "Límite de usuarios alcanzado"

        user_id = f"user_{company_id}_{len(usuarios) + 1}"
        user = {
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

        insert_item('users', user)
        return True, {'user_id': user_id, 'message': 'Usuario agregado exitosamente'}

    def get_company_users(self, company_id):
        return get_all_items('users', {'company_id': company_id})

    def cleanup_expired_sessions(self):
        sesiones = get_all_items('sessions')
        ahora = datetime.now()
        expiradas = [s for s in sesiones if ahora > datetime.fromisoformat(s['expires_at'])]
        for s in expiradas:
            delete_item('sessions', {'session_id': s['session_id']})
        return len(expiradas)