# create_data.py (versión MongoDB)
from werkzeug.security import generate_password_hash
from datetime import datetime
from pymongo import MongoClient
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()
client = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017"))
db = client["smart_recruitment"]

# 👉 CONFIGURACIÓN DE LA EMPRESA Y USUARIO (desde variables de entorno, nunca en el código)
empresa_nombre = os.getenv("DEMO_COMPANY_NAME", "Demo Company")
admin_email = os.getenv("DEMO_ADMIN_EMAIL")
admin_password = os.getenv("DEMO_ADMIN_PASSWORD")
admin_nombre = os.getenv("DEMO_ADMIN_NAME", "Administrador")

if not admin_email or not admin_password:
    raise SystemExit(
        "❌ Define DEMO_ADMIN_EMAIL y DEMO_ADMIN_PASSWORD en tu archivo .env (ver .env.example)."
    )

# 👉 CREACIÓN DEL company_id Y user_id
company_id = empresa_nombre.lower().replace(" ", "_").replace("á", "a").replace("é", "e")
user_id = f"admin_{company_id}"

# 👉 Verificar si la empresa ya existe
if db.companies.find_one({"company_id": company_id}):
    print(f"⚠️ La empresa '{empresa_nombre}' ya existe en MongoDB.")
else:
    company_data = {
        "company_id": company_id,
        "company_name": empresa_nombre,
        "created_at": datetime.now().isoformat(),
        "plan": "free",
        "settings": {
            "max_users": 5,
            "max_jobs": 5,
            "max_candidates": 10
        }
    }
    db.companies.insert_one(company_data)
    print(f"🏢 Empresa '{empresa_nombre}' creada en MongoDB.")

# 👉 Verificar si el usuario ya existe
if db.users.find_one({"email": admin_email}):
    print(f"⚠️ El usuario '{admin_email}' ya existe.")
else:
    user_data = {
        "user_id": user_id,
        "name": admin_nombre,
        "email": admin_email,
        "password_hash": generate_password_hash(admin_password),
        "company_id": company_id,
        "role": "admin",
        "created_at": datetime.now().isoformat(),
        "last_login": None,
        "is_active": True,
        "created_by": "script"
    }
    db.users.insert_one(user_data)
    print(f"👤 Usuario admin '{admin_email}' creado con éxito.")

print(f"✅ Listo para usar la empresa '{empresa_nombre}' con admin '{admin_email}'.")
