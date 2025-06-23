import json, os
from werkzeug.security import generate_password_hash
from datetime import datetime, timezone

# 🔧 CONFIGURACIÓN
empresa_nombre = "Servica"
admin_email = "andres@gmail.com"
admin_password = "Abefeler"

company_id = empresa_nombre.lower().replace(" ", "_").replace("á", "a").replace("é", "e")
user_id = f"admin_{company_id}"

DATA_DIR = 'data'
COMPANIES_DIR = os.path.join(DATA_DIR, 'companies')
EMPRESA_DIR = os.path.join(COMPANIES_DIR, company_id)
os.makedirs(EMPRESA_DIR, exist_ok=True)

# 📄 Cargar o inicializar companies.json
companies_path = os.path.join(DATA_DIR, 'companies.json')
if os.path.exists(companies_path):
    try:
        with open(companies_path, 'r') as f:
            companies = json.load(f)
    except json.JSONDecodeError:
        print("⚠️  companies.json está malformado. Se inicializa vacío.")
        companies = {}
else:
    companies = {}

# ✅ Agregar o actualizar empresa
companies[company_id] = {
    "company_id": company_id,
    "nombre": empresa_nombre,
    "created_at": datetime.now(timezone.utc).isoformat()
}

with open(companies_path, 'w') as f:
    json.dump(companies, f, indent=2)

# 📄 Cargar o inicializar users.json
users_path = os.path.join(DATA_DIR, 'users.json')
if os.path.exists(users_path):
    try:
        with open(users_path, 'r') as f:
            users = json.load(f)
    except json.JSONDecodeError:
        print("⚠️  users.json está malformado. Se inicializa vacío.")
        users = {}
else:
    users = {}

# ✅ Agregar o actualizar usuario admin
users[admin_email] = {
    "user_id": user_id,
    "name": "Administrador",
    "email": admin_email,
    "password_hash": generate_password_hash(admin_password),
    "company_id": company_id,
    "role": "admin",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "last_login": None,
    "is_active": True,
    "created_by": "sistema"
}

with open(users_path, 'w') as f:
    json.dump(users, f, indent=2)

# 📄 Crear archivos vacíos por empresa si no existen
for archivo in ["job_data_list.json", "candidates.json"]:
    ruta = os.path.join(EMPRESA_DIR, archivo)
    if not os.path.exists(ruta):
        with open(ruta, 'w') as f:
            json.dump([], f)

print(f"✅ Empresa '{empresa_nombre}' creada o actualizada con éxito.")
print(f"👤 Admin: {admin_email}")
print(f"🔑 Contraseña: {admin_password}")
