from functools import wraps
from flask import request, jsonify
from auth import AuthManager

auth_manager = AuthManager()  # instancia aquí, no al revés

def require_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")
        token = auth_header.replace("Bearer ", "").strip()

        if not token:
            return jsonify({"error": "Token de autorización requerido"}), 401

        valid, payload_or_error = auth_manager.verify_token(token)

        if not valid:
            return jsonify({"error": payload_or_error or "Token inválido"}), 401

        request.current_user = payload_or_error
        return f(*args, **kwargs)
    return decorated

def require_admin(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        user = getattr(request, "current_user", {})
        if user.get("role") != "admin":
            return jsonify({"error": "Acceso restringido a administradores"}), 403
        return f(*args, **kwargs)
    return decorated
