# aptitude.py
from uuid import uuid4
from datetime import datetime, timezone
from mongo import get_collection
from flask import request

# Preguntas fijas (puedes expandir esto luego)
PREGUNTAS = [
    {
        "id": "q1",
        "texto": "¿Cuál es el siguiente número en la secuencia: 2, 4, 8, 16, ?",
        "tipo": "opciones",
        "opciones": ["18", "24", "32", "20"],
        "respuesta_correcta": "32"
    },
    {
        "id": "q2",
        "texto": "¿Qué lenguaje prefieres usar para programar?",
        "tipo": "opciones_libres",
        "opciones": ["Python", "JavaScript", "Java", "Otro"]
        # sin 'respuesta_correcta'
    },
    {
        "id": "q3",
        "texto": "¿Por qué quieres este trabajo?",
        "tipo": "abierta"
    }
]

def obtener_preguntas():
    return PREGUNTAS

def generar_link_prueba(candidato_id):
    import uuid
    token = str(uuid.uuid4())

    base_url = request.host_url.rstrip('/')  # Ejemplo: https://miapp.com o http://localhost:5000

    link = f"{base_url}/prueba/{token}"
    return token, link

def registrar_prueba(company_id, candidato_id, email, nombre, link):
    token = link.split('/')[-1]

    # Guardar en aptitude_tests (colección específica de la empresa)
    collection = get_collection(company_id, 'aptitude_tests')
    doc = {
        'candidato_id': candidato_id,
        'email': email,
        'nombre': nombre,
        'link': link,
        'estado': 'pendiente',
        'token': token,
        'fecha_envio': datetime.now(timezone.utc)
    }
    collection.insert_one(doc)

    # Guardar también en metadata.tokens para poder validar después el token
    meta_col = get_collection("metadata", "tokens")
    meta_col.insert_one({
        "token": token,
        "company_id": company_id,
        "candidato_id": candidato_id,
        "email": email,
        "nombre": nombre,
        "link": link,
        "fecha_creacion": datetime.now(timezone.utc)
    })

    return doc

def guardar_respuestas(company_id, token, respuestas):
    tests_col = get_collection(company_id, 'aptitude_tests')
    test = tests_col.find_one({'token': token})
    if not test:
        return False, 'Token inválido'

    candidato_id = test['candidato_id']

    correctas = 0
    total_con_respuesta = 0

    for pregunta in PREGUNTAS:
        pid = pregunta["id"]
        tipo = pregunta.get("tipo")
        user_answer = respuestas.get(pid)

        # Solo contamos puntuación si tiene respuesta correcta definida
        if tipo == "opciones" and "respuesta_correcta" in pregunta:
            total_con_respuesta += 1
            if user_answer == pregunta["respuesta_correcta"]:
                correctas += 1

    fecha = datetime.now(timezone.utc)

    # Actualizar prueba en aptitude_tests
    tests_col.update_one(
        {'token': token},
        {'$set': {
            'estado': 'completado',
            'respuestas': respuestas,
            'puntuacion': correctas,
            'total': total_con_respuesta,
            'fecha_respuesta': fecha
        }}
    )

    # También actualizar al candidato
    candidatos_col = get_collection(company_id, 'candidates')
    candidatos_col.update_one(
        {'id': candidato_id},
        {'$set': {
            'aptitude_test.estado': 'completado',
            'aptitude_test.respuestas': respuestas,
            'aptitude_test.puntuacion': correctas,
            'aptitude_test.total': total_con_respuesta,
            'aptitude_test.fecha_respuesta': fecha
        }}
    )

    return True, correctas