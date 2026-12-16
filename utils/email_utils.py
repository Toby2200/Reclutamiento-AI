import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv
import os
import logging

logger = logging.getLogger(__name__)
load_dotenv()  # Carga variables .env

# Configuración SMTP desde variables de entorno (nunca credenciales en el código)
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))


def enviar_correo(destinatario, asunto, cuerpo, remitente=None):
    try:
        if not destinatario:
            raise ValueError("❌ El destinatario es None o vacío")
        if not cuerpo:
            raise ValueError("❌ El cuerpo del correo está vacío")

        smtp_user = os.getenv("SMTP_USER")
        # Se acepta EMAIL_CONT por compatibilidad con versiones anteriores del .env
        smtp_password = os.getenv("SMTP_PASSWORD") or os.getenv("EMAIL_CONT")

        if not smtp_user:
            raise ValueError("❌ No se encontró SMTP_USER en las variables de entorno")
        if not smtp_password:
            raise ValueError("❌ No se encontró la contraseña SMTP en las variables de entorno")

        msg = MIMEMultipart()
        msg["From"] = remitente or smtp_user
        msg["To"] = destinatario
        msg["Subject"] = asunto
        msg.attach(MIMEText(cuerpo, "html"))

        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(smtp_user, smtp_password)
        server.send_message(msg)
        server.quit()

        logger.info(f"✅ Correo enviado correctamente a {destinatario}")
        return True
    except Exception as e:
        logger.error(f"❌ Error enviando email: {e}")
        return False
