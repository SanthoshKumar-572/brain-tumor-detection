"""
Email dispatch service supporting SMTP (via .env) and MAIL_DEV_MODE console logging.
"""

from email.message import EmailMessage
import smtplib

from flask import current_app


def send_email(to_email: str, subject: str, body_text: str) -> bool:
    """
    Send an email via SMTP, or log to console & app logger when MAIL_DEV_MODE=True.
    Returns True if delivered or logged in DEV mode, False on SMTP error.
    """
    if current_app.config.get("MAIL_DEV_MODE", True):
        banner = (
            "\n" + "=" * 72 + "\n"
            f"[MAIL_DEV_MODE] To: {to_email}\n"
            f"[MAIL_DEV_MODE] Subject: {subject}\n"
            f"{body_text}\n"
            + "=" * 72
        )
        print(banner, flush=True)
        current_app.logger.info("MAIL_DEV_MODE email to %s | %s", to_email, subject)
        return True

    host = current_app.config.get("MAIL_SERVER", "")
    port = int(current_app.config.get("MAIL_PORT", 587))
    username = current_app.config.get("MAIL_USERNAME", "")
    password = current_app.config.get("MAIL_PASSWORD", "")
    sender = current_app.config.get("MAIL_DEFAULT_SENDER", username)
    use_tls = current_app.config.get("MAIL_USE_TLS", True)

    if not host or not username or not password:
        current_app.logger.error("SMTP enabled but MAIL_SERVER/USERNAME/PASSWORD missing.")
        return False

    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body_text)

    try:
        with smtplib.SMTP(host, port, timeout=15) as server:
            if use_tls:
                server.starttls()
            server.login(username, password)
            server.send_message(msg)
        current_app.logger.info("Sent SMTP email to %s (%s)", to_email, subject)
        return True
    except Exception as exc:
        current_app.logger.exception("SMTP send failed for %s: %s", to_email, exc)
        return False
