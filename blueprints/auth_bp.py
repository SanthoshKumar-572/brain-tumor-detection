"""
Authentication blueprint: registration (no email verification), login, logout,
and token-based forgot/reset password workflows (multilingual).
"""

from datetime import datetime
import re

from flask import (
    Blueprint,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_login import UserMixin, current_user, login_required, login_user, logout_user
from flask_wtf import FlaskForm
from wtforms import BooleanField, PasswordField, StringField, SubmitField
from wtforms.validators import DataRequired, Email, EqualTo, Length, ValidationError

from database import execute_query
from services.email_service import send_email
from utils.i18n import SUPPORTED, current_lang, t
from utils.security import generate_token, verify_token

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")

RESET_SALT = "password-reset-salt"


class UserSession(UserMixin):
    """Flask-Login user wrapper backed by the MySQL `users` table."""

    def __init__(self, row: dict):
        self.id = int(row["id"])
        self.full_name = row["full_name"]
        self.email = row["email"]
        self.role = row["role"]
        user_lang = row.get("language") or "en"
        self.language = user_lang if user_lang in SUPPORTED else "en"
        self.is_verified = bool(row["is_verified"])
        self._is_active = bool(row["is_active"])

    @property
    def is_active(self) -> bool:
        return self._is_active


def load_user_by_id(user_id: str) -> UserSession | None:
    row = execute_query(
        "SELECT id, full_name, email, role, language, is_verified, is_active FROM users WHERE id = %s",
        (int(user_id),),
        fetch="one",
    )
    return UserSession(row) if row else None


def _validate_password_complexity(form, field) -> None:
    pw = field.data or ""
    if (
        len(pw) < 8
        or not re.search(r"[A-Z]", pw)
        or not re.search(r"[a-z]", pw)
        or not re.search(r"\d", pw)
    ):
        raise ValidationError(t("val.password_complexity"))


class RegisterForm(FlaskForm):
    full_name = StringField("Full Name", validators=[DataRequired(), Length(min=2, max=120)])
    email = StringField("Email Address", validators=[DataRequired(), Email(), Length(max=255)])
    password = PasswordField(
        "Password",
        validators=[DataRequired(), _validate_password_complexity],
    )
    confirm_password = PasswordField(
        "Confirm Password",
        validators=[DataRequired()],
    )
    submit = SubmitField("Create Account")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.full_name.label.text = t("auth.full_name_label")
        self.email.label.text = t("auth.email_label")
        self.email.validators = [DataRequired(message=t("val.required")), Email(message=t("val.invalid_email")), Length(max=255)]
        self.password.label.text = t("auth.password_label")
        self.confirm_password.label.text = t("auth.confirm_password_label")
        self.submit.label.text = t("auth.register_btn")
        self.confirm_password.validators = [
            DataRequired(message=t("val.required")),
            EqualTo("password", message=t("val.passwords_match")),
        ]


class LoginForm(FlaskForm):
    email = StringField("Email Address", validators=[DataRequired(), Email(), Length(max=255)])
    password = PasswordField("Password", validators=[DataRequired()])
    remember = BooleanField("Keep session active")
    submit = SubmitField("Sign In")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.email.label.text = t("auth.email_label")
        self.email.validators = [DataRequired(message=t("val.required")), Email(message=t("val.invalid_email")), Length(max=255)]
        self.password.label.text = t("auth.password_label")
        self.remember.label.text = t("auth.remember")
        self.submit.label.text = t("auth.signin_btn")


class ForgotPasswordForm(FlaskForm):
    email = StringField("Registered Email", validators=[DataRequired(), Email(), Length(max=255)])
    submit = SubmitField("Send Reset Link")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.email.label.text = t("auth.registered_email_label")
        self.submit.label.text = t("auth.send_reset_btn")


class ResetPasswordForm(FlaskForm):
    password = PasswordField(
        "New Password",
        validators=[DataRequired(), _validate_password_complexity],
    )
    confirm_password = PasswordField(
        "Confirm New Password",
        validators=[DataRequired()],
    )
    submit = SubmitField("Reset Password")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.password.label.text = t("auth.new_password_label")
        self.confirm_password.label.text = t("auth.confirm_new_password_label")
        self.submit.label.text = t("auth.reset_btn")
        self.confirm_password.validators = [
            DataRequired(message=t("val.required")),
            EqualTo("password", message=t("val.passwords_match")),
        ]


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    form = RegisterForm()
    if form.validate_on_submit():
        email = form.email.data.strip().lower()
        existing = execute_query(
            "SELECT id FROM users WHERE email = %s",
            (email,),
            fetch="one",
        )
        if existing:
            flash(t("flash.email_exists"), "danger")
            return render_template("register.html", form=form), 400

        bcrypt_ext = current_app.extensions["bcrypt"]
        pw_hash = bcrypt_ext.generate_password_hash(form.password.data).decode("utf-8")
        chosen_lang = current_lang()
        # No email verification: account is active immediately.
        execute_query(
            """
            INSERT INTO users (full_name, email, password_hash, role, language, is_verified, is_active)
            VALUES (%s, %s, %s, 'user', %s, 1, 1)
            """,
            (form.full_name.data.strip(), email, pw_hash, chosen_lang),
            fetch="none",
            commit=True,
        )
        flash(t("flash.register_dev_verified"), "success")
        return redirect(url_for("auth.login"))

    return render_template("register.html", form=form)


@auth_bp.route("/verify/<token>")
def verify_email(token: str):
    # Email verification removed; old links just go to login.
    return redirect(url_for("auth.login"))


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    form = LoginForm()
    if form.validate_on_submit():
        email = form.email.data.strip().lower()
        row = execute_query(
            "SELECT * FROM users WHERE email = %s",
            (email,),
            fetch="one",
        )
        bcrypt_ext = current_app.extensions["bcrypt"]

        if not row or not bcrypt_ext.check_password_hash(
            row["password_hash"], form.password.data
        ):
            flash(t("flash.invalid_credentials"), "danger")
            return render_template("login.html", form=form), 401

        if not row["is_active"]:
            flash(t("flash.account_deactivated"), "danger")
            return render_template("login.html", form=form), 403

        if not row["is_verified"]:
            # Auto-verify existing accounts on correct-password login.
            execute_query(
                "UPDATE users SET is_verified = 1 WHERE id = %s",
                (row["id"],),
                fetch="none",
                commit=True,
            )
            row = {**row, "is_verified": 1}


        user_obj = UserSession(row)
        login_user(user_obj, remember=form.remember.data)
        session.permanent = True
        session["lang"] = user_obj.language
        session["last_activity_ts"] = datetime.utcnow().timestamp()

        execute_query(
            "UPDATE users SET last_login_at = CURRENT_TIMESTAMP WHERE id = %s",
            (user_obj.id,),
            fetch="none",
            commit=True,
        )
        current_app.logger.info("User signed in: %s (role=%s)", user_obj.email, user_obj.role)

        next_url = request.args.get("next")
        if next_url and next_url.startswith("/") and not next_url.startswith("//"):
            return redirect(next_url)
        return redirect(url_for("main.dashboard"))

    return render_template("login.html", form=form)


@auth_bp.route("/logout", methods=["POST", "GET"])
@login_required
def logout():
    email = current_user.email
    saved_lang = current_lang()
    logout_user()
    session.clear()
    session["lang"] = saved_lang
    current_app.logger.info("User signed out: %s", email)
    flash(t("flash.signed_out", lang=saved_lang), "info")
    return redirect(url_for("auth.login"))


@auth_bp.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    form = ForgotPasswordForm()
    if request.method == "POST":
        # Read directly so a WTForms/email-validator issue can never
        # silently swallow the submit with no response on screen.
        email = (request.form.get("email") or "").strip().lower()
        if not email or "@" not in email or "." not in email.rsplit("@", 1)[-1]:
            return render_template(
                "forgot_password.html",
                form=form,
                message="Please enter a valid email address.",
                message_kind="danger",
            ), 400
        user = execute_query(
            "SELECT id, full_name, language, is_active FROM users WHERE email = %s",
            (email,),
            fetch="one",
        )
        if not user or not user["is_active"]:
            return render_template(
                "forgot_password.html",
                form=form,
                message="No account found for this email. Check the email, or register first.",
                message_kind="danger",
            )
        target_lang = user.get("language") or current_lang()
        token = generate_token(email, RESET_SALT)
        reset_url = url_for("auth.reset_password", token=token, _external=True)
        sent = send_email(
            to_email=email,
            subject=t("email.reset_subject", lang=target_lang),
            body_text=t(
                "email.reset_body",
                lang=target_lang,
                name=user["full_name"],
                url=reset_url,
            ),
        )
        if current_app.config.get("MAIL_DEV_MODE", True) or not sent:
            # Local / no mail configured: show the link on screen so the
            # user can reset immediately (flash info messages are hidden).
            return render_template(
                "forgot_password.html",
                form=form,
                message="Email is not set up on this computer. Use this link to set a new password:",
                message_kind="success",
                reset_url=reset_url,
            )
        return render_template(
            "forgot_password.html",
            form=form,
            message="Reset link sent to your email. Please check your inbox.",
            message_kind="success",
        )

    return render_template("forgot_password.html", form=form)


@auth_bp.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token: str):
    max_age = int(current_app.config.get("TOKEN_EXPIRATION_SECONDS", 3600))
    email = verify_token(token, RESET_SALT, max_age=max_age)
    if not email:
        flash(t("flash.reset_invalid"), "danger")
        return redirect(url_for("auth.forgot_password"))

    form = ResetPasswordForm()
    if form.validate_on_submit():
        bcrypt_ext = current_app.extensions["bcrypt"]
        pw_hash = bcrypt_ext.generate_password_hash(form.password.data).decode("utf-8")
        execute_query(
            "UPDATE users SET password_hash = %s WHERE email = %s",
            (pw_hash, email),
            fetch="none",
            commit=True,
        )
        flash(t("flash.reset_success"), "warning")
        return redirect(url_for("auth.login"))

    return render_template("reset_password.html", form=form, token=token)
