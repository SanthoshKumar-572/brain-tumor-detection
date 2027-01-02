"""
Patients blueprint: auto-generated Patient ID, CRUD, search by Patient ID or name,
and strict user ownership isolation (admins can view all), with full i18n support.
"""

from datetime import datetime
import re
import uuid

from flask import (
    Blueprint,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user, login_required
from flask_wtf import FlaskForm
from wtforms import IntegerField, SelectField, StringField, SubmitField, TextAreaField
from wtforms.validators import DataRequired, Email, Length, NumberRange, Optional, Regexp

from database import execute_query
from utils.i18n import t
from utils.security import get_authorized_patient

patients_bp = Blueprint("patients", __name__, url_prefix="/patients")


class PatientForm(FlaskForm):
    full_name = StringField("Patient Full Name", validators=[DataRequired(), Length(min=2, max=150)])
    age = IntegerField("Age", validators=[DataRequired(), NumberRange(min=0, max=120)])
    gender = SelectField(
        "Gender",
        choices=[("Male", "Male"), ("Female", "Female"), ("Other", "Other")],
        validators=[DataRequired()],
    )
    phone = StringField(
        "Contact Phone",
        validators=[
            Optional(),
            Regexp(
                r"^(?:\+91[\s-]?|91[\s-]?)?[0-9]{10}$",
                message="Enter a 10-digit mobile number.",
            ),
        ],
    )
    email = StringField("Contact Email", validators=[Optional(), Email(), Length(max=255)])
    clinical_notes = TextAreaField("Clinical / Referral Notes", validators=[Optional(), Length(max=2000)])
    submit = SubmitField("Save Patient")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.full_name.label.text = t("patients.label_full_name")
        self.age.label.text = t("patients.label_age")
        self.gender.label.text = t("patients.label_gender")
        self.gender.choices = [
            ("Male", t("patients.gender_male")),
            ("Female", t("patients.gender_female")),
            ("Other", t("patients.gender_other")),
        ]
        self.phone.label.text = t("patients.label_phone")
        self.email.label.text = t("patients.label_email")
        self.clinical_notes.label.text = t("patients.label_notes")
        self.submit.label.text = t("patients.btn_save")


def _generate_patient_code() -> str:
    year = datetime.now().strftime("%Y")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"PAT-{year}-{suffix}"


def _normalize_indian_phone(phone: str | None) -> str | None:
    """Store the constant India country code with the user's 10 digits."""
    if not phone:
        return None
    digits = re.sub(r"\D", "", phone)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    return f"+91{digits}" if len(digits) == 10 else phone.strip()


def _phone_for_form(phone: str | None) -> str | None:
    """Show only the 10 digits beside the template's fixed +91 prefix."""
    if not phone:
        return phone
    digits = re.sub(r"\D", "", phone)
    if len(digits) == 12 and digits.startswith("91"):
        return digits[2:]
    return digits if len(digits) == 10 else phone


@patients_bp.route("/", methods=["GET", "POST"])
@login_required
def list_patients():
    form = PatientForm()
    if form.validate_on_submit():
        patient_code = _generate_patient_code()
        new_id = execute_query(
            """
            INSERT INTO patients (user_id, patient_id, full_name, age, gender, phone, email, clinical_notes)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                current_user.id,
                patient_code,
                form.full_name.data.strip(),
                form.age.data,
                form.gender.data,
                _normalize_indian_phone(form.phone.data),
                form.email.data.strip().lower() if form.email.data else None,
                form.clinical_notes.data.strip() if form.clinical_notes.data else None,
            ),
            fetch="lastrowid",
            commit=True,
        )
        flash(t("patients.flash_created", code=patient_code), "success")
        return redirect(url_for("patients.patient_profile", patient_db_id=new_id))

    q = request.args.get("q", "").strip()
    like_q = f"%{q}%"

    if current_user.role == "admin":
        if q:
            rows = execute_query(
                """
                SELECT p.*, u.full_name AS owner_name
                FROM patients p
                JOIN users u ON u.id = p.user_id
                WHERE p.patient_id LIKE %s OR p.full_name LIKE %s
                ORDER BY p.created_at DESC
                """,
                (like_q, like_q),
                fetch="all",
            )
        else:
            rows = execute_query(
                """
                SELECT p.*, u.full_name AS owner_name
                FROM patients p
                JOIN users u ON u.id = p.user_id
                ORDER BY p.created_at DESC
                """,
                fetch="all",
            )
    else:
        if q:
            rows = execute_query(
                """
                SELECT * FROM patients
                WHERE user_id = %s AND (patient_id LIKE %s OR full_name LIKE %s)
                ORDER BY created_at DESC
                """,
                (current_user.id, like_q, like_q),
                fetch="all",
            )
        else:
            rows = execute_query(
                "SELECT * FROM patients WHERE user_id = %s ORDER BY created_at DESC",
                (current_user.id,),
                fetch="all",
            )

    return render_template("patient_details.html", form=form, patients=rows, query=q, selected_patient=None)


@patients_bp.route("/<int:patient_db_id>", methods=["GET", "POST"])
@login_required
def patient_profile(patient_db_id: int):
    patient = get_authorized_patient(patient_db_id)
    form = PatientForm(data=patient)
    if request.method == "GET":
        form.phone.data = _phone_for_form(patient.get("phone"))

    if form.validate_on_submit():
        execute_query(
            """
            UPDATE patients
            SET full_name = %s, age = %s, gender = %s, phone = %s, email = %s, clinical_notes = %s
            WHERE id = %s
            """,
            (
                form.full_name.data.strip(),
                form.age.data,
                form.gender.data,
                _normalize_indian_phone(form.phone.data),
                form.email.data.strip().lower() if form.email.data else None,
                form.clinical_notes.data.strip() if form.clinical_notes.data else None,
                patient_db_id,
            ),
            fetch="none",
            commit=True,
        )
        flash(t("patients.flash_updated"), "success")
        return redirect(url_for("patients.patient_profile", patient_db_id=patient_db_id))

    mris = execute_query(
        "SELECT * FROM mri_images WHERE patient_db_id = %s ORDER BY created_at DESC",
        (patient_db_id,),
        fetch="all",
    )
    preds = execute_query(
        "SELECT * FROM predictions WHERE patient_db_id = %s ORDER BY created_at DESC",
        (patient_db_id,),
        fetch="all",
    )
    return render_template(
        "patient_details.html",
        form=form,
        patients=[],
        query="",
        selected_patient=patient,
        mris=mris,
        preds=preds,
    )


@patients_bp.route("/<int:patient_db_id>/delete", methods=["POST"])
@login_required
def delete_patient(patient_db_id: int):
    patient = get_authorized_patient(patient_db_id)
    execute_query("DELETE FROM patients WHERE id = %s", (patient["id"],), fetch="none", commit=True)
    flash(t("patients.flash_deleted", code=patient["patient_id"]), "info")
    return redirect(url_for("patients.list_patients"))
