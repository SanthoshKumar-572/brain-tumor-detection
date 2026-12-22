"""
Idempotent admin account seeding script.
Reads SEED_ADMIN_NAME, SEED_ADMIN_EMAIL, and SEED_ADMIN_PASSWORD from .env.
Run from project root: python -m database.seed_admin
"""

import os
import sys
from pathlib import Path

import bcrypt
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
load_dotenv(BASE_DIR / ".env")

from database import execute_query  # noqa: E402


def seed_admin() -> bool:
    """Create the initial verified admin user if it does not already exist."""
    full_name = os.getenv("SEED_ADMIN_NAME", "System Administrator").strip()
    email = os.getenv("SEED_ADMIN_EMAIL", "admin@braintumor.org").strip().lower()
    password = os.getenv("SEED_ADMIN_PASSWORD", "").strip()

    if not email or not password:
        print(
            "[ERROR] SEED_ADMIN_EMAIL and SEED_ADMIN_PASSWORD must be set in .env.",
            file=sys.stderr,
        )
        return False

    existing = execute_query(
        "SELECT id, email, role, is_verified FROM users WHERE email = %s",
        (email,),
        fetch="one",
    )
    if existing:
        print(
            f"[SKIP] Admin user already exists (id={existing['id']}, "
            f"email={existing['email']}, role={existing['role']}, "
            f"is_verified={existing['is_verified']})."
        )
        return True

    password_hash = bcrypt.hashpw(
        password.encode("utf-8"), bcrypt.gensalt(rounds=12)
    ).decode("utf-8")

    user_id = execute_query(
        """
        INSERT INTO users (full_name, email, password_hash, role, is_verified, is_active)
        VALUES (%s, %s, %s, 'admin', 1, 1)
        """,
        (full_name, email, password_hash),
        fetch="lastrowid",
        commit=True,
    )
    print(f"[OK] Seeded admin user '{email}' with id={user_id}.")
    return True


if __name__ == "__main__":
    ok = seed_admin()
    sys.exit(0 if ok else 1)
