"""
Idempotent admin account seeding script.
Reads SEED_ADMIN_NAME, SEED_ADMIN_EMAIL, and SEED_ADMIN_PASSWORD from .env.
Run from project root: python database/seed_admin.py

The core logic lives in database.py:seed_admin_from_env (database.py shadows
this folder on import, so `database.seed_admin` is not importable). The app
also calls it on every startup, so running this manually is optional.
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
load_dotenv(BASE_DIR / ".env")

from database import seed_admin_from_env  # noqa: E402


def seed_admin() -> bool:
    """Ensure the env-configured admin exists verified/active; see database.py."""
    ok = seed_admin_from_env()
    if not ok:
        print(
            "[ERROR] SEED_ADMIN_EMAIL and SEED_ADMIN_PASSWORD must be set in .env.",
            file=sys.stderr,
        )
    return ok


if __name__ == "__main__":
    sys.exit(0 if seed_admin() else 1)
