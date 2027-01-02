"""DB layer: SQLite default (Render free), MySQL if DB_ENGINE=mysql."""
import os, re, sqlite3, sys
from contextlib import contextmanager
from pathlib import Path
from config import BaseConfig
BASE=Path(__file__).resolve().parent
ENGINE=os.getenv("DB_ENGINE","sqlite").lower()
SQLITE_PATH=os.getenv("SQLITE_PATH", str(BASE/"brain_tumor.db"))
SCHEMA="""
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT,full_name TEXT NOT NULL,email TEXT NOT NULL UNIQUE,password_hash TEXT NOT NULL,role TEXT NOT NULL DEFAULT 'user',language TEXT NOT NULL DEFAULT 'en',is_verified INTEGER NOT NULL DEFAULT 0,is_active INTEGER NOT NULL DEFAULT 1,last_login_at TEXT,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS patients(id INTEGER PRIMARY KEY AUTOINCREMENT,user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,patient_id TEXT NOT NULL UNIQUE,full_name TEXT NOT NULL,age INTEGER NOT NULL,gender TEXT NOT NULL,phone TEXT,email TEXT,clinical_notes TEXT,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS mri_images(id INTEGER PRIMARY KEY AUTOINCREMENT,patient_db_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,uploaded_by INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,original_filename TEXT NOT NULL,stored_filename TEXT NOT NULL UNIQUE,file_path TEXT NOT NULL,preprocessed_path TEXT,file_size_bytes INTEGER NOT NULL,mime_type TEXT NOT NULL,width INTEGER NOT NULL,height INTEGER NOT NULL,blur_score REAL,brightness_score REAL,quality_status TEXT NOT NULL DEFAULT 'PASS',quality_notes TEXT,scan_date TEXT,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY AUTOINCREMENT,patient_db_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,mri_image_id INTEGER NOT NULL REFERENCES mri_images(id) ON DELETE CASCADE,requested_by INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,model_name TEXT NOT NULL,predicted_class TEXT NOT NULL,confidence REAL NOT NULL,probabilities_json TEXT NOT NULL,individual_models_json TEXT,gradcam_path TEXT,explainability_method TEXT,inference_time_ms REAL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS segmentation_results(id INTEGER PRIMARY KEY AUTOINCREMENT,patient_db_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,mri_image_id INTEGER NOT NULL REFERENCES mri_images(id) ON DELETE CASCADE,prediction_id INTEGER REFERENCES predictions(id) ON DELETE SET NULL,requested_by INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,has_valid_mask INTEGER NOT NULL DEFAULT 0,status_message TEXT NOT NULL,mask_path TEXT,overlay_path TEXT,tumor_area_pixels INTEGER NOT NULL DEFAULT 0,total_area_pixels INTEGER NOT NULL DEFAULT 0,tumor_area_percent REAL NOT NULL DEFAULT 0,mean_mask_confidence REAL,inference_time_ms REAL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS model_performance(id INTEGER PRIMARY KEY AUTOINCREMENT,model_name TEXT NOT NULL UNIQUE,display_name TEXT NOT NULL,model_type TEXT NOT NULL,dataset_name TEXT NOT NULL,image_size TEXT NOT NULL,test_accuracy REAL,macro_precision REAL,macro_recall REAL,macro_f1 REAL,dice_coefficient REAL,iou_score REAL,ensemble_weight REAL,per_class_metrics_json TEXT,confusion_matrix_path TEXT,training_curves_path TEXT,metrics_file_path TEXT,evaluated_at TEXT,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS patient_history(id INTEGER PRIMARY KEY AUTOINCREMENT,patient_db_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,mri_image_id INTEGER REFERENCES mri_images(id) ON DELETE SET NULL,prediction_id INTEGER REFERENCES predictions(id) ON DELETE SET NULL,segmentation_id INTEGER REFERENCES segmentation_results(id) ON DELETE SET NULL,created_by INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,event_type TEXT NOT NULL,summary TEXT NOT NULL,details_json TEXT,report_path TEXT,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
"""
def _sqlite_conn():
    c=sqlite3.connect(SQLITE_PATH); c.row_factory=sqlite3.Row; c.execute("PRAGMA foreign_keys=ON"); c.executescript(SCHEMA); return c
def _translate(q):
    q=re.sub(r"\bNOW\s*\(\s*\)","CURRENT_TIMESTAMP",q.replace("%s","?"),flags=re.IGNORECASE)
    if "ON DUPLICATE KEY UPDATE" in q:
        head,upd=q.split("ON DUPLICATE KEY UPDATE",1)
        upd=re.sub(r"VALUES\((\w+)\)",r"excluded.\1",upd)
        q=head+" ON CONFLICT(model_name) DO UPDATE SET "+upd
    return q
_pool=None
def _mysql_pool():
    global _pool
    if _pool is None:
        from mysql.connector.pooling import MySQLConnectionPool
        _pool=MySQLConnectionPool(pool_name="brain_tumor_pool",pool_size=BaseConfig.DB_POOL_SIZE,pool_reset_session=True,host=BaseConfig.DB_HOST,port=BaseConfig.DB_PORT,user=BaseConfig.DB_USER,password=BaseConfig.DB_PASSWORD,database=BaseConfig.DB_NAME,charset="utf8mb4")
    return _pool
def get_db_connection():
    return _sqlite_conn() if ENGINE!="mysql" else _mysql_pool().get_connection()
@contextmanager
def db_cursor(dictionary=True,commit=False):
    conn=get_db_connection()
    try:
        cur=conn.cursor() if ENGINE!="mysql" else conn.cursor(dictionary=dictionary)
        yield cur
        if commit: conn.commit()
    except Exception:
        conn.rollback(); raise
    finally:
        try: cur.close()
        except: pass
        conn.close()
def execute_query(query,params=None,fetch="all",commit=False):
    if ENGINE!="mysql": query=_translate(query)
    with db_cursor(dictionary=True,commit=commit) as cur:
        cur.execute(query,params or ())
        if fetch=="all":
            rows=cur.fetchall(); return [dict(r) for r in rows] if ENGINE!="mysql" else rows
        if fetch=="one":
            r=cur.fetchone(); return dict(r) if (r is not None and ENGINE!="mysql") else r
        if fetch=="lastrowid": return cur.lastrowid
        return None
def test_connection():
    try:
        print(execute_query("SELECT COUNT(*) AS c FROM users",fetch="one")); return True
    except Exception as e:
        print(f"[ERROR] {e}"); return False
if __name__=="__main__":
    sys.exit(0 if test_connection() else 1)

def seed_admin_from_env():
    """Ensure the SEED_ADMIN_* admin exists, verified/active, role=admin.

    Idempotent/self-healing and safe on every startup: recreates the admin
    after an ephemeral-DB reset (Render free SQLite), and promotes an
    existing unverified registration with the same email (which login would
    otherwise block on email verification), resetting its password to
    SEED_ADMIN_PASSWORD so the env vars stay the source of truth.
    No-op returning False when the vars are unset; never creates a default
    admin with a guessable password. Lives here (not database/seed_admin.py)
    because database.py shadows the database/ folder on import.
    """
    email = os.getenv("SEED_ADMIN_EMAIL", "").strip().lower()
    password = os.getenv("SEED_ADMIN_PASSWORD", "").strip()
    full_name = os.getenv("SEED_ADMIN_NAME", "System Administrator").strip() or "System Administrator"
    if not email or not password:
        return False
    import bcrypt
    password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8")
    existing = execute_query("SELECT id FROM users WHERE email = %s", (email,), fetch="one")
    if existing:
        execute_query(
            "UPDATE users SET full_name = %s, password_hash = %s, role = 'admin', is_verified = 1, is_active = 1 WHERE id = %s",
            (full_name, password_hash, existing["id"]), fetch="none", commit=True)
    else:
        execute_query(
            "INSERT INTO users (full_name, email, password_hash, role, is_verified, is_active) VALUES (%s, %s, %s, 'admin', 1, 1)",
            (full_name, email, password_hash), fetch="none", commit=True)
    print(f"[OK] Admin user '{email}' ensured verified/active with role=admin.")
    return True
