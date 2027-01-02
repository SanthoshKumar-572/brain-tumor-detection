import os
for k in ("TF_NUM_INTEROP_THREADS","TF_NUM_INTRAOP_THREADS","OMP_NUM_THREADS"):
    os.environ.setdefault(k,"1")
import os
from app import create_app
application = create_app(os.getenv("FLASK_ENV", "production"))
app = application
if __name__ == "__main__":
    application.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
