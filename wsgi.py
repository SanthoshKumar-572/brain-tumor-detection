import os
from app import create_app
application = create_app(os.getenv("FLASK_ENV", "production"))
app = application
if __name__ == "__main__":
    application.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
