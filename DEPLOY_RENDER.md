# Render deploy (prepared)
Build: pip install -r requirements-render.txt
Start: gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 180 wsgi:application
Env: PYTHON_VERSION=3.11.9 FLASK_ENV=production SECRET_KEY=<generate> DB_ENGINE=sqlite MAIL_DEV_MODE=true
Models included: CNN, EfficientNetB0, ViT, UNet best only. ResNet50 best (101MB) excluded: >50MB device upload and >100MB GitHub file limit; ensemble code already uses only available models. Selecting ResNet50 alone will error file-not-found.
Blockers/risks: Render free 512MB RAM - TensorFlow may OOM/slow cold start; SQLite/uploads ephemeral (reset on redeploy/restart); no MySQL on Render free.
Next: push this folder to new GitHub repo, Render New Web Service / Blueprint from render.yaml, sign in needed.
