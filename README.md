# Brain Tumor Detection and Classification Using Deep Learning

**Live demo:** https://brain-tumor-detection-rlv7.onrender.com  
**Health check:** https://brain-tumor-detection-rlv7.onrender.com/health

> Research prototype for academic purposes. It does not replace professional medical diagnosis.

## Features
- MRI upload and preprocessing (quality check, denoise, CLAHE)
- Classification: Custom CNN, EfficientNetB0, Vision Transformer, and ensemble (ResNet50 code included; checkpoint excluded from the light Render deploy)
- U-Net tumor segmentation
- Grad-CAM / Attention Rollout explainability
- Patient records, prediction history, PDF reports
- English / Tamil interface
- Admin/user roles with login

## Screenshots
No UI screenshot is committed in this repository yet; open the live demo above to see the login and dashboard. Model training curves and confusion matrices are generated under `saved_models/<model>/` in the full local project.

## Render free-tier limitations
- Free instance has 512 MB RAM and sleeps when idle; first request can take about a minute.
- TensorFlow is heavy: models are loaded one at a time and Gunicorn runs 1 worker / 1 thread to reduce memory restarts, but classification can still be slow or restart on the free tier. Do not treat the free demo as stable production hosting.
- SQLite database and uploads are ephemeral on Render free and reset on redeploy/restart.
- ResNet50 checkpoint is not in the light deploy (file too large); selecting ResNet50 alone can error.

---

## Project Structure

```text
Brain_tumor/
├── app.py                      # Flask application factory, CSRF, session timeout, error handlers
├── config.py                   # Environment-driven configuration (.env)
├── database.py                 # MySQL 8 connection pooling, parameterized queries, CLI test
├── requirements.txt            # Pinned compatible dependencies (TF 2.15.1, Flask 3.0.3, etc.)
├── .env.example                # Environment variable template
├── PROGRESS.md                 # Running chronological build & verification log
├── blueprints/                 # Flask blueprints (auth, patients, upload, preprocessing, prediction, segmentation, history, reports, admin, main)
├── models/                     # CNN, ResNet50, EfficientNetB0, ViT, Ensemble, U-Net, lazy singleton ModelRegistry
├── preprocessing/              # Image quality (blur/brightness/resolution), bilateral denoise, CLAHE, training-only augmentation
├── explainability/             # Grad-CAM (CNN/ResNet50/EfficientNetB0) + Attention Rollout (ViT)
├── reports/                    # ReportLab PDF generator built from DB records
├── services/                   # Email (SMTP / DEV mode), inference & segmentation orchestration, DB metrics sync
├── utils/                      # Role decorators, ownership checks, Pillow verification, timed tokens
├── train/                      # Dataset download, deduplication/PID split prep, demo & full training, U-Net training, evaluation
├── database/                   # schema.sql (7 tables with PKs/FKs/indexes), seed_admin.py
├── templates/                  # Responsive Bootstrap 5 + Chart.js templates
├── static/                     # Custom medical CSS
├── saved_models/               # Trained .keras checkpoints, class_indices.json, metrics.json, history.json, plots
├── uploads/                    # Private MRI/preprocessed/Grad-CAM/segmentation/PDF storage (auth-gated routes only)
├── tests/                      # pytest suite (auth, RBAC, DB isolation, upload validation, ML, leakage, PDF)
├── scripts/                    # Live HTTP CSRF smoke test & PPTX generator
└── docs/                       # Architecture, DFD/UML, dataset report, testing report, project report, viva Q&A, PPTX
```

---

## Quick Start (From Scratch on Windows 10/11)

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Verified on Python `3.11.9` with `tensorflow==2.15.1`, `Flask==3.0.3`, `mysql-connector-python==8.4.0`.)*

### 2. Configure Environment & MySQL 8 Database
```powershell
Copy-Item .env.example .env
```
Edit `.env` with:
- A unique 64-character `SECRET_KEY`
- Your MySQL 8 credentials (`DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME=brain_tumor_db`)
- Optional `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME`/`KAGGLE_KEY`, or `~/.kaggle/kaggle.json`)

Import the schema, seed the admin user, and verify connectivity:
```powershell
Get-Content database\schema.sql -Raw | mysql -u root -p
python database\seed_admin.py
python database.py
```

### 3. Download & Prepare Datasets
```powershell
python train\download_datasets.py
python train\prepare_data.py
```
- **Classification**: `masoudnickparvar/brain-tumor-mri-dataset` (`Training/` & `Testing/`, SHA-256 + perceptual hash deduplication, stratified 85/15 train/val split, Testing strictly held out).
- **Segmentation**: Jun Cheng Figshare (`10.6084/m9.figshare.1512427`, 3,064 `.mat` slices across 233 patients converted via `h5py` to PNG image/mask pairs with strict zero-PID-overlap 70/15/15 split).

### 4. Train Models
- **Demo-scale CPU training** (2,000 train / 400 val / 400 test, `128x128`, ViT `96x96`, max 5 epochs):
  ```powershell
  python train\train_demo.py
  python train\train_unet.py --img-size 128 --batch-size 16 --epochs 4 --base-filters 16
  ```
- **Full-scale GPU training** (or Colab):
  ```powershell
  python train\train_classifiers.py --img-size 224
  python train\evaluate.py
  python train\train_unet.py --img-size 128 --epochs 15
  ```

### 5. Launch the Web Application
```powershell
python app.py
```
Open `http://127.0.0.1:5000` in your browser.
- Default seeded admin email/password comes from `.env` (`SEED_ADMIN_EMAIL` / `SEED_ADMIN_PASSWORD`).
- With `MAIL_DEV_MODE=True`, email verification and password reset links are printed directly to the server console and flashed in the UI for local testing.

### 6. Run Tests & Translation Check
```powershell
python tools\check_translations.py
pytest -v tests\
```

---

## Multilingual Support (i18n) & How to Add a New Language

The application supports **English (`en`)** and **Tamil (`ta`)** out of the box, with local `Noto Sans Tamil` fonts in `static/fonts/` and complex-script Tamil PDF shaping.

To add a new language (e.g., Hindi `hi`, Telugu `te`, or Malayalam `ml`), follow **3 steps**:
1. Copy `i18n/en.json` to `i18n/<code>.json` (e.g., `i18n/hi.json`) as UTF-8.
2. Translate all values while keeping `{placeholder}` tokens intact (e.g., `{name}`, `{conf}`). Run `python tools\check_translations.py` to verify zero missing keys and zero placeholder mismatches.
3. Add one line to `SUPPORTED` in `utils/i18n.py` (e.g., `"hi": "हिन्दी"`).
