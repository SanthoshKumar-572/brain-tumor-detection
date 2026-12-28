# Brain Tumor Detection and Classification Using Deep Learning

Final-year / academic project. **Local run is the main demo** (live Render link is optional).

**Optional live demo:** https://brain-tumor-detection-rlv7.onrender.com  
**Health check:** https://brain-tumor-detection-rlv7.onrender.com/health

> Research prototype for academic purposes. It does not replace professional medical diagnosis.

## Project explanation (for viva)
1. User logs in and adds a patient.
2. User uploads a brain MRI image.
3. System checks image quality and preprocesses it (denoise, CLAHE contrast).
4. A deep-learning model classifies the MRI: glioma, meningioma, pituitary tumor, or no tumor.
5. Grad-CAM / Attention Rollout shows which image region influenced the prediction.
6. U-Net segmentation highlights the tumor region when a tumor is predicted.
7. Result, confidence, history, and a PDF report are saved for the patient.

Models: Custom CNN, EfficientNetB0, Vision Transformer, ensemble of available models, and U-Net for segmentation. ResNet50 code is included; its large checkpoint is not in this light repository.

## Run locally (recommended)
Requirements: Python 3.11, pip, 8 GB RAM recommended. Trained checkpoints must exist in `saved_models/<model>/best_model.keras` (CNN, EfficientNetB0, ViT, U-Net in this repo).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements-render.txt
```

Create `.env` from `.env.example`, set a strong `SECRET_KEY`, then use SQLite for a simple local demo:

```bash
# Windows PowerShell
$env:DB_ENGINE="sqlite"; $env:MAIL_DEV_MODE="true"; $env:FLASK_ENV="development"
python app.py
```

```bash
# Linux/Mac
DB_ENGINE=sqlite MAIL_DEV_MODE=true FLASK_ENV=development python app.py
```

Open http://127.0.0.1:5000 and register/login. For MySQL mode, install `requirements.txt`, create the database from `database/schema.sql`, and set the `DB_*` values in `.env`.

## Features
- MRI upload and preprocessing (quality check, denoise, CLAHE)
- Classification with CNN / EfficientNetB0 / ViT / ensemble
- U-Net tumor segmentation
- Grad-CAM / Attention Rollout explainability
- Patient records, prediction history, PDF reports
- English / Tamil interface, admin/user roles

## Screenshots
No UI screenshot is committed yet; run locally to show login, upload, prediction, Grad-CAM, segmentation, and report pages in viva. Training curves/confusion matrices are generated under `saved_models/<model>/` in the full local project.

## Limitations
- Academic prototype only, not medical diagnosis.
- Render free tier (512 MB, sleeps when idle, ephemeral SQLite/uploads) can be slow or restart with TensorFlow; local run is more reliable for demonstration.
- ResNet50 checkpoint excluded from light repo due to size.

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
