-- Brain Tumor Detection and Classification Using Deep Learning
-- MySQL 8.0 Database Schema

CREATE DATABASE IF NOT EXISTS brain_tumor_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE brain_tumor_db;

-- 1. Users (clinicians/researchers & admins)
CREATE TABLE IF NOT EXISTS users (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    full_name VARCHAR(120) NOT NULL,
    email VARCHAR(255) NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role ENUM('user', 'admin') NOT NULL DEFAULT 'user',
    language VARCHAR(5) NOT NULL DEFAULT 'en',
    is_verified TINYINT(1) NOT NULL DEFAULT 0,
    is_active TINYINT(1) NOT NULL DEFAULT 1,
    last_login_at DATETIME NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT uq_users_email UNIQUE (email),
    INDEX idx_users_role (role),
    INDEX idx_users_verified (is_verified)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 2. Patients (owned by a registered user)
CREATE TABLE IF NOT EXISTS patients (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    user_id BIGINT UNSIGNED NOT NULL,
    patient_id VARCHAR(32) NOT NULL,
    full_name VARCHAR(150) NOT NULL,
    age TINYINT UNSIGNED NOT NULL,
    gender ENUM('Male', 'Female', 'Other') NOT NULL,
    phone VARCHAR(25) NULL,
    email VARCHAR(255) NULL,
    clinical_notes TEXT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT uq_patients_patient_id UNIQUE (patient_id),
    CONSTRAINT fk_patients_user FOREIGN KEY (user_id)
        REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_patients_user_id (user_id),
    INDEX idx_patients_full_name (full_name),
    INDEX idx_patients_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 3. Uploaded MRI Images + Quality Metrics
CREATE TABLE IF NOT EXISTS mri_images (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    patient_db_id BIGINT UNSIGNED NOT NULL,
    uploaded_by BIGINT UNSIGNED NOT NULL,
    original_filename VARCHAR(255) NOT NULL,
    stored_filename VARCHAR(255) NOT NULL,
    file_path VARCHAR(500) NOT NULL,
    preprocessed_path VARCHAR(500) NULL,
    file_size_bytes BIGINT UNSIGNED NOT NULL,
    mime_type VARCHAR(64) NOT NULL,
    width INT UNSIGNED NOT NULL,
    height INT UNSIGNED NOT NULL,
    blur_score DOUBLE NULL,
    brightness_score DOUBLE NULL,
    quality_status ENUM('PASS', 'WARN', 'FAIL') NOT NULL DEFAULT 'PASS',
    quality_notes VARCHAR(500) NULL,
    scan_date DATE NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT uq_mri_stored_filename UNIQUE (stored_filename),
    CONSTRAINT fk_mri_patient FOREIGN KEY (patient_db_id)
        REFERENCES patients(id) ON DELETE CASCADE,
    CONSTRAINT fk_mri_user FOREIGN KEY (uploaded_by)
        REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_mri_patient (patient_db_id),
    INDEX idx_mri_uploaded_by (uploaded_by),
    INDEX idx_mri_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 4. Classification Predictions (Single Models & Ensemble + Explainability)
CREATE TABLE IF NOT EXISTS predictions (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    patient_db_id BIGINT UNSIGNED NOT NULL,
    mri_image_id BIGINT UNSIGNED NOT NULL,
    requested_by BIGINT UNSIGNED NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    predicted_class VARCHAR(32) NOT NULL,
    confidence DECIMAL(6, 4) NOT NULL,
    probabilities_json JSON NOT NULL,
    individual_models_json JSON NULL,
    gradcam_path VARCHAR(500) NULL,
    explainability_method VARCHAR(64) NULL,
    inference_time_ms DECIMAL(10, 2) NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT fk_pred_patient FOREIGN KEY (patient_db_id)
        REFERENCES patients(id) ON DELETE CASCADE,
    CONSTRAINT fk_pred_mri FOREIGN KEY (mri_image_id)
        REFERENCES mri_images(id) ON DELETE CASCADE,
    CONSTRAINT fk_pred_user FOREIGN KEY (requested_by)
        REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_pred_patient (patient_db_id),
    INDEX idx_pred_mri (mri_image_id),
    INDEX idx_pred_class (predicted_class),
    INDEX idx_pred_model (model_name),
    INDEX idx_pred_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 5. U-Net Segmentation Results
CREATE TABLE IF NOT EXISTS segmentation_results (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    patient_db_id BIGINT UNSIGNED NOT NULL,
    mri_image_id BIGINT UNSIGNED NOT NULL,
    prediction_id BIGINT UNSIGNED NULL,
    requested_by BIGINT UNSIGNED NOT NULL,
    has_valid_mask TINYINT(1) NOT NULL DEFAULT 0,
    status_message VARCHAR(255) NOT NULL,
    mask_path VARCHAR(500) NULL,
    overlay_path VARCHAR(500) NULL,
    tumor_area_pixels INT UNSIGNED NOT NULL DEFAULT 0,
    total_area_pixels INT UNSIGNED NOT NULL DEFAULT 0,
    tumor_area_percent DECIMAL(6, 3) NOT NULL DEFAULT 0.000,
    mean_mask_confidence DECIMAL(6, 4) NULL,
    inference_time_ms DECIMAL(10, 2) NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT fk_seg_patient FOREIGN KEY (patient_db_id)
        REFERENCES patients(id) ON DELETE CASCADE,
    CONSTRAINT fk_seg_mri FOREIGN KEY (mri_image_id)
        REFERENCES mri_images(id) ON DELETE CASCADE,
    CONSTRAINT fk_seg_pred FOREIGN KEY (prediction_id)
        REFERENCES predictions(id) ON DELETE SET NULL,
    CONSTRAINT fk_seg_user FOREIGN KEY (requested_by)
        REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_seg_patient (patient_db_id),
    INDEX idx_seg_mri (mri_image_id),
    INDEX idx_seg_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 6. Real Model Evaluation Metrics (synced from saved_models/*/metrics.json)
CREATE TABLE IF NOT EXISTS model_performance (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    model_name VARCHAR(64) NOT NULL,
    display_name VARCHAR(100) NOT NULL,
    model_type ENUM('classification', 'ensemble', 'segmentation') NOT NULL,
    dataset_name VARCHAR(150) NOT NULL,
    image_size VARCHAR(32) NOT NULL,
    test_accuracy DECIMAL(6, 4) NULL,
    macro_precision DECIMAL(6, 4) NULL,
    macro_recall DECIMAL(6, 4) NULL,
    macro_f1 DECIMAL(6, 4) NULL,
    dice_coefficient DECIMAL(6, 4) NULL,
    iou_score DECIMAL(6, 4) NULL,
    ensemble_weight DECIMAL(6, 4) NULL,
    per_class_metrics_json JSON NULL,
    confusion_matrix_path VARCHAR(500) NULL,
    training_curves_path VARCHAR(500) NULL,
    metrics_file_path VARCHAR(500) NULL,
    evaluated_at DATETIME NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT uq_mp_model_name UNIQUE (model_name),
    INDEX idx_mp_type (model_type)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 7. Patient Activity & Report History
CREATE TABLE IF NOT EXISTS patient_history (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    patient_db_id BIGINT UNSIGNED NOT NULL,
    mri_image_id BIGINT UNSIGNED NULL,
    prediction_id BIGINT UNSIGNED NULL,
    segmentation_id BIGINT UNSIGNED NULL,
    created_by BIGINT UNSIGNED NOT NULL,
    event_type ENUM(
        'UPLOAD',
        'PREPROCESS',
        'CLASSIFICATION',
        'SEGMENTATION',
        'REPORT_GENERATED',
        'NOTE'
    ) NOT NULL,
    summary VARCHAR(500) NOT NULL,
    details_json JSON NULL,
    report_path VARCHAR(500) NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT fk_hist_patient FOREIGN KEY (patient_db_id)
        REFERENCES patients(id) ON DELETE CASCADE,
    CONSTRAINT fk_hist_mri FOREIGN KEY (mri_image_id)
        REFERENCES mri_images(id) ON DELETE SET NULL,
    CONSTRAINT fk_hist_pred FOREIGN KEY (prediction_id)
        REFERENCES predictions(id) ON DELETE SET NULL,
    CONSTRAINT fk_hist_seg FOREIGN KEY (segmentation_id)
        REFERENCES segmentation_results(id) ON DELETE SET NULL,
    CONSTRAINT fk_hist_user FOREIGN KEY (created_by)
        REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_hist_patient (patient_db_id),
    INDEX idx_hist_event (event_type),
    INDEX idx_hist_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
