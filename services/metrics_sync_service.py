"""
Synchronize real model evaluation JSON files under saved_models/ into the
MySQL `model_performance` table. Never fabricates metrics.
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any

from database import execute_query


def sync_metrics_to_db(saved_models_dir: Path, base_dir: Path) -> int:
    """
    Scan saved_models/*/metrics.json and upsert each record into `model_performance`.
    Returns the number of models synchronized.
    """
    if not saved_models_dir.exists():
        return 0

    synced = 0
    for metrics_file in sorted(saved_models_dir.glob("*/metrics.json")):
        data: dict[str, Any] = json.loads(metrics_file.read_text(encoding="utf-8"))
        model_name = data["model_name"]
        display_name = data.get("display_name", model_name.upper())
        model_type = data.get("model_type", "classification")
        dataset_name = data.get("dataset_name", "Unknown")
        image_size = data.get("image_size", "224x224")

        cm_path = data.get("confusion_matrix_path")
        curves_path = data.get("training_curves_path")
        rel_metrics = str(metrics_file.relative_to(base_dir)).replace("\\", "/")

        eval_dt = None
        if data.get("evaluated_at"):
            try:
                eval_dt = datetime.fromisoformat(data["evaluated_at"]).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            except ValueError:
                eval_dt = None

        execute_query(
            """
            INSERT INTO model_performance (
                model_name, display_name, model_type, dataset_name, image_size,
                test_accuracy, macro_precision, macro_recall, macro_f1,
                dice_coefficient, iou_score, ensemble_weight,
                per_class_metrics_json, confusion_matrix_path, training_curves_path,
                metrics_file_path, evaluated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                display_name = VALUES(display_name),
                model_type = VALUES(model_type),
                dataset_name = VALUES(dataset_name),
                image_size = VALUES(image_size),
                test_accuracy = VALUES(test_accuracy),
                macro_precision = VALUES(macro_precision),
                macro_recall = VALUES(macro_recall),
                macro_f1 = VALUES(macro_f1),
                dice_coefficient = VALUES(dice_coefficient),
                iou_score = VALUES(iou_score),
                ensemble_weight = VALUES(ensemble_weight),
                per_class_metrics_json = VALUES(per_class_metrics_json),
                confusion_matrix_path = VALUES(confusion_matrix_path),
                training_curves_path = VALUES(training_curves_path),
                metrics_file_path = VALUES(metrics_file_path),
                evaluated_at = VALUES(evaluated_at)
            """,
            (
                model_name,
                display_name,
                model_type,
                dataset_name,
                image_size,
                data.get("test_accuracy"),
                data.get("macro_precision"),
                data.get("macro_recall"),
                data.get("macro_f1"),
                data.get("dice_coefficient"),
                data.get("iou_score"),
                data.get("ensemble_weight"),
                json.dumps(data.get("per_class_metrics"))
                if data.get("per_class_metrics") is not None
                else None,
                cm_path,
                curves_path,
                rel_metrics,
                eval_dt,
            ),
            fetch="none",
            commit=True,
        )
        synced += 1
    return synced
