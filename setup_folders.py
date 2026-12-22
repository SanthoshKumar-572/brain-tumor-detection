"""
Creates the complete project directory structure matching the project specification.
Run from project root: python setup_folders.py
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DIRECTORIES = [
    "blueprints",
    "models",
    "preprocessing",
    "explainability",
    "reports",
    "services",
    "utils",
    "train",
    "tests",
    "dataset",
    "dataset/classification",
    "dataset/segmentation",
    "dataset/segmentation/raw",
    "dataset/segmentation/processed",
    "dataset/segmentation/processed/images",
    "dataset/segmentation/processed/masks",
    "saved_models",
    "saved_models/cnn",
    "saved_models/resnet50",
    "saved_models/efficientnetb0",
    "saved_models/vit",
    "saved_models/unet",
    "saved_models/ensemble",
    "uploads",
    "uploads/raw",
    "uploads/preprocessed",
    "uploads/gradcam",
    "uploads/segmentation",
    "uploads/reports",
    "logs",
    "static",
    "static/css",
    "static/js",
    "static/images",
    "templates",
    "templates/errors",
    "database",
    "docs",
    "docs/screenshots",
]

PYTHON_PACKAGES = [
    "blueprints",
    "models",
    "preprocessing",
    "explainability",
    "reports",
    "services",
    "utils",
    "train",
    "tests",
]


def create_project_structure() -> None:
    created = 0
    for rel_dir in DIRECTORIES:
        target = BASE_DIR / rel_dir
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            created += 1
            print(f"[CREATED] {rel_dir}/")
        else:
            print(f"[EXISTS]  {rel_dir}/")

    init_created = 0
    for pkg_dir in PYTHON_PACKAGES:
        init_file = BASE_DIR / pkg_dir / "__init__.py"
        if not init_file.exists():
            init_file.touch()
            init_created += 1

    print(
        f"\nDone. Directories created: {created} (total checked: {len(DIRECTORIES)}), "
        f"__init__.py created: {init_created}."
    )


if __name__ == "__main__":
    create_project_structure()
