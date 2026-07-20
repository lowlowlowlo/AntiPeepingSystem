import os
import warnings


def configure_runtime_environment(base_dir: str):
    yolo_config_dir = os.path.join(base_dir, ".yolo_config")
    os.makedirs(yolo_config_dir, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", yolo_config_dir)
    warnings.filterwarnings(
        "ignore",
        message="Error fetching version info.*",
        category=UserWarning,
        module="albumentations.check_version",
    )
