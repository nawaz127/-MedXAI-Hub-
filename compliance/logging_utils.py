import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, Any


LOG_HEADERS = [
    "timestamp",
    "user_id",
    "modality",
    "model_name",
    "level",          # e.g. L1/L2/L3 for SkinBench, or "" for others
    "pred_class",
    "confidence",
]


def init_log(log_path: Path):
    """
    Create CSV file with header if it doesn't exist.
    """
    if not log_path.exists():
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(LOG_HEADERS)


def log_prediction(
    log_path: Path,
    modality: str,
    model_name: str,
    result: Dict[str, Any],
    user_id: str = "demo_user",
    level: str = "",
):
    """
    Append a single prediction row to CSV log.
    """
    init_log(log_path)
    row = [
        datetime.utcnow().isoformat(),
        user_id,
        modality,
        model_name,
        level,
        result.get("pred_class", ""),
        result.get("confidence", ""),
    ]
    with log_path.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)
