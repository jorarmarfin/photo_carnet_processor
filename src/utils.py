import logging
from pathlib import Path
from datetime import datetime
import json

def setup_logging(log_dir: Path, console_level=logging.INFO, file_level=logging.INFO):
    log_dir.mkdir(parents=True, exist_ok=True)
    log_filename = log_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.DEBUG,  # Set to DEBUG to capture all messages
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    # Set specific levels for handlers
    for handler in logging.root.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.setLevel(file_level)
        elif isinstance(handler, logging.StreamHandler):
            handler.setLevel(console_level)

    return logging.getLogger(__name__)

def create_dirs(config):
    config.input_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.error_dir.mkdir(parents=True, exist_ok=True)
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.json_dir.mkdir(parents=True, exist_ok=True)
    config.logs_dir.mkdir(parents=True, exist_ok=True)

def save_json_metadata(path: Path, metadata: dict):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)


def load_json_metadata(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
