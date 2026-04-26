import logging
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "coco.log"
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


class CleanFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return ANSI_ESCAPE_RE.sub("", super().format(record))


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    if getattr(root, "_coco_logging_configured", False):
        return logging.getLogger("coco")

    root.setLevel(level)
    formatter = CleanFormatter(
        fmt="%(asctime)s | %(levelname)-8s | pid=%(process)d | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    root.handlers.clear()
    root.addHandler(console)
    root.addHandler(file_handler)
    root._coco_logging_configured = True

    logging.getLogger("werkzeug").setLevel(logging.INFO)
    logging.captureWarnings(True)

    logger = logging.getLogger("coco")
    logger.info("logging initialized file=%s", LOG_FILE)
    return logger
