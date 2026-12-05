from contextlib import contextmanager
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from collections.abc import Iterator


@contextmanager
def application_logging(directory: Path) -> Iterator[Path]:
    """Own one bounded UTF-8 application log without altering other loggers."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "sitetune-stm.log"
    handler = RotatingFileHandler(
        path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s [%(threadName)s] %(message)s"
    ))
    logger = logging.getLogger("sitetune_stm")
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield path
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous_level)
