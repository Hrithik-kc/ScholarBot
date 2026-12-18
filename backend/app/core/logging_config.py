import logging
import os


LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging(level: str | None = None) -> None:
    """Configure root logging for ScholarBot if no handlers are attached yet."""
    log_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(level=log_level, format=LOG_FORMAT)
    else:
        root_logger.setLevel(log_level)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger with default configuration ensured."""
    setup_logging()
    return logging.getLogger(name)
