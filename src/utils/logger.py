
"""
NormYOLO logging utilities.
"""

import logging
import os


def create_logger(
    name: str = "NormYOLO",
    log_dir: str = "outputs/logs",
    filename: str = "normyolo.log",
    level: int = logging.INFO,
):

    os.makedirs(
        log_dir,
        exist_ok=True,
    )

    logger = logging.getLogger(name)

    logger.setLevel(level)
    logger.propagate = False

    # Avoid duplicate handlers when called more than once.
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(
        os.path.join(log_dir, filename),
        encoding="utf-8",
    )

    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()

    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def log_metrics(
    logger,
    metrics,
    prefix="Metrics",
):

    formatted = " | ".join(
        f"{key}: {value}"
        for key, value in metrics.items()
    )

    logger.info(
        "%s | %s",
        prefix,
        formatted,
    )
