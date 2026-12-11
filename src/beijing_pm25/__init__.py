"""Beijing PM2.5 Time-Series Forecasting MLOps Package."""

from loguru import logger

__version__ = "0.1.0"


def main() -> None:
    """Entrypoint verifikasi paket beijing-pm25."""
    logger.info("beijing-pm25 v{} siap digunakan.", __version__)
