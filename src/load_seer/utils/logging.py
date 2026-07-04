"""Shared logging setup."""

from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured with a standard formatter.

    Args:
        name: Logger name, typically ``__name__``.

    Returns:
        A logger writing to stderr at INFO level, configured once per process.
    """
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
    return logging.getLogger(name)
