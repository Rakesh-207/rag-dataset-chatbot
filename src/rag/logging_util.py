"""Logging helpers.

The Streamlit UI owns ``stdout``, so every log line in the RAG engine is
written to ``stderr``.  Use :func:`get_logger` everywhere instead of ``print``
or bare ``logging.getLogger`` so handlers stay consistent.
"""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s :: %(message)s"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger writing formatted records to ``stderr``.

    Handlers are attached only once per logger name, so repeated calls (e.g.
    across modules and reloads) never duplicate log lines.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger
