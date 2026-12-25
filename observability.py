# observability.py
"""Налаштування трасування LangGraph через LangSmith (EU endpoint)."""

import logging
import os

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


def configure_observability(project_name: str = "hw-final-proteomics-mas") -> bool:
    """Вмикає LangSmith tracing, якщо задано LANGSMITH_API_KEY у .env або оточенні."""
    load_dotenv()

    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    if not api_key:
        logger.warning("[observability] LANGSMITH_API_KEY не знайдено — трасування вимкнено.")
        return False

    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com")
    os.environ.setdefault("LANGSMITH_PROJECT", project_name)
    logger.info(
        "[observability] LangSmith увімкнено (project=%s, endpoint=%s).",
        os.environ["LANGSMITH_PROJECT"],
        os.environ["LANGSMITH_ENDPOINT"],
    )
    return True