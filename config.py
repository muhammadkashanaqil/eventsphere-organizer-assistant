# """Settings are read from environment variables on every call (easy to test)."""
# import os


# def _get(name: str, default: str = "") -> str:
#     return os.environ.get(name, default).strip()


# def api_key() -> str:            # secret shared with the Java backend
#     return _get("ASSISTANT_API_KEY")


# def java_base_url() -> str:      # e.g. https://your-java-backend.example.com
#     return _get("JAVA_BASE_URL").rstrip("/")


# def gemini_key() -> str:
#     return _get("GEMINI_API_KEY")


# def gemini_model() -> str:       # must support function calling; check AI Studio for current names
#     return _get("GEMINI_MODEL", "gemini-3.8-flash")


# def tz_offset_hours() -> int:    # Pakistan = +5 (no daylight saving)
#     try:
#         return int(_get("TZ_OFFSET_HOURS", "5"))
#     except ValueError:
#         return 5


# def datetime_style() -> str:     # how date-times are sent to Java: utc | offset | local
#     s = _get("DATETIME_STYLE", "utc").lower()
#     return s if s in ("utc", "offset", "local") else "utc"


import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def api_key() -> str:
    return _get("ASSISTANT_API_KEY")


def java_base_url() -> str:
    return _get("JAVA_BASE_URL").rstrip("/")


def gemini_key() -> str:
    return _get("GEMINI_API_KEY")


def gemini_model() -> str:
    return _get("GEMINI_MODEL", "gemini-3.8-flash")


def tz_offset_hours() -> int:
    try:
        return int(_get("TZ_OFFSET_HOURS", "5"))
    except ValueError:
        return 5


def datetime_style() -> str:
    s = _get("DATETIME_STYLE", "utc").lower()
    return s if s in ("utc", "offset", "local") else "utc"
