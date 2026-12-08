"""Settings are read from environment variables on every call (easy to test)."""
import os
from pathlib import Path


def load_dotenv(path=None) -> None:
    """Local convenience: read KEY=value lines from a .env file next to this code.
    Real environment variables always win. On Vercel there is no .env file, so nothing happens."""
    f = Path(path) if path else Path(__file__).with_name(".env")
    if not f.is_file():
        return
    for line in f.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def api_key() -> str:            # secret shared with the Java backend
    return _get("ASSISTANT_API_KEY")


def java_base_url() -> str:      # e.g. https://your-java-backend.example.com
    return _get("JAVA_BASE_URL").rstrip("/")


def gemini_key() -> str:
    return _get("GEMINI_API_KEY")


def gemini_model() -> str:       # must support function calling; check AI Studio for current names
    return _get("GEMINI_MODEL", "gemini-3.8-flash")


def gemini_timeout_seconds() -> int:   # max wait for Gemini to answer (first piece), per call
    try:
        return max(10, int(_get("GEMINI_TIMEOUT_SECONDS", "40")))
    except ValueError:
        return 40


def gemini_thinking() -> str:          # how long the model "thinks" before answering. Less = much faster.
    # low | minimal | medium | high  (Gemini 3 models)  |  off (thinking_budget=0, Gemini 2.5 models)  |  default (let Google decide)
    v = _get("GEMINI_THINKING", "low").lower()
    return v if v in ("minimal", "low", "medium", "high", "off", "default") else "low"


def tz_offset_hours() -> int:    # Pakistan = +5 (no daylight saving)
    try:
        return int(_get("TZ_OFFSET_HOURS", "5"))
    except ValueError:
        return 5


def datetime_style() -> str:     # how date-times are sent to Java: utc | offset | local
    s = _get("DATETIME_STYLE", "utc").lower()
    return s if s in ("utc", "offset", "local") else "utc"


def missing_settings() -> list:
    """Names (never values) of required settings that are empty."""
    need = {"ASSISTANT_API_KEY": api_key(), "JAVA_BASE_URL": java_base_url(), "GEMINI_API_KEY": gemini_key()}
    return [k for k, v in need.items() if not v]
