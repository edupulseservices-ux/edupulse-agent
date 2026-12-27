"""Environment-backed configuration with strict loopback defaults."""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(env_path: Path) -> None:
    """Minimal .env loader (no extra dependency, never overrides explicit env)."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(ROOT / ".env")


def is_loopback_url(url: str) -> bool:
    """Return True only if URL uses http(s) and points to a loopback address."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = parsed.hostname
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def assert_loopback_url(url: str, label: str = "MODEL_BASE_URL") -> str:
    """Reject non-loopback URLs to enforce the zero-service local boundary."""
    if not is_loopback_url(url):
        raise ValueError(
            f"{label} must resolve to localhost/loopback (got {url!r}). "
            "Remote model endpoints are disabled by the zero-service policy."
        )
    return url.rstrip("/")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    files_dir: Path
    backups_dir: Path
    db_path: Path
    model_backend: str
    model_base_url: str
    model_name: str
    model_timeout_seconds: float
    edupulse_model_path: str
    max_agent_steps: int
    max_tool_calls: int
    max_context_chars: int
    max_history_messages: int
    max_tool_output_chars: int
    max_upload_bytes: int
    app_host: str
    app_port: int

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    data_dir = Path(os.environ.get("AGENT_DATA_DIR", str(ROOT / "data"))).resolve()
    model_url = os.environ.get("MODEL_BASE_URL") or os.environ.get(
        "MODEL_URL", "http://127.0.0.1:11434"
    )
    settings = Settings(
        data_dir=data_dir,
        files_dir=data_dir / "files",
        backups_dir=data_dir / "backups",
        db_path=data_dir / "agent.sqlite3",
        model_backend=os.environ.get("MODEL_BACKEND", "http").strip().lower(),
        model_base_url=assert_loopback_url(model_url, "MODEL_BASE_URL"),
        model_name=os.environ.get("MODEL_NAME", "your-local-instruct-model").strip(),
        model_timeout_seconds=float(os.environ.get("MODEL_TIMEOUT_SECONDS", "90")),
        edupulse_model_path=os.environ.get("EDUPULSE_MODEL_PATH", "").strip(),
        max_agent_steps=max(1, min(int(os.environ.get("MAX_AGENT_STEPS", "6")), 20)),
        max_tool_calls=max(1, min(int(os.environ.get("MAX_TOOL_CALLS", "8")), 30)),
        max_context_chars=max(2000, int(os.environ.get("MAX_CONTEXT_CHARS", "16000"))),
        max_history_messages=max(2, int(os.environ.get("MAX_HISTORY_MESSAGES", "12"))),
        max_tool_output_chars=max(200, int(os.environ.get("MAX_TOOL_OUTPUT_CHARS", "4000"))),
        max_upload_bytes=max(1024, int(os.environ.get("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))),
        app_host=os.environ.get("APP_HOST", "127.0.0.1").strip(),
        app_port=int(os.environ.get("APP_PORT", "8000")),
    )
    settings.ensure_dirs()
    return settings


# Module-level convenience defaults (callers/tests can also pass custom Settings/db_path)
settings = load_settings()
DATA_DIR = settings.data_dir
FILES_DIR = settings.files_dir
BACKUPS_DIR = settings.backups_dir
DB_PATH = settings.db_path
