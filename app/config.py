"""Configuration loader for Avatar Copilot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _resolve_path(value: str, base: Path = PROJECT_ROOT) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


@dataclass
class Settings:
    """Runtime settings loaded from environment variables and `.env`."""

    app_mode: str = "practice"  # practice | disclosed_live
    require_consent: bool = True

    api_host: str = "127.0.0.1"
    api_port: int = 8765

    audio_sample_rate: int = 16000
    audio_channels: int = 1
    audio_block_ms: int = 30
    audio_input_device: str = ""

    vad_backend: str = "auto"  # auto | silero | energy
    vad_energy_threshold: float = 0.015
    vad_silence_ms: int = 900
    vad_min_speech_ms: int = 350

    stt_backend: str = "auto"  # auto | mlx-whisper | faster-whisper | mock
    whisper_model: str = "small"
    whisper_language: str = "en"

    llm_backend: str = "auto"  # auto | ollama | gemini | fallback
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    rag_backend: str = "auto"  # auto | chroma | local
    rag_top_k: int = 4

    tts_backend: str = "auto"  # auto | piper | macos_say | elevenlabs | silent
    piper_bin: str = "piper"
    piper_model_path: Path = field(
        default_factory=lambda: _resolve_path("assets/voice/en_US-lessac-medium.onnx")
    )
    macos_voice: str = "Samantha"
    macos_speech_rate: int = 185
    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = ""

    avatar_backend: str = "preview"  # preview | liveportrait | wav2lip
    avatar_portrait_path: Path = field(
        default_factory=lambda: _resolve_path("assets/avatar/portrait.png")
    )
    liveportrait_dir: str = ""
    liveportrait_python: str = ""
    wav2lip_dir: str = ""
    wav2lip_python: str = ""

    db_path: Path = field(default_factory=lambda: _resolve_path("data/avatar_copilot.db"))
    knowledge_dir: Path = field(default_factory=lambda: _resolve_path("app/knowledge"))
    assets_dir: Path = field(default_factory=lambda: _resolve_path("assets"))

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        target = env_file or (PROJECT_ROOT / ".env")
        if load_dotenv is not None and target.exists():
            load_dotenv(dotenv_path=target, override=False)

        return cls(
            app_mode=os.getenv("APP_MODE", "practice").strip() or "practice",
            require_consent=_env_bool("REQUIRE_CONSENT", True),
            api_host=os.getenv("API_HOST", "127.0.0.1").strip(),
            api_port=_env_int("API_PORT", 8765),
            audio_sample_rate=_env_int("AUDIO_SAMPLE_RATE", 16000),
            audio_channels=_env_int("AUDIO_CHANNELS", 1),
            audio_block_ms=_env_int("AUDIO_BLOCK_MS", 30),
            audio_input_device=os.getenv("AUDIO_INPUT_DEVICE", "").strip(),
            vad_backend=os.getenv("VAD_BACKEND", "auto").strip().lower(),
            vad_energy_threshold=_env_float("VAD_ENERGY_THRESHOLD", 0.015),
            vad_silence_ms=_env_int("VAD_SILENCE_MS", 900),
            vad_min_speech_ms=_env_int("VAD_MIN_SPEECH_MS", 350),
            stt_backend=os.getenv("STT_BACKEND", "auto").strip().lower(),
            whisper_model=os.getenv("WHISPER_MODEL", "small").strip(),
            whisper_language=os.getenv("WHISPER_LANGUAGE", "en").strip(),
            llm_backend=os.getenv("LLM_BACKEND", "auto").strip().lower(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b").strip(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip(),
            rag_backend=os.getenv("RAG_BACKEND", "auto").strip().lower(),
            rag_top_k=_env_int("RAG_TOP_K", 4),
            tts_backend=os.getenv("TTS_BACKEND", "auto").strip().lower(),
            piper_bin=os.getenv("PIPER_BIN", "piper").strip(),
            piper_model_path=_resolve_path(
                os.getenv("PIPER_MODEL_PATH", "assets/voice/en_US-lessac-medium.onnx")
            ),
            macos_voice=os.getenv("MACOS_VOICE", "Samantha").strip(),
            macos_speech_rate=_env_int("MACOS_SPEECH_RATE", 185),
            elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY", "").strip(),
            elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID", "").strip(),
            avatar_backend=os.getenv("AVATAR_BACKEND", "preview").strip().lower(),
            avatar_portrait_path=_resolve_path(
                os.getenv("AVATAR_PORTRAIT_PATH", "assets/avatar/portrait.png")
            ),
            liveportrait_dir=os.getenv("LIVEPORTRAIT_DIR", "").strip(),
            liveportrait_python=os.getenv("LIVEPORTRAIT_PYTHON", "").strip(),
            wav2lip_dir=os.getenv("WAV2LIP_DIR", "").strip(),
            wav2lip_python=os.getenv("WAV2LIP_PYTHON", "").strip(),
            db_path=_resolve_path(os.getenv("DB_PATH", "data/avatar_copilot.db")),
            knowledge_dir=_resolve_path(os.getenv("KNOWLEDGE_DIR", "app/knowledge")),
            assets_dir=_resolve_path("assets"),
        )

    def ensure_directories(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        (self.knowledge_dir / "resume").mkdir(parents=True, exist_ok=True)
        (self.knowledge_dir / "projects").mkdir(parents=True, exist_ok=True)
        (self.assets_dir / "avatar").mkdir(parents=True, exist_ok=True)
        (self.assets_dir / "voice").mkdir(parents=True, exist_ok=True)
