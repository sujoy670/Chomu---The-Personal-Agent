"""Cross-platform YAML configuration loader with project-root relative paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from chomu.errors import ConfigError

ProfileName = Literal["low", "balanced", "performance"]


class AppSettings(BaseModel):
    name: str = "Chomu"
    wake_aliases: list[str] = Field(default_factory=lambda: ["Chomu", "চমু", "চমূ", "Chomoo"])
    active_profile: ProfileName = "balanced"


class PathSettings(BaseModel):
    data_dir: str = "data"
    logs_dir: str = "logs"
    models_dir: str = "models"
    prompts_dir: str = "config/prompts"


class ProfileSettings(BaseModel):
    max_ram_mb: int = Field(gt=256)
    cpu_threads: int = Field(ge=1)
    stt_model: str
    llm_model: str
    unload_idle_seconds: int = Field(ge=5)


class LLMSettings(BaseModel):
    local_only: bool = True
    provider: str = "ollama"
    ollama_url: str = "http://127.0.0.1:11434"
    request_timeout_seconds: int = Field(default=30, ge=5)
    cloud_fallback_enabled: bool = False
    require_permission_for_cloud: bool = True
    cloud_api_url: str = "https://api.openai.com/v1/chat/completions"
    cloud_model: str = "gpt-4o-mini"
    cloud_api_key_env: str = "CHOMU_CLOUD_API_KEY"


class MemorySettings(BaseModel):
    short_term_max_turns: int = Field(default=8, ge=1, le=50)
    db_filename: str = "memory.sqlite3"
    max_recall_items: int = Field(default=5, ge=1, le=20)


class TTSSettings(BaseModel):
    engine: Literal["piper", "cloud"] = "piper"
    models_subdir: str = "tts"
    auto_download: bool = True
    cloud_enabled: bool = False
    require_permission_for_cloud: bool = True
    default_style: Literal["normal", "soft"] = "normal"
    voices: dict[str, str] = Field(
        default_factory=lambda: {"en": "en_US-amy-medium", "bn": "bn_BD-google-medium"}
    )


class STTSettings(BaseModel):
    engine: Literal["faster_whisper"] = "faster_whisper"
    models_subdir: str = "stt"
    compute_type: Literal["int8", "float32"] = "int8"
    beam_size: int = Field(default=1, ge=1, le=5)
    language: str | None = None
    initial_prompt: str | None = "বাংলা এবং English কথোপকথন।"


class VoiceAuthSettings(BaseModel):
    engine: Literal["sherpa_onnx"] = "sherpa_onnx"
    model_name: str = "wespeaker_en_voxceleb_CAM++.onnx"
    model_url: str = (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-recongition-models/wespeaker_en_voxceleb_CAM++.onnx"
    )
    models_subdir: str = "speaker"
    auto_download: bool = True
    default_threshold: float = Field(default=0.65, ge=0.3, le=0.95)
    uncertain_margin: float = Field(default=0.05, ge=0.0, le=0.25)
    min_enrollment_samples: int = Field(default=3, ge=2, le=10)
    min_audio_seconds: float = Field(default=1.0, ge=0.5, le=5.0)
    spoofing_checks_enabled: bool = True


class PinSettings(BaseModel):
    enabled_for_sensitive: bool = True
    min_length: int = Field(default=4, ge=4, le=32)
    max_attempts: int = Field(default=3, ge=1, le=10)
    lockout_seconds: int = Field(default=300, ge=10)


class SecuritySettings(BaseModel):
    voice_auth_fail_closed: bool = True
    voice_auth: VoiceAuthSettings = Field(default_factory=VoiceAuthSettings)
    pin: PinSettings = Field(default_factory=PinSettings)
    confirmation_timeout_seconds: int = Field(default=20, ge=5)


class PrivacySettings(BaseModel):
    store_raw_audio: bool = False
    default_long_term_memory: bool = False


class AudioSettings(BaseModel):
    sample_rate: int = Field(default=16000, ge=8000)
    frame_samples: int = Field(default=1280, ge=320)
    pre_roll_ms: int = Field(default=480, ge=0)
    silence_timeout_ms: int = Field(default=1200, ge=200)
    max_utterance_seconds: int = Field(default=12, ge=2)
    vad_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    energy_vad_threshold: float = Field(default=450.0, ge=1.0)
    max_retries: int = Field(default=3, ge=0)
    retry_backoff_seconds: float = Field(default=1.0, ge=0.1)


class WakeWordSettings(BaseModel):
    engine: Literal["openwakeword", "energy_stub"] = "openwakeword"
    model_name: str = "hey_jarvis_v0.1"
    custom_model_path: str | None = None
    threshold: float = Field(default=0.5, ge=0.05, le=1.0)
    cooldown_seconds: float = Field(default=2.0, ge=0.1)
    models_subdir: str = "wakeword"
    auto_download: bool = True


class LoggingSettings(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    redact_secrets: bool = True
    max_bytes: int = Field(default=5_242_880, ge=1024)
    backup_count: int = Field(default=3, ge=1, le=20)


class ChomuConfig(BaseModel):
    app: AppSettings
    paths: PathSettings
    profiles: dict[ProfileName, ProfileSettings]
    llm: LLMSettings
    memory: MemorySettings = Field(default_factory=MemorySettings)
    tts: TTSSettings
    stt: STTSettings = Field(default_factory=STTSettings)
    security: SecuritySettings
    privacy: PrivacySettings
    audio: AudioSettings = Field(default_factory=AudioSettings)
    wakeword: WakeWordSettings = Field(default_factory=WakeWordSettings)
    logging: LoggingSettings
    project_root: Path

    @property
    def current_profile(self) -> ProfileSettings:
        return self.profiles[self.app.active_profile]

    def resolve_path(self, relative_or_subpath: str | Path) -> Path:
        """Resolve a path relative to project_root and reject escaping outside it."""
        candidate = Path(relative_or_subpath)
        if candidate.is_absolute():
            raise ConfigError(f"Absolute path not permitted in portable config: {candidate}")
        resolved = (self.project_root / candidate).resolve()
        root_resolved = self.project_root.resolve()
        if resolved != root_resolved and root_resolved not in resolved.parents:
            raise ConfigError(f"Path escapes project root: {relative_or_subpath}")
        return resolved

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.paths.data_dir)

    @property
    def logs_path(self) -> Path:
        return self.resolve_path(self.paths.logs_dir)

    @property
    def models_path(self) -> Path:
        return self.resolve_path(self.paths.models_dir)

    @property
    def prompts_path(self) -> Path:
        return self.resolve_path(self.paths.prompts_dir)

    def get_cloud_api_key(self) -> str | None:
        """Read cloud API key from environment only; never stored in config files."""
        return os.environ.get(self.llm.cloud_api_key_env) or None


def detect_project_root() -> Path:
    """Locate project root via CHOMU_ROOT env var or package parent directory."""
    env_root = os.environ.get("CHOMU_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def load_config(
    config_path: Path | None = None,
    project_root: Path | None = None,
    profile_override: ProfileName | None = None,
) -> ChomuConfig:
    """Load and validate YAML configuration with optional profile override."""
    root = (project_root or detect_project_root()).resolve()
    cfg_file = config_path or (root / "config" / "default.yaml")
    if not cfg_file.exists():
        raise ConfigError(f"Configuration file not found: {cfg_file}")

    try:
        raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {cfg_file}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration root must be a mapping in {cfg_file}")

    raw["project_root"] = root
    try:
        cfg = ChomuConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Configuration validation failed: {exc}") from exc

    if profile_override:
        if profile_override not in cfg.profiles:
            raise ConfigError(f"Unknown performance profile: {profile_override}")
        cfg.app.active_profile = profile_override

    return cfg
