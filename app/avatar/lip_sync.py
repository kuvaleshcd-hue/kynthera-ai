"""Lip-sync engine interface (Wav2Lip subprocess adapter + real-time viseme helper)."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class VisemeState:
    """Simplified speaking state derived from the TTS audio amplitude envelope."""

    mouth_open: float  # 0.0 (closed) .. 1.0 (wide open)
    energy: float
    speaking: bool


class LipSyncEngine:
    """Maps audio energy to real-time mouth state and wraps optional Wav2Lip rendering."""

    def __init__(self, wav2lip_dir: str = "", python_bin: str = "") -> None:
        self.wav2lip_dir = Path(wav2lip_dir).expanduser() if wav2lip_dir else None
        self.python_bin = python_bin or "python"
        self._smoothed = 0.0

    def is_wav2lip_available(self) -> bool:
        if self.wav2lip_dir is None:
            return False
        return (self.wav2lip_dir / "inference.py").exists() and (
            self.wav2lip_dir / "checkpoints" / "wav2lip_gan.pth"
        ).exists()

    def update_from_level(self, raw_level: float, speaking: bool = True) -> VisemeState:
        """Apply fast-attack / smooth-release filtering to avoid jittery lip motion."""
        target = max(0.0, min(1.0, float(raw_level))) if speaking else 0.0
        alpha = 0.55 if target > self._smoothed else 0.30
        self._smoothed = self._smoothed + alpha * (target - self._smoothed)
        if self._smoothed < 0.02:
            self._smoothed = 0.0
        return VisemeState(
            mouth_open=self._smoothed,
            energy=target,
            speaking=speaking and self._smoothed > 0.02,
        )

    def render_wav2lip(self, face_media: Path, audio_wav: Path, output_mp4: Path) -> Path:
        """Invoke Wav2Lip offline/async when configured."""
        if not self.is_wav2lip_available() or self.wav2lip_dir is None:
            raise RuntimeError(
                "Wav2Lip is not configured. Set WAV2LIP_DIR and WAV2LIP_PYTHON in .env "
                "and place wav2lip_gan.pth in checkpoints/."
            )
        checkpoint = self.wav2lip_dir / "checkpoints" / "wav2lip_gan.pth"
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.python_bin,
            str(self.wav2lip_dir / "inference.py"),
            "--checkpoint_path",
            str(checkpoint),
            "--face",
            str(face_media),
            "--audio",
            str(audio_wav),
            "--outfile",
            str(output_mp4),
        ]
        logger.info("Invoking Wav2Lip: %s", " ".join(cmd))
        subprocess.run(cmd, cwd=str(self.wav2lip_dir), check=True)
        return output_mp4
