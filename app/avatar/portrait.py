"""Portrait validation, preparation, and LivePortrait subprocess adapter."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

logger = logging.getLogger(__name__)


@dataclass
class PortraitAsset:
    path: Path
    width: int
    height: int
    is_placeholder: bool = False


def generate_placeholder_portrait(target_path: Path, size: tuple[int, int] = (512, 512)) -> Path:
    """Create a clean dark-studio placeholder portrait when no user photo is loaded yet."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    img = Image.new("RGB", (w, h), (18, 24, 38))
    draw = ImageDraw.Draw(img)

    # Subtle radial studio glow
    cx, cy = w // 2, int(h * 0.42)
    for r in range(min(w, h) // 2, 10, -8):
        ratio = 1.0 - (r / (min(w, h) / 2))
        color = (
            int(18 + 26 * ratio),
            int(24 + 42 * ratio),
            int(38 + 68 * ratio),
        )
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)

    # Shoulders
    draw.ellipse((int(w * 0.16), int(h * 0.64), int(w * 0.84), int(h * 1.18)), fill=(38, 52, 78))
    # Neck
    draw.rectangle((int(w * 0.44), int(h * 0.56), int(w * 0.56), int(h * 0.70)), fill=(214, 174, 148))
    # Head
    draw.ellipse((int(w * 0.31), int(h * 0.22), int(w * 0.69), int(h * 0.61)), fill=(224, 184, 158))
    # Hair cap
    draw.pieslice((int(w * 0.30), int(h * 0.18), int(w * 0.70), int(h * 0.48)), start=180, end=360, fill=(32, 38, 52))
    # Eyes (closed-ready base)
    draw.ellipse((int(w * 0.40), int(h * 0.38), int(w * 0.44), int(h * 0.415)), fill=(28, 34, 46))
    draw.ellipse((int(w * 0.56), int(h * 0.38), int(w * 0.60), int(h * 0.415)), fill=(28, 34, 46))
    # Subtle eyebrows
    draw.line((int(w * 0.385), int(h * 0.355), int(w * 0.45), int(h * 0.35)), fill=(36, 42, 56), width=4)
    draw.line((int(w * 0.55), int(h * 0.35), int(w * 0.615), int(h * 0.355)), fill=(36, 42, 56), width=4)
    # Soft nose shadow
    draw.line((int(w * 0.50), int(h * 0.40), int(w * 0.50), int(h * 0.47)), fill=(192, 152, 128), width=3)
    # Neutral mouth line
    draw.arc((int(w * 0.43), int(h * 0.49), int(w * 0.57), int(h * 0.54)), start=10, end=170, fill=(140, 82, 78), width=4)

    img.save(target_path, format="PNG")
    return target_path


def load_portrait(path: Path, size: tuple[int, int] = (512, 512)) -> tuple[Image.Image, PortraitAsset]:
    """Load and center-crop a portrait photo, generating a placeholder if missing."""
    is_placeholder = False
    target = path
    if not target.exists():
        placeholder = target.parent / "default_portrait.png"
        if not placeholder.exists():
            generate_placeholder_portrait(placeholder, size=size)
        target = placeholder
        is_placeholder = True

    with Image.open(target) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        img = ImageOps.fit(img, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.35))

    return img, PortraitAsset(path=target, width=size[0], height=size[1], is_placeholder=is_placeholder)


class LivePortraitBridge:
    """Adapter that invokes an isolated LivePortrait environment when configured."""

    def __init__(self, repo_dir: str = "", python_bin: str = "") -> None:
        self.repo_dir = Path(repo_dir).expanduser() if repo_dir else None
        self.python_bin = python_bin or "python"

    def is_available(self) -> bool:
        if self.repo_dir is None:
            return False
        script = self.repo_dir / "inference.py"
        return script.exists() and (Path(self.python_bin).exists() or self.python_bin == "python")

    def render(self, source_image: Path, driving_video: Path, output_dir: Path) -> Path:
        """Run LivePortrait inference via subprocess in its isolated Conda/venv."""
        if not self.is_available() or self.repo_dir is None:
            raise RuntimeError(
                "LivePortrait is not configured. Set LIVEPORTRAIT_DIR and LIVEPORTRAIT_PYTHON "
                "in .env after running scripts/setup_liveportrait.sh."
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.python_bin,
            str(self.repo_dir / "inference.py"),
            "-s",
            str(source_image),
            "-d",
            str(driving_video),
            "-o",
            str(output_dir),
        ]
        logger.info("Invoking LivePortrait: %s", " ".join(cmd))
        subprocess.run(cmd, cwd=str(self.repo_dir), check=True)
        candidates = sorted(output_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise RuntimeError("LivePortrait finished without producing an output video.")
        return candidates[0]
