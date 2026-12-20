"""Real-time avatar frame generator with audio-reactive animation and disclosure badge."""

from __future__ import annotations

import math
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.avatar.lip_sync import LipSyncEngine
from app.avatar.portrait import PortraitAsset, load_portrait


class AvatarAnimator:
    """Renders an audio-reactive talking portrait frame with AI disclosure overlay."""

    def __init__(
        self,
        portrait_path: Path,
        size: tuple[int, int] = (512, 512),
        lip_sync: LipSyncEngine | None = None,
    ) -> None:
        self.size = size
        self.lip_sync = lip_sync or LipSyncEngine()
        self._start_time = time.monotonic()
        self.base_image: Image.Image
        self.asset: PortraitAsset
        self.base_image, self.asset = load_portrait(portrait_path, size=size)
        self._font = ImageFont.load_default()

    def set_portrait(self, portrait_path: Path) -> PortraitAsset:
        self.base_image, self.asset = load_portrait(portrait_path, size=self.size)
        return self.asset

    def render_frame(
        self,
        audio_level: float = 0.0,
        speaking: bool = False,
        status_text: str = "Ready",
        disclosure_text: str = "AI-generated avatar • Synthetic speech",
    ) -> Image.Image:
        """Render one animated RGBA/RGB frame reacting to current audio amplitude."""
        t = time.monotonic() - self._start_time
        viseme = self.lip_sync.update_from_level(audio_level, speaking=speaking)
        w, h = self.size

        # Subtle idle breathing & head sway
        sway_x = math.sin(t * 0.9) * (2.5 if speaking else 1.2)
        bob_y = math.sin(t * 1.4) * (2.2 if speaking else 1.0) - viseme.mouth_open * 1.5
        canvas = Image.new("RGB", (w, h), (13, 18, 30))
        canvas.paste(self.base_image, (int(round(sway_x)), int(round(bob_y))))

        draw = ImageDraw.Draw(canvas, "RGBA")

        # For the built-in placeholder portrait, animate blinking eyes & lip opening smoothly
        if self.asset.is_placeholder:
            self._draw_placeholder_expression(draw, w, h, t, viseme.mouth_open, sway_x, bob_y)
        else:
            # For user photos, add a clean audio-reactive lower-third voice ring instead of distorting their face
            self._draw_voice_wave_bar(draw, w, h, t, viseme.mouth_open, speaking)

        # Glowing border pulse while speaking
        if speaking and viseme.mouth_open > 0.04:
            alpha = int(110 + 135 * viseme.mouth_open)
            draw.rounded_rectangle((6, 6, w - 6, h - 6), radius=24, outline=(56, 189, 248, alpha), width=5)
        else:
            draw.rounded_rectangle((6, 6, w - 6, h - 6), radius=24, outline=(71, 85, 105, 140), width=2)

        # Top-right status pill
        status_color = (16, 185, 129, 215) if speaking else (30, 41, 59, 210)
        pill_w = max(92, len(status_text) * 7 + 26)
        draw.rounded_rectangle((w - pill_w - 16, 16, w - 16, 44), radius=14, fill=status_color)
        draw.text((w - pill_w - 2, 24), status_text, fill=(248, 250, 252, 255), font=self._font)

        # Always-on bottom disclosure badge
        badge_h = 34
        draw.rounded_rectangle((16, h - badge_h - 14, w - 16, h - 14), radius=12, fill=(15, 23, 42, 220))
        draw.ellipse((28, h - badge_h - 2, 38, h - badge_h + 8), fill=(56, 189, 248, 255))
        draw.text((48, h - badge_h - 4), disclosure_text, fill=(226, 232, 240, 255), font=self._font)

        return canvas

    def _draw_placeholder_expression(
        self,
        draw: ImageDraw.ImageDraw,
        w: int,
        h: int,
        t: float,
        mouth_open: float,
        sway_x: float,
        bob_y: float,
    ) -> None:
        ox, oy = int(round(sway_x)), int(round(bob_y))

        # Periodic natural blink every ~4.2 seconds
        blink_phase = t % 4.2
        if 3.98 < blink_phase < 4.14:
            draw.rectangle((int(w * 0.39) + ox, int(h * 0.375) + oy, int(w * 0.45) + ox, int(h * 0.42) + oy), fill=(224, 184, 158, 255))
            draw.rectangle((int(w * 0.55) + ox, int(h * 0.375) + oy, int(w * 0.61) + ox, int(h * 0.42) + oy), fill=(224, 184, 158, 255))
            draw.line((int(w * 0.395) + ox, int(h * 0.40) + oy, int(w * 0.445) + ox, int(h * 0.40) + oy), fill=(36, 42, 56, 255), width=3)
            draw.line((int(w * 0.555) + ox, int(h * 0.40) + oy, int(w * 0.605) + ox, int(h * 0.40) + oy), fill=(36, 42, 56, 255), width=3)

        # Animated speaking mouth
        if mouth_open > 0.03:
            mx1 = int(w * 0.435) + ox
            mx2 = int(w * 0.565) + ox
            cy = int(h * 0.52) + oy
            half_h = int(4 + mouth_open * 16)
            # Cover neutral mouth gently
            draw.rectangle((mx1 - 8, cy - 18, mx2 + 8, cy + 20), fill=(224, 184, 158, 255))
            draw.ellipse((mx1, cy - half_h, mx2, cy + half_h), fill=(112, 42, 50, 255), outline=(156, 84, 82, 255), width=2)
            # Hint of upper teeth when wide open
            if mouth_open > 0.28:
                draw.rectangle((mx1 + 10, cy - half_h + 3, mx2 - 10, cy - half_h + 8), fill=(241, 245, 249, 235))

    def _draw_voice_wave_bar(
        self,
        draw: ImageDraw.ImageDraw,
        w: int,
        h: int,
        t: float,
        mouth_open: float,
        speaking: bool,
    ) -> None:
        bars = 19
        bar_w = 6
        gap = 5
        total_w = bars * bar_w + (bars - 1) * gap
        start_x = (w - total_w) // 2
        base_y = h - 68
        for i in range(bars):
            center_weight = 1.0 - abs(i - bars // 2) / (bars / 2)
            wave = 0.5 + 0.5 * math.sin(t * 14.0 + i * 0.65)
            amp = (0.08 + mouth_open * (0.45 + 0.55 * wave)) if speaking else 0.06
            bar_h = int(6 + amp * 34 * (0.4 + 0.6 * center_weight))
            x = start_x + i * (bar_w + gap)
            color = (56, 189, 248, 230) if speaking else (100, 116, 139, 150)
            draw.rounded_rectangle((x, base_y - bar_h, x + bar_w, base_y), radius=3, fill=color)
