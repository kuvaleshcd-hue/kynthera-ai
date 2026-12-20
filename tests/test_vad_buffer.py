"""Tests for audio buffering, WAV helpers, and voice activity detection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.audio.audio_buffer import (
    AudioBuffer,
    compute_rms,
    pcm_to_wav_bytes,
    read_wav_mono_float32,
)
from app.audio.vad import VoiceActivityDetector


class AudioBufferAndVADTests(unittest.TestCase):
    def test_audio_buffer_overflow_keeps_latest(self) -> None:
        buf = AudioBuffer(sample_rate=100, max_seconds=1.0)
        buf.push(np.ones(60, dtype=np.float32) * 0.2)
        buf.push(np.ones(70, dtype=np.float32) * 0.5)
        self.assertEqual(buf.size, 100)
        data = buf.pop_all()
        self.assertEqual(data.size, 100)
        self.assertAlmostEqual(float(data[0]), 0.2, places=5)
        self.assertAlmostEqual(float(data[-1]), 0.5, places=5)
        self.assertEqual(buf.size, 0)

    def test_wav_roundtrip(self) -> None:
        sr = 16000
        t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
        tone = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        wav_bytes = pcm_to_wav_bytes(tone, sample_rate=sr)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            Path(tmp.name).write_bytes(wav_bytes)
            loaded, loaded_sr = read_wav_mono_float32(Path(tmp.name), target_rate=sr)

        self.assertEqual(loaded_sr, sr)
        self.assertEqual(loaded.size, tone.size)
        self.assertGreater(compute_rms(loaded), 0.1)

    def test_vad_segments_speech_then_silence(self) -> None:
        sr = 16000
        chunk_len = 480  # 30 ms
        vad = VoiceActivityDetector(
            sample_rate=sr,
            backend="energy",
            energy_threshold=0.02,
            silence_ms=150,
            min_speech_ms=120,
            pre_roll_ms=60,
        )

        silence = np.zeros(chunk_len, dtype=np.float32)
        speech = (0.15 * np.ones(chunk_len, dtype=np.float32))

        for _ in range(3):
            active, utt = vad.process_chunk(silence)
            self.assertFalse(active)
            self.assertIsNone(utt)

        for _ in range(6):  # 180 ms speech
            active, utt = vad.process_chunk(speech)
            self.assertTrue(active)
            self.assertIsNone(utt)

        final_utt = None
        for _ in range(8):  # 240 ms silence -> triggers endpointing
            _, utt = vad.process_chunk(silence)
            if utt is not None:
                final_utt = utt
                break

        self.assertIsNotNone(final_utt)
        assert final_utt is not None
        self.assertGreater(final_utt.duration_ms, 200.0)
        self.assertGreater(final_utt.peak_rms, 0.1)


if __name__ == "__main__":
    unittest.main()
