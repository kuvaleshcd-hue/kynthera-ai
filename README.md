# AVATAR COPILOT

Local-first desktop AI digital human designed for **MacBook Air M2 (macOS Apple Silicon)** — listens to permitted meeting/practice audio, retrieves grounded facts from your resume and project docs, generates spoken-style answers, synthesizes voice, and animates your disclosed AI portrait.

> **Disclosure & Consent Boundary:** Avatar Copilot is built for interview practice and clearly disclosed AI representation with participant consent. The avatar viewport keeps a persistent AI-generated disclosure badge and requires consent confirmation before capturing live meeting audio.

---

## Architecture

```
Meeting Audio (Mic / BlackHole 2ch)
        │
        ▼
  AudioBuffer + VAD (Silero or adaptive RMS energy)
        │
        ▼
  WhisperEngine (mlx-whisper / faster-whisper / text fallback)
        │
        ▼
  RAGEngine (ChromaDB or zero-dependency BM25 local index)
        │
        ▼
  LLMEngine (Ollama / optional Gemini API / grounded extractive fallback)
        │
        ▼
  TTSEngine (Piper / macOS `say` / ElevenLabs) + Interruption Control
        │
        ▼
  AvatarAnimator (audio-reactive portrait + LivePortrait/Wav2Lip adapters)
        │
        ▼
  PySide6 Desktop UI  +  FastAPI WebSocket API  +  SQLite History
```

---

## Quick Start (macOS Apple Silicon)

### 1. Create a Python 3.11 virtual environment

```bash
cd /Users/kuvalesh/.gemini/antigravity/scratch/avatar-copilot
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Optional local AI upgrades (install as needed)

```bash
# Recommended fast Apple Silicon STT (Metal accelerated)
pip install mlx-whisper

# Or CPU int8 Faster-Whisper
# pip install faster-whisper

# Optional vector DB & PDF resume parsing
# pip install chromadb pypdf

# Local LLM via Ollama (already installed on this Mac)
ollama pull llama3.2:3b
```

### 3. Run the Desktop App

```bash
source .venv/bin/activate
python -m app.main
```

Other launch modes:
- **FastAPI + WebSocket backend only:** `python -m app.main --mode server`
- **Desktop UI + API server together:** `python -m app.main --mode both`

---

## Meeting Audio Capture on macOS (Google Meet / Zoom)

Python's `sounddevice` captures input devices directly. To listen to a meeting tab with permission:
1. Install **BlackHole 2ch** (`brew install blackhole-2ch`).
2. Open **Audio MIDI Setup** on macOS and create a **Multi-Output Device** combining your headphones/speakers + **BlackHole 2ch**.
3. Route the meeting output to that device and choose **BlackHole 2ch** inside Avatar Copilot's **Meeting Audio Source** dropdown.

*(For immediate testing, leave the default microphone selected or type questions directly into the Live Copilot panel.)*

---

## Personalizing Your Knowledge Base & Portrait

- **Resume & Projects:** Replace `app/knowledge/resume/sample_resume.md` and expand `app/knowledge/projects/zivana.md` — or upload `.md`, `.txt`, or `.pdf` files from the **Knowledge Base** tab inside the app.
- **Your Face:** Click **Load Portrait Photo** in the UI (or place a clear front-facing photo at `assets/avatar/portrait.png`).
- **LivePortrait (Phase 4 isolated env):** Run `bash scripts/setup_liveportrait.sh` to clone and prepare LivePortrait separately without risking dependency conflicts with the main desktop app.

---

## WebSocket Events (`/ws`)

- `transcript.partial` — interim speech recognition text
- `transcript.final` — finalized interviewer question
- `answer.chunk` — streaming LLM answer text
- `answer.generated` — finalized answer with RAG source citations and latency
- `speech.started` — TTS playback started
- `avatar.frame` — live normalized audio level for lip-sync animation
- `speech.finished` — playback completed or interrupted
- `session.status` — listening/backend state updates
- `session.error` — recoverable runtime error notice

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
