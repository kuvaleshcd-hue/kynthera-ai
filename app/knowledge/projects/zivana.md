# ZIVANA — AI Video Dubbing & Real-Time Speech Translation

## Overview
ZIVANA is an AI-powered multilingual video dubbing and real-time speech translation platform designed as a final-year engineering project. It helps users translate spoken content into different languages while keeping the speech natural and easy to follow.

## Problem It Solves
Manually translating and re-recording videos across multiple languages takes significant time and effort. ZIVANA streamlines this workflow by automating transcription, translation, and synthesized speech generation in a modular pipeline.

## Architecture & Workflow
1. Extract and segment spoken audio from the source video.
2. Convert speech into timestamped text using a Whisper-based speech recognition engine.
3. Translate the transcript into the target language while preserving conversational meaning.
4. Generate spoken output in the target language using text-to-speech.
5. Synchronize the dubbed audio track back with the video using FFmpeg.

## Key Engineering Highlights
- Modular architecture so transcription, translation, and TTS engines can be swapped independently.
- Designed with source-preserving timestamps to keep translated audio aligned with video scenes.
- Built to run cleanly for demonstration and interview walkthroughs.

> Note: Replace or expand this file with your exact ZIVANA repo details, metrics, tech stack, and personal contributions so the AI never invents missing specifics.
