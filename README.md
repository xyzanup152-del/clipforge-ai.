# CLIPFORGE AI

A mobile-first YouTube moment finder and short-form clip renderer.

## Features
- YouTube URL validation and source metadata
- Audio extraction and timestamped transcription using Groq Whisper
- AI moment selection using Groq Llama
- FFmpeg MP4 rendering in 9:16, 16:9 or 1:1
- 360p through 2160p output presets
- Optional burned-in subtitles
- AI hook, caption, title, description and hashtag package

## Run locally
1. Install Python 3.11+ and FFmpeg.
2. `pip install -r requirements.txt`
3. Set `GROQ_API_KEY` in your environment.
4. Run `uvicorn main:app --reload --port 8000`
5. Open `http://localhost:8000`.

Use only videos you own or have permission to edit. Respect YouTube's terms and copyright.

## Deployment
Deploy the Dockerfile as a web service on Render. Add `GROQ_API_KEY` as a secret environment variable. The service must have enough disk, memory and CPU for FFmpeg and video processing. The included `render.yaml` uses a paid starter instance because free ephemeral instances can be too constrained for reliable media rendering.

## Important limitations
- AI moment selection is based on spoken audio/transcript. It does not yet detect visual-only events, facial expressions or scene changes.
- Portrait reframing is center-crop, not face tracking.
- This starter stores jobs on local ephemeral disk and in process memory. Jobs may disappear after a restart or redeploy. Production use should add object storage, persistent job state, authentication, queueing, rate limits and cleanup.
- Some videos cannot be processed because of privacy, age, region, DRM, sign-in or platform restrictions.
- Render performance and maximum resolution depend on the hosting instance.
