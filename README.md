# AI Movement Coach

Production-style MVP for **movement analysis and coaching support** (not medical diagnosis). Users upload short exercise, posture, or gait videos; the backend extracts MediaPipe Pose landmarks, computes conservative biomechanical **proxies**, assesses capture quality, optionally asks follow-up questions, and uses the **OpenAI Responses API** (with **chat completions fallback**) to produce **structured JSON** feedback. Results and metrics are stored in **SQLite** with a schema that can migrate to Postgres.

**Disclaimer (also shown in the UI):**  
*This tool is for movement analysis and coaching support only. It is not medical advice, diagnosis, or treatment.*

## Run locally (exact steps)

Do these **in order** from your machine (paths assume the repo folder is `ai-movement-coach`).

1. **Enter the project and use a virtualenv**
   ```bash
   cd ai-movement-coach
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. **Install dependencies** (MediaPipe is pinned to **0.10.13** so the classic `solutions` Pose API is available and macOS avoids Tasks GPU/OpenGL issues):
   ```bash
   pip install -r requirements.txt
   ```
3. **Optional:** copy env file and set `OPENAI_API_KEY` for real LLM text (otherwise the app still runs and returns a safe placeholder report):
   ```bash
   cp .env.example .env
   ```
4. **First-time MediaPipe models:** on first pose run, MediaPipe may download TFLite weights. If HTTPS fails with `SSL: CERTIFICATE_VERIFY_FAILED` on macOS, install certificates for your Python (e.g. run “Install Certificates.command” from the Python folder in Applications), or use a venv created after fixing SSL.
5. **Start the server** (must run from `ai-movement-coach` so `sqlite:///./movement_coach.db` and `media/` paths resolve):
   ```bash
   python3 -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
6. **Smoke-test in the browser:** open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) (Jinja UI) → **Upload session** → upload a short `.mp4` → you are redirected to **/results/{id}** after processing. You should see **metrics** and **quality**; if pose fails to start on your machine, you will still see metrics (mostly zeros) and a **pose extraction degraded** warning—see Limitations below.
7. **Automated end-to-end check** (optional): generate a tiny test clip, then verify upload → pose → metrics → quality → LLM placeholder → compare:
   ```bash
   python3 scripts/create_smoke_video.py
   python3 scripts/e2e_verify.py
   ```

**URLs:** App UI [http://127.0.0.1:8000/](http://127.0.0.1:8000/) · API docs [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Features

- **Coach mode** and **research mode** LLM outputs with strict JSON schemas, post-processed through a **guardrail** layer.
- **Per-frame pose extraction** (OpenCV + MediaPipe), with optional **annotated preview clip** and **preview image**.
- **Explainable metrics** (ratios, pixel proxies, 2D angles) each with description, limitations, and optional confidence.
- **Quality assessment**: framing, visibility, landmark confidence, camera stability, view suitability; warnings for poor lighting, body out of frame, shaky video, occlusion, too few frames, possible view mismatch.
- **Follow-up questions** when quality is weak or context is ambiguous (movement-specific).
- **Session comparison** and **progress reporting** with Chart.js visualizations in the UI.
- REST API plus a **lightweight static frontend** (HTML/CSS/JS).

## Architecture

```
ai-movement-coach/
├── app/
│   ├── main.py                 # FastAPI app, static mounts, CORS
│   ├── core/config.py          # Settings (.env)
│   ├── api/routes/             # users, sessions, compare/report
│   ├── db/                     # SQLAlchemy models + engine
│   ├── models/schemas.py       # Pydantic API + LLM schemas
│   ├── services/
│   │   ├── video_processing.py
│   │   ├── pose_extraction.py
│   │   ├── feature_engineering.py
│   │   ├── quality_assessment.py
│   │   ├── followup_questions.py
│   │   ├── llm_feedback.py
│   │   ├── session_compare.py
│   │   ├── reporting.py
│   │   └── pipeline.py
│   ├── templates/              # Jinja2 pages (home, upload, session, progress)
│   └── static/styles.css       # App stylesheet
├── media/                      # uploaded videos (created at runtime)
├── outputs/                    # landmarks JSON, previews, annotated clips
├── tests/                      # pytest + evaluation fixtures
├── scripts/                    # create_smoke_video.py, e2e_verify.py
├── requirements.txt
└── .env.example
```

## Setup

**Requirements:** Python 3.11+ recommended (3.12 tested), system libraries for OpenCV headless (usually fine via pip on macOS/Linux). **ffmpeg** must be on `PATH` so annotated preview MP4s are re-encoded to H.264 for in-browser playback (OpenCV’s default codec is often not decodable in Chrome). macOS: `brew install ffmpeg`. Verify with `ffmpeg -version`.

```bash
cd ai-movement-coach
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY for full LLM output
```

### Environment variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Required for live LLM reports (otherwise placeholders are returned). |
| `OPENAI_MODEL` | Default `gpt-4o-mini`. |
| `DATABASE_URL` | Default `sqlite:///./movement_coach.db`. |
| `APP_ENV` | e.g. `development` or `production`. |

## Sample workflow

1. Open **Upload** in the UI, create a user, upload a short video, choose movement type.
2. Processing runs **synchronously** by default (`POST /process/{id}?sync=true` from the upload page) for simpler local debugging.
3. Review **quality warnings** and **metrics** on the session page.
4. If status is `needs_followup`, answer questions (`POST /session/{id}/followup`).
5. **Generate report** (`POST /session/{id}/generate`) with `coach` or `research` mode.
6. Use **Compare** and **Progress** pages to view longitudinal trends (`GET /compare/{user_id}/{movement_type}`, `GET /report/{user_id}`).

### API summary

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/users` | Create user |
| GET | `/users/{user_id}` | Get user |
| GET | `/users/{user_id}/sessions` | List sessions |
| POST | `/upload` | Multipart upload + create session |
| POST | `/process/{session_id}` | Run pose + metrics (`sync` query, default true) |
| GET | `/session/{session_id}` | Session detail |
| POST | `/session/{session_id}/followup` | Submit follow-up answers |
| POST | `/session/{session_id}/generate` | Run LLM report |
| GET | `/compare/{user_id}/{movement_type}` | Compare sessions |
| GET | `/report/{user_id}` | Progress report |

## Evaluation

Offline checks for fixture metric payloads and schema smoke tests:

```bash
python3 tests/evaluation/runner.py
pytest tests/
```

Automated tests cover metric math, quality gating (mocked brightness), prompt assembly, JSON validation, guardrails, and comparison helpers. For **real** video cases, record short clips locally and compare exported `computed_metrics` JSON between runs.

## Limitations

- **2D video** only: angles and “depth” are proxies, not lab kinematics.
- **Single camera**: foreshortening and rotation are confounders; longitudinal comparison assumes similar capture setup.
- **MediaPipe is pinned to 0.10.13** (`requirements.txt`) for the classic `solutions` Pose API. On a **normal desktop** session, landmarks should populate. If the MediaPipe graph cannot start (common in **headless** environments or when **OpenGL** context creation fails on macOS), the app **still runs**: it writes per-frame JSON with `landmarks: null`, stores metrics with low visibility, adds a quality warning `pose_extraction_degraded_mediapipe_unavailable`, and the rest of the pipeline (LLM placeholder, compare) works so you can develop and test the product shell.
- **Annotated output video** is **short** (capped frames) for performance; extend `pose_extraction.py` for full-length overlays.

## Safety

- Prompts forbid diagnosis and overclaiming; outputs are **structured JSON** then **guardrail-filtered**.
- UI and API copy emphasize uncertainty and non-diagnostic use.

## Future improvements

- Postgres + Alembic migrations; authenticated users.
- Multi-view or calibrated cameras; explicit sagittal/frontal tagging.
- Celery/RQ for long video processing; S3-compatible storage.
- Richer gait event detection (heel strike) with better peak picking.
