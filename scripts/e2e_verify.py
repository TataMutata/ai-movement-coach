#!/usr/bin/env python3
"""
End-to-end verification (fresh Python process, isolated SQLite DB).

From the **project root**:
  pip install -r requirements.txt
  python3 scripts/e2e_verify.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_DB = ROOT / "tests" / "_e2e_verify.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_DB}"
if "OPENAI_API_KEY" not in os.environ:
    os.environ["OPENAI_API_KEY"] = ""

if _DB.exists():
    _DB.unlink()

from fastapi.testclient import TestClient  # noqa: E402

from app.db.database import Base, engine, init_db  # noqa: E402
from app.main import app  # noqa: E402

Base.metadata.drop_all(bind=engine)
init_db()

VIDEO = ROOT / "tests" / "_smoke_video.mp4"
if not VIDEO.exists():
    print("ERROR: missing", VIDEO)
    sys.exit(1)


def main() -> int:
    errors: list[str] = []

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        print("1. Local app responds on /health")

        u = client.post("/users", json={"display_name": "E2E User"})
        uid = u.json()["id"]
        print("2. User created id=", uid)

        def upload_and_process(label: str) -> dict:
            with open(VIDEO, "rb") as f:
                r = client.post(
                    "/upload",
                    files={"file": ("smoke.mp4", f, "video/mp4")},
                    data={
                        "user_id": str(uid),
                        "movement_type": "standing_posture",
                        "mode": "coach",
                        "notes": f"e2e {label}",
                    },
                )
            assert r.status_code == 200, r.text
            sid = r.json()["id"]
            print(f"3. Uploaded session {sid} ({label})")
            pr = client.post(f"/process/{sid}?sync=true")
            assert pr.status_code == 200, pr.text
            body = pr.json()
            print(f"4–6. Processed {label}: status={body.get('processing_status')} metrics={bool(body.get('metrics'))}")
            if not body.get("metrics"):
                errors.append(f"{label}: no metrics")
            if not body.get("quality_summary"):
                errors.append(f"{label}: no quality_summary")
            if body.get("processing_status") == "failed":
                errors.append(f"{label}: failed — {body.get('error_message')}")
            return body

        a = upload_and_process("A")
        b = upload_and_process("B")
        if errors:
            print("STOP (processing issues):", errors)
            return 1

        for row, name in [(a, "A"), (b, "B")]:
            sid = row["id"]
            st = client.get(f"/session/{sid}").json().get("processing_status")
            if st == "needs_followup":
                client.post(f"/session/{sid}/followup", json={"answers": {"pain": "no"}})
            gr = client.post(f"/session/{sid}/generate", json={"mode": "coach"})
            if gr.status_code != 200:
                errors.append(f"generate {name}: {gr.status_code} {gr.text}")
            else:
                print(f"7–8. LLM + session page data OK for {name} (summary present:", "summary" in (gr.json().get("llm_report") or {}), ")")

        cmp = client.get(f"/compare/{uid}/standing_posture")
        data = cmp.json()
        series = data.get("series") or []
        print("9. Compare: n_sessions=", len(series), "delta_lines=", len(data.get("delta_summary_lines") or []))
        if len(series) < 2:
            errors.append("compare: expected 2 ready sessions")
        m0 = (series[0].get("metrics") or {}) if series else {}
        if "visible_frame_fraction" not in m0:
            errors.append("compare: series[0] missing visible_frame_fraction")

    if errors:
        print("FAILED:", errors)
        return 1
    print("10. README: see section 'Run locally (exact steps)'.")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
