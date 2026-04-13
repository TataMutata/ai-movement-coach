#!/usr/bin/env python3
"""Write tests/_smoke_video.mp4 — simple stick figure for local smoke tests."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "tests" / "_smoke_video.mp4"
out.parent.mkdir(parents=True, exist_ok=True)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
w, h = 640, 480
vw = cv2.VideoWriter(str(out), fourcc, 10.0, (w, h))
for i in range(60):
    frame = np.zeros((h, w, 3), dtype=np.uint8) + 50
    cv2.circle(frame, (320, 120), 28, (200, 200, 200), -1)
    cv2.line(frame, (320, 148), (320, 260), (180, 180, 180), 8)
    cv2.line(frame, (320, 200), (270, 320), (180, 180, 180), 8)
    cv2.line(frame, (320, 200), (370, 320), (180, 180, 180), 8)
    vw.write(frame)
vw.release()
print("Wrote", out)
