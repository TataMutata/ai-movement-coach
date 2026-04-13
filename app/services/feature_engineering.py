"""Compute explainable biomechanical proxies from stored pose sequences."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from app.models.schemas import MetricValue, MovementType

logger = logging.getLogger(__name__)


def _lm_by_name(frame: dict[str, Any], name: str) -> dict[str, Any] | None:
    landmarks = frame.get("landmarks") or []
    for lm in landmarks:
        if lm.get("name") == name:
            return lm
    return None


def _angle_2d_deg(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    """Angle at b formed by segments ba and bc (degrees)."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1 = math.hypot(v1[0], v1[1]) or 1e-6
    n2 = math.hypot(v2[0], v2[1]) or 1e-6
    dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(dot))


def _midpoint(
    p: tuple[float, float], q: tuple[float, float]
) -> tuple[float, float]:
    return ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)


def load_frames(landmarks_json: Path) -> list[dict[str, Any]]:
    data = json.loads(landmarks_json.read_text(encoding="utf-8"))
    return list(data.get("frames") or [])


def compute_general_metrics(frames: list[dict[str, Any]]) -> dict[str, MetricValue]:
    n = len(frames) or 1
    with_pose = sum(1 for f in frames if f.get("landmarks"))
    vis_ratio = with_pose / n
    confs: list[float] = []
    for f in frames:
        lms = f.get("landmarks") or []
        for lm in lms:
            v = lm.get("visibility")
            if v is not None:
                confs.append(float(v))
    avg_conf = float(np.mean(confs)) if confs else 0.0

    # Hip center motion smoothness proxy: variance of second difference
    hip_y: list[float] = []
    for f in frames:
        lh = _lm_by_name(f, "left_hip")
        rh = _lm_by_name(f, "right_hip")
        if lh and rh:
            mid_y = (lh["y_px"] + rh["y_px"]) / 2
            hip_y.append(mid_y)
    smooth = 1.0
    if len(hip_y) > 4:
        arr = np.array(hip_y, dtype=float)
        d2 = np.diff(arr, n=2)
        var = float(np.var(d2))
        # normalize: lower variance = smoother (heuristic scale)
        smooth = float(1.0 / (1.0 + var / 500.0))
        smooth = max(0.0, min(1.0, smooth))

    left_vis = []
    right_vis = []
    for f in frames:
        for side, bucket in (("left_", left_vis), ("right_", right_vis)):
            for joint in ("shoulder", "hip", "knee", "ankle"):
                lm = _lm_by_name(f, f"{side}{joint}")
                if lm:
                    bucket.append(float(lm.get("visibility") or 0))
    lv = float(np.mean(left_vis)) if left_vis else 0.0
    rv = float(np.mean(right_vis)) if right_vis else 0.0

    return {
        "visible_frame_fraction": MetricValue(
            name="visible_frame_fraction",
            value=round(vis_ratio, 4),
            unit="ratio",
            description="Share of frames where pose landmarks were detected.",
            limitations="Does not guarantee full-body visibility or correct pose fit.",
            confidence=min(1.0, vis_ratio + 0.2),
        ),
        "average_landmark_visibility": MetricValue(
            name="average_landmark_visibility",
            value=round(avg_conf, 4),
            unit="score",
            description="Mean MediaPipe visibility score across detected landmarks.",
            limitations="Visibility is a model confidence proxy, not clinical certainty.",
            confidence=avg_conf,
        ),
        "motion_smoothness_proxy": MetricValue(
            name="motion_smoothness_proxy",
            value=round(smooth, 4),
            unit="normalized",
            description="Inverse roughness of hip-center vertical motion (2D).",
            limitations="Sensitive to crop, occlusion, and fast camera motion; not jerk in physics units.",
            confidence=0.5 + 0.5 * vis_ratio,
        ),
        "left_side_visibility_proxy": MetricValue(
            name="left_side_visibility_proxy",
            value=round(lv, 4),
            unit="score",
            description="Mean landmark visibility for left shoulder through ankle.",
            limitations="2D projection; side may be occluded while landmarks exist.",
            confidence=lv,
        ),
        "right_side_visibility_proxy": MetricValue(
            name="right_side_visibility_proxy",
            value=round(rv, 4),
            unit="score",
            description="Mean landmark visibility for right shoulder through ankle.",
            limitations="2D projection; side may be occluded while landmarks exist.",
            confidence=rv,
        ),
    }


def _series_knee_angle(frames: list[dict[str, Any]], side: str) -> list[float]:
    hip_n, knee_n, ank_n = f"{side}_hip", f"{side}_knee", f"{side}_ankle"
    out: list[float] = []
    for f in frames:
        h = _lm_by_name(f, hip_n)
        k = _lm_by_name(f, knee_n)
        a = _lm_by_name(f, ank_n)
        if not (h and k and a):
            continue
        ang = _angle_2d_deg(
            (h["x_px"], h["y_px"]),
            (k["x_px"], k["y_px"]),
            (a["x_px"], a["y_px"]),
        )
        out.append(ang)
    return out


def _gait_proxies(frames: list[dict[str, Any]], fps: float) -> dict[str, MetricValue]:
    # Ankle vertical oscillation for cadence / step proxy
    la_y: list[float] = []
    ra_y: list[float] = []
    for f in frames:
        la = _lm_by_name(f, "left_ankle")
        ra = _lm_by_name(f, "right_ankle")
        if la:
            la_y.append(float(la["y_px"]))
        if ra:
            ra_y.append(float(ra["y_px"]))

    def step_proxy(y: list[float]) -> tuple[float, float]:
        if len(y) < 8:
            return 0.0, 0.0
        arr = np.array(y)
        # peaks: local minima in y (image coords: smaller y is higher on screen - actually in OpenCV y increases down)
        # For walking, foot lowest point is max y - use maxima for foot strike proxy
        dy = np.diff(arr)
        # count sign changes for oscillations
        crossings = np.sum(np.diff(np.sign(dy)) != 0)
        est_steps = max(0, crossings / 2)
        duration = len(y) / max(fps, 1e-6)
        cadence = (est_steps / duration) * 60 if duration > 0 else 0.0
        return float(est_steps), float(cadence)

    le, lc = step_proxy(la_y)
    re, rc = step_proxy(ra_y)
    sym = 1.0 - min(1.0, abs(lc - rc) / max(lc + rc + 1e-6, 1e-6))

    # Pelvis drop: mid-hip y difference proxy (need frontal view ideally)
    drops: list[float] = []
    for f in frames:
        lh = _lm_by_name(f, "left_hip")
        rh = _lm_by_name(f, "right_hip")
        if lh and rh:
            drops.append(abs(float(lh["y_px"]) - float(rh["y_px"])))

    pelvis_drop = float(np.mean(drops)) if drops else 0.0

    # Trunk lean: shoulder mid vs hip mid horizontal offset angle
    leans: list[float] = []
    for f in frames:
        ls = _lm_by_name(f, "left_shoulder")
        rs = _lm_by_name(f, "right_shoulder")
        lh = _lm_by_name(f, "left_hip")
        rh = _lm_by_name(f, "right_hip")
        if not (ls and rs and lh and rh):
            continue
        sm = _midpoint((ls["x_px"], ls["y_px"]), (rs["x_px"], rs["y_px"]))
        hm = _midpoint((lh["x_px"], lh["y_px"]), (rh["x_px"], rh["y_px"]))
        dx = sm[0] - hm[0]
        dy = sm[1] - hm[1]
        ang = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
        leans.append(ang)

    trunk_lean = float(np.mean(leans)) if leans else 0.0

    lk = _series_knee_angle(frames, "left")
    rk = _series_knee_angle(frames, "right")
    knee_trend = float(np.mean(lk + rk)) if (lk or rk) else 0.0

    return {
        "gait_step_count_proxy": MetricValue(
            name="gait_step_count_proxy",
            value=round((le + re) / 2, 2),
            unit="count",
            description="Rough oscillation-based count of stance events from ankle motion.",
            limitations="Very approximate; short clips and camera angle distort counts.",
            confidence=0.4,
        ),
        "gait_cadence_proxy_steps_per_min": MetricValue(
            name="gait_cadence_proxy_steps_per_min",
            value=round((lc + rc) / 2, 2),
            unit="steps/min",
            description="Cadence estimate from ankle oscillations and clip duration.",
            limitations="Not laboratory cadence; assumes walking in frame and periodic motion.",
            confidence=0.35,
        ),
        "gait_left_right_cadence_symmetry_proxy": MetricValue(
            name="gait_left_right_cadence_symmetry_proxy",
            value=round(sym, 4),
            unit="normalized",
            description="Similarity of left vs right cadence proxies (1 = more similar).",
            limitations="Does not measure true temporal symmetry of ground reaction.",
            confidence=0.4,
        ),
        "gait_pelvis_vertical_asymmetry_proxy_px": MetricValue(
            name="gait_pelvis_vertical_asymmetry_proxy_px",
            value=round(pelvis_drop, 2),
            unit="px",
            description="Mean absolute left-right hip vertical difference in image pixels.",
            limitations="Pixel units depend on distance/zoom; frontal view preferred.",
            confidence=0.45,
        ),
        "gait_trunk_lean_proxy_deg": MetricValue(
            name="gait_trunk_lean_proxy_deg",
            value=round(trunk_lean, 2),
            unit="deg",
            description="Approximate trunk inclination from shoulder vs hip midline in 2D.",
            limitations="Single-camera foreshortening; not true 3D trunk angle.",
            confidence=0.4,
        ),
        "gait_mean_knee_angle_proxy_deg": MetricValue(
            name="gait_mean_knee_angle_proxy_deg",
            value=round(knee_trend, 2),
            unit="deg",
            description="Mean 2D knee angle (hip-knee-ankle) over frames with data.",
            limitations="2D projection angle; not joint kinematics in anatomical planes.",
            confidence=0.45,
        ),
    }


def _squat_proxies(frames: list[dict[str, Any]]) -> dict[str, MetricValue]:
    # Depth: min hip y vs standing reference (first frames)
    hip_y: list[float] = []
    for f in frames:
        lh = _lm_by_name(f, "left_hip")
        rh = _lm_by_name(f, "right_hip")
        if lh and rh:
            hip_y.append((float(lh["y_px"]) + float(rh["y_px"])) / 2)
    if not hip_y:
        depth = 0.0
    else:
        base = float(np.mean(hip_y[: max(3, len(hip_y) // 10)]))
        deepest = float(np.min(hip_y))
        depth = max(0.0, deepest - base)  # larger = deeper in image

    # Knee valgus proxy: horizontal distance knee vs ankle line (frontal ideal)
    vals: list[float] = []
    for f in frames:
        for side in ("left", "right"):
            k = _lm_by_name(f, f"{side}_knee")
            a = _lm_by_name(f, f"{side}_ankle")
            h = _lm_by_name(f, f"{side}_hip")
            if k and a and h:
                # horizontal offset knee relative to hip-ankle line (simplified)
                vals.append(abs(float(k["x_px"]) - float(a["x_px"])))

    knee_valgus_proxy = float(np.mean(vals)) if vals else 0.0

    leans: list[float] = []
    for f in frames:
        ls = _lm_by_name(f, "left_shoulder")
        rs = _lm_by_name(f, "right_shoulder")
        lh = _lm_by_name(f, "left_hip")
        rh = _lm_by_name(f, "right_hip")
        if not (ls and rs and lh and rh):
            continue
        sm = _midpoint((ls["x_px"], ls["y_px"]), (rs["x_px"], rs["y_px"]))
        hm = _midpoint((lh["x_px"], lh["y_px"]), (rh["x_px"], rh["y_px"]))
        dx = sm[0] - hm[0]
        dy = sm[1] - hm[1]
        leans.append(math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6)))
    trunk_incl = float(np.mean(leans)) if leans else 0.0

    # Heel rise: foot index vs heel vertical gap
    rises: list[float] = []
    for f in frames:
        for side in ("left", "right"):
            heel = _lm_by_name(f, f"{side}_heel")
            toe = _lm_by_name(f, f"{side}_foot_index")
            if heel and toe:
                rises.append(abs(float(heel["y_px"]) - float(toe["y_px"])))
    heel_rise = float(np.mean(rises)) if rises else 0.0

    # Loading asymmetry: difference in knee angle means
    lk = _series_knee_angle(frames, "left")
    rk = _series_knee_angle(frames, "right")
    asym = abs((np.mean(lk) if lk else 0) - (np.mean(rk) if rk else 0))

    return {
        "squat_depth_proxy_px": MetricValue(
            name="squat_depth_proxy_px",
            value=round(depth, 2),
            unit="px",
            description="Hip vertical displacement toward deeper squat vs early frames.",
            limitations="Pixels depend on camera distance; not joint angle depth.",
            confidence=0.45,
        ),
        "squat_knee_valgus_varus_proxy_px": MetricValue(
            name="squat_knee_valgus_varus_proxy_px",
            value=round(knee_valgus_proxy, 2),
            unit="px",
            description="Mean horizontal knee–ankle offset magnitude (frontal view proxy).",
            limitations="Cannot distinguish valgus from camera rotation; indirect proxy only.",
            confidence=0.35,
        ),
        "squat_trunk_inclination_proxy_deg": MetricValue(
            name="squat_trunk_inclination_proxy_deg",
            value=round(trunk_incl, 2),
            unit="deg",
            description="2D trunk inclination relative to vertical in the image plane.",
            limitations="Not true flexion angle; sagittal view preferred.",
            confidence=0.4,
        ),
        "squat_heel_toe_vertical_separation_proxy_px": MetricValue(
            name="squat_heel_toe_vertical_separation_proxy_px",
            value=round(heel_rise, 2),
            unit="px",
            description="Mean vertical separation between heel and toe landmarks.",
            limitations="Proxy for heel lift or ankle dorsiflexion limits; scale varies with zoom.",
            confidence=0.35,
        ),
        "squat_left_right_knee_angle_asymmetry_proxy_deg": MetricValue(
            name="squat_left_right_knee_angle_asymmetry_proxy_deg",
            value=round(float(asym), 2),
            unit="deg",
            description="Absolute difference of mean 2D knee angles left vs right.",
            limitations="Indirect loading proxy; not force plate data.",
            confidence=0.35,
        ),
    }


def _lunge_proxies(frames: list[dict[str, Any]]) -> dict[str, MetricValue]:
    # Front knee over ankle proxy: horizontal distance knee-ankle (min over frames)
    mins: list[float] = []
    trunk: list[float] = []
    rear_ext: list[float] = []
    for f in frames:
        for side in ("left", "right"):
            k = _lm_by_name(f, f"{side}_knee")
            a = _lm_by_name(f, f"{side}_ankle")
            h = _lm_by_name(f, f"{side}_hip")
            if k and a:
                mins.append(abs(float(k["x_px"]) - float(a["x_px"])))
            if h and k and a:
                rear_ext.append(
                    _angle_2d_deg(
                        (h["x_px"], h["y_px"]),
                        (k["x_px"], k["y_px"]),
                        (a["x_px"], a["y_px"]),
                    )
                )
        ls = _lm_by_name(f, "left_shoulder")
        rs = _lm_by_name(f, "right_shoulder")
        lh = _lm_by_name(f, "left_hip")
        rh = _lm_by_name(f, "right_hip")
        if ls and rs and lh and rh:
            sm = _midpoint((ls["x_px"], ls["y_px"]), (rs["x_px"], rs["y_px"]))
            hm = _midpoint((lh["x_px"], lh["y_px"]), (rh["x_px"], rh["y_px"]))
            dx = sm[0] - hm[0]
            dy = sm[1] - hm[1]
            trunk.append(math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6)))

    knee_track = float(np.mean(mins)) if mins else 0.0
    trunk_mean = float(np.mean(trunk)) if trunk else 0.0
    rear_mean = float(np.mean(rear_ext)) if rear_ext else 0.0
    lk = _series_knee_angle(frames, "left")
    rk = _series_knee_angle(frames, "right")
    asym = abs((np.mean(lk) if lk else 0) - (np.mean(rk) if rk else 0))

    return {
        "lunge_knee_over_ankle_offset_proxy_px": MetricValue(
            name="lunge_knee_over_ankle_offset_proxy_px",
            value=round(knee_track, 2),
            unit="px",
            description="Mean horizontal knee–ankle separation magnitude.",
            limitations="Does not identify which leg is front without heuristics.",
            confidence=0.35,
        ),
        "lunge_trunk_angle_proxy_deg": MetricValue(
            name="lunge_trunk_angle_proxy_deg",
            value=round(trunk_mean, 2),
            unit="deg",
            description="Trunk inclination proxy from shoulders vs hips.",
            limitations="2D only; direction of lunge matters.",
            confidence=0.4,
        ),
        "lunge_rear_leg_extension_proxy_deg": MetricValue(
            name="lunge_rear_leg_extension_proxy_deg",
            value=round(rear_mean, 2),
            unit="deg",
            description="Mean hip-knee-ankle angle across sides (coarse).",
            limitations="Does not separate front/rear leg without labeling.",
            confidence=0.3,
        ),
        "lunge_side_to_side_asymmetry_proxy_deg": MetricValue(
            name="lunge_side_to_side_asymmetry_proxy_deg",
            value=round(float(asym), 2),
            unit="deg",
            description="Left vs right knee angle asymmetry.",
            limitations="Indirect; single-plane estimate.",
            confidence=0.35,
        ),
    }


def _balance_proxies(frames: list[dict[str, Any]], duration_sec: float) -> dict[str, Any]:
    com_x: list[float] = []
    com_y: list[float] = []
    tilt: list[float] = []
    for f in frames:
        lh = _lm_by_name(f, "left_hip")
        rh = _lm_by_name(f, "right_hip")
        ls = _lm_by_name(f, "left_shoulder")
        rs = _lm_by_name(f, "right_shoulder")
        if lh and rh:
            hx = (float(lh["x_px"]) + float(rh["x_px"])) / 2
            hy = (float(lh["y_px"]) + float(rh["y_px"])) / 2
            tilt.append(float(lh["y_px"]) - float(rh["y_px"]))
            if ls and rs:
                sm = _midpoint((ls["x_px"], ls["y_px"]), (rs["x_px"], rs["y_px"]))
                hm = _midpoint((lh["x_px"], lh["y_px"]), (rh["x_px"], rh["y_px"]))
                cx = (sm[0] + hm[0] + hx) / 3
                cy = (sm[1] + hm[1] + hy) / 3
            else:
                cx, cy = hx, hy
            com_x.append(cx)
            com_y.append(cy)
    sway = float(np.std(com_x) + np.std(com_y)) if com_x else 0.0
    trunk_comp = float(np.std(tilt)) if tilt else 0.0
    pelvis_tilt = float(np.mean(np.abs(tilt))) if tilt else 0.0

    return {
        "balance_sway_proxy_px": MetricValue(
            name="balance_sway_proxy_px",
            value=round(sway, 2),
            unit="px",
            description="Combined std of approximate CoM horizontal/vertical motion.",
            limitations="2D proxy; small ROI increases apparent sway.",
            confidence=0.4,
        ),
        "balance_trunk_compensation_proxy_px": MetricValue(
            name="balance_trunk_compensation_proxy_px",
            value=round(trunk_comp, 2),
            unit="px",
            description="Variability of left-right hip height difference.",
            limitations="Does not separate hip hike from measurement noise.",
            confidence=0.35,
        ),
        "balance_pelvis_tilt_proxy_px": MetricValue(
            name="balance_pelvis_tilt_proxy_px",
            value=round(pelvis_tilt, 2),
            unit="px",
            description="Mean absolute left-right hip vertical difference.",
            limitations="Pixel units; single-camera error.",
            confidence=0.4,
        ),
        "balance_duration_sec": MetricValue(
            name="balance_duration_sec",
            value=round(duration_sec, 2),
            unit="s",
            description="Clip duration used for analysis.",
            limitations="Does not detect actual single-leg time without event detection.",
            confidence=0.5,
        ),
    }


def _posture_proxies(frames: list[dict[str, Any]]) -> dict[str, MetricValue]:
    sh_diff: list[float] = []
    hip_diff: list[float] = []
    lean: list[float] = []
    head: list[float] = []
    for f in frames:
        ls = _lm_by_name(f, "left_shoulder")
        rs = _lm_by_name(f, "right_shoulder")
        lh = _lm_by_name(f, "left_hip")
        rh = _lm_by_name(f, "right_hip")
        nose = _lm_by_name(f, "nose")
        if ls and rs:
            sh_diff.append(float(ls["y_px"]) - float(rs["y_px"]))
        if lh and rh:
            hip_diff.append(float(lh["y_px"]) - float(rh["y_px"]))
        if ls and rs and lh and rh:
            sm = _midpoint((ls["x_px"], ls["y_px"]), (rs["x_px"], rs["y_px"]))
            hm = _midpoint((lh["x_px"], lh["y_px"]), (rh["x_px"], rh["y_px"]))
            dx = sm[0] - hm[0]
            dy = sm[1] - hm[1]
            lean.append(math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6)))
        if nose and ls and rs:
            sm = _midpoint((ls["x_px"], ls["y_px"]), (rs["x_px"], rs["y_px"]))
            head.append(float(nose["x_px"]) - sm[0])

    return {
        "posture_shoulder_height_asymmetry_proxy_px": MetricValue(
            name="posture_shoulder_height_asymmetry_proxy_px",
            value=round(float(np.mean(np.abs(sh_diff))) if sh_diff else 0.0, 2),
            unit="px",
            description="Mean absolute left-right shoulder vertical difference.",
            limitations="Clothing/hair and camera roll affect appearance.",
            confidence=0.4,
        ),
        "posture_pelvic_tilt_proxy_px": MetricValue(
            name="posture_pelvic_tilt_proxy_px",
            value=round(float(np.mean(np.abs(hip_diff))) if hip_diff else 0.0, 2),
            unit="px",
            description="Mean absolute left-right hip vertical difference (static proxy).",
            limitations="Not radiographic pelvic tilt; 2D projection artifact prone.",
            confidence=0.35,
        ),
        "posture_trunk_lean_proxy_deg": MetricValue(
            name="posture_trunk_lean_proxy_deg",
            value=round(float(np.mean(lean)) if lean else 0.0, 2),
            unit="deg",
            description="Shoulder vs hip midline inclination in image plane.",
            limitations="Single view; not true 3D alignment.",
            confidence=0.4,
        ),
        "posture_head_offset_from_shoulder_mid_px": MetricValue(
            name="posture_head_offset_from_shoulder_mid_px",
            value=round(float(np.mean(np.abs(head))) if head else 0.0, 2),
            unit="px",
            description="Mean horizontal offset of nose from shoulder midline.",
            limitations="Proxy for forward head posture in 2D only.",
            confidence=0.35,
        ),
    }


def compute_metrics_for_movement(
    landmarks_json: Path,
    movement_type: str,
) -> dict[str, Any]:
    frames = load_frames(landmarks_json)
    meta = json.loads(landmarks_json.read_text(encoding="utf-8"))
    fps = float(meta.get("fps") or 30.0)
    duration = len(frames) / fps if fps else 0.0

    general = compute_general_metrics(frames)
    specific: dict[str, MetricValue] = {}

    try:
        mt = MovementType(movement_type)
    except ValueError:
        mt = MovementType.other

    if mt == MovementType.walking_gait:
        specific = _gait_proxies(frames, fps)
    elif mt == MovementType.squat:
        specific = _squat_proxies(frames)
    elif mt == MovementType.lunge:
        specific = _lunge_proxies(frames)
    elif mt == MovementType.single_leg_balance:
        specific = _balance_proxies(frames, duration)
    elif mt == MovementType.standing_posture:
        specific = _posture_proxies(frames)
    else:
        specific = {
            "generic_range_of_motion_proxy": MetricValue(
                name="generic_range_of_motion_proxy",
                value=round(
                    float(
                        np.mean(
                            [
                                abs(float(_lm_by_name(f, "left_knee")["y_px"]) - float(_lm_by_name(f, "left_hip")["y_px"]))  # type: ignore
                                for f in frames
                                if _lm_by_name(f, "left_knee") and _lm_by_name(f, "left_hip")
                            ]
                        )
                    )
                    if frames
                    else 0.0,
                    2,
                ),
                unit="px",
                description="Crude hip–knee vertical separation proxy.",
                limitations="Generic placeholder for unlisted movement types.",
                confidence=0.25,
            )
        }

    def _dump(m: dict[str, MetricValue]) -> dict[str, Any]:
        return {k: v.model_dump() for k, v in m.items()}

    return {
        "movement_type": movement_type,
        "frame_count": len(frames),
        "duration_sec_est": duration,
        "fps": fps,
        "general": _dump(general),
        "specific": _dump(specific),
    }

