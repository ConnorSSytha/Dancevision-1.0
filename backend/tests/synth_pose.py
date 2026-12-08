"""Synthetic 2D dancer for analysis tests: a stick figure facing the camera with parametric
arm/leg angles, rendered in image coordinates (y down) as a PoseSequence."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from app.vision.pose.sequence import FRAME_TRACKED, PoseSequence
from app.vision.pose.skeleton import NUM_JOINTS, J

Param = Callable[[np.ndarray], np.ndarray]


def _const(v: float) -> Param:
    return lambda t: np.full_like(t, v, dtype=float)


def make_dancer(
    t: np.ndarray,
    *,
    arm_l: Param | None = None,  # elevation from torso-down (deg)
    arm_r: Param | None = None,
    elbow_l: Param | None = None,  # elbow flexion (deg)
    elbow_r: Param | None = None,
    leg_l: Param | None = None,
    leg_r: Param | None = None,
    tilt: Param | None = None,  # torso tilt (deg, + = toward image right)
    scale: float = 100.0,  # torso length in px
    origin: tuple[float, float] = (640.0, 500.0),  # hip midpoint px
    conf: float = 0.95,
    image_size: tuple[int, int] = (1280, 720),
) -> PoseSequence:
    arm_l, arm_r = arm_l or _const(30), arm_r or _const(30)
    elbow_l, elbow_r = elbow_l or _const(10), elbow_r or _const(10)
    leg_l, leg_r = leg_l or _const(5), leg_r or _const(5)
    tilt = tilt or _const(0)
    T = len(t)
    kp = np.full((T, NUM_JOINTS, 2), np.nan, np.float32)
    s = scale
    for k in range(T):
        tl = np.radians(tilt(t[k : k + 1])[0])
        up = np.array([np.sin(tl), np.cos(tl)])  # y-up coordinates
        right = np.array([up[1], -up[0]])
        hip = np.zeros(2)
        sh = hip + up * s

        def rot(v_body: np.ndarray, right: np.ndarray = right, up: np.ndarray = up) -> np.ndarray:
            """Body frame (x = image right when upright, y = up) -> y-up world."""
            return v_body[0] * right + v_body[1] * up

        pts = {
            "left_hip": hip + right * 0.2 * s,
            "right_hip": hip - right * 0.2 * s,
            "left_shoulder": sh + right * 0.25 * s,
            "right_shoulder": sh - right * 0.25 * s,
            "nose": sh + up * 0.35 * s,
        }
        pts["left_eye"] = pts["nose"] + up * 0.05 * s + right * 0.04 * s
        pts["right_eye"] = pts["nose"] + up * 0.05 * s - right * 0.04 * s
        pts["left_ear"] = pts["nose"] + right * 0.1 * s
        pts["right_ear"] = pts["nose"] - right * 0.1 * s
        for side, sign, arm, elbow in (("left", 1, arm_l, elbow_l), ("right", -1, arm_r, elbow_r)):
            a = np.radians(arm(t[k : k + 1])[0])
            e = np.radians(elbow(t[k : k + 1])[0])
            upper = np.array([sign * np.sin(a), -np.cos(a)])  # angle a from torso-down, outward
            fore_ang = a + e  # bend the forearm further up/outward
            fore = np.array([sign * np.sin(fore_ang), -np.cos(fore_ang)])
            el = pts[f"{side}_shoulder"] + rot(upper) * 0.55 * s
            pts[f"{side}_elbow"] = el
            pts[f"{side}_wrist"] = el + rot(fore) * 0.5 * s
        for side, sign, leg in (("left", 1, leg_l), ("right", -1, leg_r)):
            g = np.radians(leg(t[k : k + 1])[0])
            thigh = np.array([sign * np.sin(g), -np.cos(g)])
            knee = pts[f"{side}_hip"] + rot(thigh) * 0.9 * s
            pts[f"{side}_knee"] = knee
            ankle = knee + rot(np.array([0.0, -1.0])) * 0.85 * s
            pts[f"{side}_ankle"] = ankle
            pts[f"{side}_heel"] = ankle + rot(np.array([-sign * 0.05, -0.08])) * s
            pts[f"{side}_toe"] = ankle + rot(np.array([sign * 0.15, -0.1])) * s
        for name, p in pts.items():
            kp[k, J(name)] = (origin[0] + p[0], origin[1] - p[1])  # to image coords (y down)
    return PoseSequence(
        timestamps=t,
        frame_indices=np.round(t * 30).astype(int),
        image_size=image_size,
        kp2d=kp,
        conf2d=np.full((T, NUM_JOINTS), conf, np.float32),
        detected=np.ones(T, bool),
        bbox=np.tile(np.array([500, 200, 780, 700], np.float32), (T, 1)),
        provided=np.ones(NUM_JOINTS, bool),
        source_2d="synthetic",
        frame_status=np.full(T, FRAME_TRACKED, np.uint8),
    )


def wave(base: float, amp: float, period: float, phase: float = 0.0) -> Param:
    return lambda t: base + amp * np.sin(2 * np.pi * (t / period) + phase)
