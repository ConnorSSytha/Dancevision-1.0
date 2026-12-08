"""Canonical DanceVision skeleton and mappings from each backend's native skeleton.

The canonical skeleton ("DV21") is the set of body joints that several backends expose with
(approximately) the same anatomical meaning: COCO-17 plus heel and toe per foot. Joints a
backend does not provide are left as NaN with ``provided=False`` — they are never synthesized.
Raw backend outputs (e.g. all 33 MediaPipe landmarks) are preserved separately in
``PoseSequence.raw`` so nothing is lost by the mapping.

Left/right always mean the *dancer's* left/right (all supported backends use subject-centric
labels). When a dancer faces the camera, their left side appears on the image's right.
"""

from __future__ import annotations

import numpy as np

CANONICAL_JOINTS: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_toe",
    "right_toe",
)
NUM_JOINTS = len(CANONICAL_JOINTS)
JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(CANONICAL_JOINTS)}


def J(name: str) -> int:
    """Index of a canonical joint."""
    return JOINT_INDEX[name]


BONES: tuple[tuple[str, str], ...] = (
    # head
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    # torso
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    # arms
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    # legs
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    # feet
    ("left_ankle", "left_heel"),
    ("left_heel", "left_toe"),
    ("left_ankle", "left_toe"),
    ("right_ankle", "right_heel"),
    ("right_heel", "right_toe"),
    ("right_ankle", "right_toe"),
)
BONE_INDEX_PAIRS: tuple[tuple[int, int], ...] = tuple((J(a), J(b)) for a, b in BONES)

# Limb segments used for direction comparison (proximal -> distal).
LIMB_SEGMENTS: dict[str, tuple[str, str]] = {
    "left_upper_arm": ("left_shoulder", "left_elbow"),
    "left_forearm": ("left_elbow", "left_wrist"),
    "right_upper_arm": ("right_shoulder", "right_elbow"),
    "right_forearm": ("right_elbow", "right_wrist"),
    "left_thigh": ("left_hip", "left_knee"),
    "left_shin": ("left_knee", "left_ankle"),
    "right_thigh": ("right_hip", "right_knee"),
    "right_shin": ("right_knee", "right_ankle"),
    "left_foot": ("left_heel", "left_toe"),
    "right_foot": ("right_heel", "right_toe"),
}

MIRROR_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (n, "right_" + n[len("left_") :]) for n in CANONICAL_JOINTS if n.startswith("left_")
)


def _mirror_permutation() -> np.ndarray:
    perm = np.arange(NUM_JOINTS)
    for a, b in MIRROR_PAIRS:
        perm[J(a)], perm[J(b)] = J(b), J(a)
    return perm


#: ``kp[:, MIRROR_PERMUTATION]`` swaps left/right joints.
MIRROR_PERMUTATION: np.ndarray = _mirror_permutation()

JOINT_REGION: dict[str, str] = {
    "nose": "head",
    "left_eye": "head",
    "right_eye": "head",
    "left_ear": "head",
    "right_ear": "head",
    "left_shoulder": "chest",
    "right_shoulder": "chest",
    "left_elbow": "left_arm",
    "right_elbow": "right_arm",
    "left_wrist": "left_arm",
    "right_wrist": "right_arm",
    "left_hip": "pelvis",
    "right_hip": "pelvis",
    "left_knee": "left_leg",
    "right_knee": "right_leg",
    "left_ankle": "left_leg",
    "right_ankle": "right_leg",
    "left_heel": "left_foot",
    "right_heel": "right_foot",
    "left_toe": "left_foot",
    "right_toe": "right_foot",
}

# ---------------------------------------------------------------------------------------------
# Native skeletons
# ---------------------------------------------------------------------------------------------

MEDIAPIPE_33: tuple[str, ...] = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
    "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
)  # fmt: skip

COCO_17: tuple[str, ...] = CANONICAL_JOINTS[:17]

HALPE_26: tuple[str, ...] = COCO_17 + (
    "head", "neck", "hip", "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
    "left_heel", "right_heel",
)  # fmt: skip

# First 70 keypoints of Meta's Momentum Human Rig as output by SAM 3D Body
# (sam_3d_body/metadata/mhr70.py).
MHR_70: tuple[str, ...] = (
    "nose", "left-eye", "right-eye", "left-ear", "right-ear", "left-shoulder", "right-shoulder",
    "left-elbow", "right-elbow", "left-hip", "right-hip", "left-knee", "right-knee",
    "left-ankle", "right-ankle", "left-big-toe-tip", "left-small-toe-tip", "left-heel",
    "right-big-toe-tip", "right-small-toe-tip", "right-heel", "right-thumb-tip",
    "right-thumb-first-joint", "right-thumb-second-joint", "right-thumb-third-joint",
    "right-index-tip", "right-index-first-joint", "right-index-second-joint",
    "right-index-third-joint", "right-middle-tip", "right-middle-first-joint",
    "right-middle-second-joint", "right-middle-third-joint", "right-ring-tip",
    "right-ring-first-joint", "right-ring-second-joint", "right-ring-third-joint",
    "right-pinky-tip", "right-pinky-first-joint", "right-pinky-second-joint",
    "right-pinky-third-joint", "right-wrist", "left-thumb-tip", "left-thumb-first-joint",
    "left-thumb-second-joint", "left-thumb-third-joint", "left-index-tip",
    "left-index-first-joint", "left-index-second-joint", "left-index-third-joint",
    "left-middle-tip", "left-middle-first-joint", "left-middle-second-joint",
    "left-middle-third-joint", "left-ring-tip", "left-ring-first-joint",
    "left-ring-second-joint", "left-ring-third-joint", "left-pinky-tip",
    "left-pinky-first-joint", "left-pinky-second-joint", "left-pinky-third-joint",
    "left-wrist", "left-olecranon", "right-olecranon", "left-cubital-fossa",
    "right-cubital-fossa", "left-acromion", "right-acromion", "neck",
)  # fmt: skip


def _mapping(native: tuple[str, ...], pairs: dict[str, str]) -> dict[str, int]:
    return {canon: native.index(src) for canon, src in pairs.items()}


_IDENTITY_17 = {n: n for n in COCO_17}

#: canonical joint -> native index
MAPPING_MEDIAPIPE_33: dict[str, int] = _mapping(
    MEDIAPIPE_33,
    {
        **_IDENTITY_17,
        "left_heel": "left_heel",
        "right_heel": "right_heel",
        "left_toe": "left_foot_index",
        "right_toe": "right_foot_index",
    },
)
MAPPING_COCO_17: dict[str, int] = _mapping(COCO_17, _IDENTITY_17)
MAPPING_HALPE_26: dict[str, int] = _mapping(
    HALPE_26,
    {
        **_IDENTITY_17,
        "left_heel": "left_heel",
        "right_heel": "right_heel",
        "left_toe": "left_big_toe",
        "right_toe": "right_big_toe",
    },
)
MAPPING_MHR_70: dict[str, int] = _mapping(
    MHR_70,
    {
        **{n: n.replace("_", "-") for n in COCO_17},
        "left_heel": "left-heel",
        "right_heel": "right-heel",
        "left_toe": "left-big-toe-tip",
        "right_toe": "right-big-toe-tip",
    },
)

#: Documented semantic caveats of each mapping (shown in docs and quality reports).
MAPPING_NOTES: dict[str, list[str]] = {
    "mediapipe_33": [
        "'toe' is MediaPipe's foot_index landmark (tip of the foot), approximately the big-toe tip.",
        "MediaPipe hip landmarks are placed differently from COCO-annotated hips; avoid mixing "
        "backends between reference and performance.",
    ],
    "halpe_26": ["'toe' is Halpe's big_toe keypoint."],
    "coco_17": ["COCO-17 has no heel/toe keypoints; those joints are reported as not provided."],
    "mhr_70": [
        "SAM 3D Body keypoints are regressed from a parametric body mesh (Momentum Human Rig); "
        "'toe' is the big-toe tip."
    ],
}

SKELETON_MAPPINGS: dict[str, tuple[tuple[str, ...], dict[str, int]]] = {
    "mediapipe_33": (MEDIAPIPE_33, MAPPING_MEDIAPIPE_33),
    "coco_17": (COCO_17, MAPPING_COCO_17),
    "halpe_26": (HALPE_26, MAPPING_HALPE_26),
    "mhr_70": (MHR_70, MAPPING_MHR_70),
}


def map_to_canonical(
    native_xy: np.ndarray, native_conf: np.ndarray | None, skeleton: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map native keypoints to the canonical skeleton.

    Args:
        native_xy: (..., K, D) native keypoint coordinates (D = 2 or 3).
        native_conf: (..., K) per-keypoint confidence, or None (treated as 1 where finite).
        skeleton: key of SKELETON_MAPPINGS.

    Returns:
        (kp, conf, provided): kp (..., NUM_JOINTS, D) with NaN where not provided,
        conf (..., NUM_JOINTS) with 0 where not provided, provided (NUM_JOINTS,) bool.
    """
    native, mapping = SKELETON_MAPPINGS[skeleton]
    native_xy = np.asarray(native_xy, dtype=np.float32)
    if native_xy.shape[-2] != len(native):
        raise ValueError(
            f"{skeleton} expects {len(native)} keypoints, got shape {native_xy.shape}"
        )
    lead = native_xy.shape[:-2]
    dim = native_xy.shape[-1]
    kp = np.full(lead + (NUM_JOINTS, dim), np.nan, dtype=np.float32)
    conf = np.zeros(lead + (NUM_JOINTS,), dtype=np.float32)
    provided = np.zeros(NUM_JOINTS, dtype=bool)
    if native_conf is None:
        native_conf = np.isfinite(native_xy).all(axis=-1).astype(np.float32)
    native_conf = np.asarray(native_conf, dtype=np.float32)
    for canon, src in mapping.items():
        j = J(canon)
        kp[..., j, :] = native_xy[..., src, :]
        conf[..., j] = native_conf[..., src]
        provided[j] = True
    # Non-finite coordinates have no confidence.
    conf = np.where(np.isfinite(kp).all(axis=-1), conf, 0.0).astype(np.float32)
    return kp, conf, provided


def bones_as_index_lists() -> list[list[int]]:
    return [[a, b] for a, b in BONE_INDEX_PAIRS]
