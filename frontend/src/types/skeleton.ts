/**
 * Mirror of backend/app/vision/pose/skeleton.py (canonical "DV21" skeleton).
 * PoseData from the API also carries joint_names/bones; these constants are for typing,
 * labels and colors. Left/right are the DANCER's left/right.
 */
import type { BodyRegion } from "./api";

export const CANONICAL_JOINTS = [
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
] as const;

export type JointName = (typeof CANONICAL_JOINTS)[number];

export const JOINT_INDEX: Record<JointName, number> = Object.fromEntries(
  CANONICAL_JOINTS.map((n, i) => [n, i]),
) as Record<JointName, number>;

export const JOINT_REGION: Record<JointName, BodyRegion> = {
  nose: "head",
  left_eye: "head",
  right_eye: "head",
  left_ear: "head",
  right_ear: "head",
  left_shoulder: "chest",
  right_shoulder: "chest",
  left_elbow: "left_arm",
  right_elbow: "right_arm",
  left_wrist: "left_arm",
  right_wrist: "right_arm",
  left_hip: "pelvis",
  right_hip: "pelvis",
  left_knee: "left_leg",
  right_knee: "right_leg",
  left_ankle: "left_leg",
  right_ankle: "right_leg",
  left_heel: "left_foot",
  right_heel: "right_foot",
  left_toe: "left_foot",
  right_toe: "right_foot",
};

export const REGION_LABEL: Record<BodyRegion, string> = {
  head: "Head",
  chest: "Chest",
  torso: "Torso",
  pelvis: "Hips / pelvis",
  left_arm: "Left arm",
  right_arm: "Right arm",
  left_leg: "Left leg",
  right_leg: "Right leg",
  left_foot: "Left foot",
  right_foot: "Right foot",
  whole_body: "Whole body",
};

/** Joints that belong to (or best represent) each region — used for highlighting. */
export const REGION_JOINTS: Record<BodyRegion, JointName[]> = {
  head: ["nose", "left_eye", "right_eye", "left_ear", "right_ear"],
  chest: ["left_shoulder", "right_shoulder"],
  torso: ["left_shoulder", "right_shoulder", "left_hip", "right_hip"],
  pelvis: ["left_hip", "right_hip"],
  left_arm: ["left_shoulder", "left_elbow", "left_wrist"],
  right_arm: ["right_shoulder", "right_elbow", "right_wrist"],
  left_leg: ["left_hip", "left_knee", "left_ankle"],
  right_leg: ["right_hip", "right_knee", "right_ankle"],
  left_foot: ["left_ankle", "left_heel", "left_toe"],
  right_foot: ["right_ankle", "right_heel", "right_toe"],
  whole_body: [...CANONICAL_JOINTS],
};

/** Region order for filters/legends. */
export const REGIONS: BodyRegion[] = [
  "head",
  "chest",
  "torso",
  "pelvis",
  "left_arm",
  "right_arm",
  "left_leg",
  "right_leg",
  "left_foot",
  "right_foot",
  "whole_body",
];

export const JOINT_LABEL = (name: string): string =>
  name.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
