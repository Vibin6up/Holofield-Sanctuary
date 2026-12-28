"""Single source of truth for canonical Marmoset (40-bone) & Caregiver (36-bone) rigs.

Coordinates are Blender Z-up meters:
  - +X = character right
  - +Y = character forward (facing direction)
  - +Z = up

Proportions follow PrimatoModelling/marmo3Dpose (Apache-2.0) *Callithrix jacchus*
keypoint geometry (~0.24 m crown-to-rump upright, ~0.34 m banded tail, ~0.58 m total),
with a uniform `scale` parameter so simulation scenes can scale cleanly without re-rigging.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import xml.etree.ElementTree as ET
from xml.dom import minidom


@dataclass(frozen=True)
class BoneSpec:
    name: str
    parent: str | None
    head: tuple[float, float, float]
    tail: tuple[float, float, float]
    radius: float
    mass_kg: float
    joint_type: str = "ball"  # "free" (root), "ball", "hinge"
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    rom_deg: tuple[float, float] = (-35.0, 35.0)
    kp: float = 12.0
    kv: float = 1.2


@dataclass(frozen=True)
class CoatVariant:
    name: str
    display_name: str
    body_rgb: tuple[float, float, float]
    belly_rgb: tuple[float, float, float]
    tuft_rgb: tuple[float, float, float]
    tail_band_dark: tuple[float, float, float]
    tail_band_light: tuple[float, float, float]
    face_rgb: tuple[float, float, float]
    iris_rgb: tuple[float, float, float]
    scale: float


# ── Exact 40-bone Common Marmoset (Callithrix jacchus) Deform Skeleton ────────
# Semi-upright neutral perch/bipedal-ready rest pose facing +Y, Z=0 at foot sole.
MARMOSET_BONES: tuple[BoneSpec, ...] = (
    # Root + Spine + Head (6)
    BoneSpec("pelvis", None, (0.0, 0.0, 0.145), (0.0, 0.0, 0.180), 0.036, 0.085, "free", (0, 0, 1), (-180, 180), 0.0, 0.0),
    BoneSpec("spine_01", "pelvis", (0.0, 0.0, 0.180), (0.0, 0.004, 0.220), 0.033, 0.055, "ball", (1, 0, 0), (-30, 45), 14.0, 1.4),
    BoneSpec("spine_02", "spine_01", (0.0, 0.004, 0.220), (0.0, 0.008, 0.262), 0.031, 0.050, "ball", (1, 0, 0), (-30, 45), 14.0, 1.4),
    BoneSpec("chest", "spine_02", (0.0, 0.008, 0.262), (0.0, 0.012, 0.305), 0.035, 0.065, "ball", (1, 0, 0), (-25, 35), 16.0, 1.5),
    BoneSpec("neck", "chest", (0.0, 0.012, 0.305), (0.0, 0.020, 0.335), 0.020, 0.020, "ball", (1, 0, 0), (-45, 45), 10.0, 1.0),
    BoneSpec("head", "neck", (0.0, 0.020, 0.335), (0.0, 0.032, 0.405), 0.044, 0.065, "ball", (1, 0, 0), (-60, 60), 12.0, 1.2),
    # Facial / Gaze / Iconic Ear Tufts (7)
    BoneSpec("eye_L", "head", (-0.018, 0.068, 0.376), (-0.018, 0.086, 0.376), 0.0095, 0.002, "ball", (0, 0, 1), (-35, 35), 2.0, 0.3),
    BoneSpec("eye_R", "head", (0.018, 0.068, 0.376), (0.018, 0.086, 0.376), 0.0095, 0.002, "ball", (0, 0, 1), (-35, 35), 2.0, 0.3),
    BoneSpec("jaw", "head", (0.0, 0.036, 0.348), (0.0, 0.074, 0.343), 0.014, 0.006, "hinge", (1, 0, 0), (0, 38), 4.0, 0.5),
    BoneSpec("ear_L", "head", (-0.038, 0.022, 0.376), (-0.048, 0.018, 0.382), 0.010, 0.002, "hinge", (0, 0, 1), (-20, 20), 2.0, 0.3),
    BoneSpec("tuft_L", "ear_L", (-0.048, 0.018, 0.382), (-0.066, 0.012, 0.390), 0.016, 0.002, "hinge", (0, 1, 0), (-25, 25), 1.5, 0.2),
    BoneSpec("ear_R", "head", (0.038, 0.022, 0.376), (0.048, 0.018, 0.382), 0.010, 0.002, "hinge", (0, 0, 1), (-20, 20), 2.0, 0.3),
    BoneSpec("tuft_R", "ear_R", (0.048, 0.018, 0.382), (0.066, 0.012, 0.390), 0.016, 0.002, "hinge", (0, 1, 0), (-25, 25), 1.5, 0.2),
    # Left Arm & Grasping Hand (6)
    BoneSpec("clavicle_L", "chest", (-0.010, 0.012, 0.294), (-0.040, 0.012, 0.292), 0.012, 0.008, "hinge", (0, 0, 1), (-20, 20), 8.0, 0.8),
    BoneSpec("upperarm_L", "clavicle_L", (-0.040, 0.012, 0.292), (-0.082, 0.022, 0.242), 0.015, 0.016, "ball", (1, 0, 0), (-85, 95), 9.0, 0.9),
    BoneSpec("forearm_L", "upperarm_L", (-0.082, 0.022, 0.242), (-0.098, 0.056, 0.194), 0.012, 0.012, "hinge", (1, 0, 0), (-135, 10), 7.0, 0.7),
    BoneSpec("hand_L", "forearm_L", (-0.098, 0.056, 0.194), (-0.104, 0.072, 0.174), 0.011, 0.005, "ball", (1, 0, 0), (-50, 50), 4.0, 0.4),
    BoneSpec("thumb_L", "hand_L", (-0.095, 0.068, 0.180), (-0.084, 0.082, 0.172), 0.004, 0.001, "hinge", (0, 1, 0), (-15, 65), 2.0, 0.2),
    BoneSpec("fingers_L", "hand_L", (-0.104, 0.072, 0.174), (-0.110, 0.088, 0.158), 0.007, 0.002, "hinge", (1, 0, 0), (-10, 90), 2.5, 0.25),
    # Right Arm & Grasping Hand (6)
    BoneSpec("clavicle_R", "chest", (0.010, 0.012, 0.294), (0.040, 0.012, 0.292), 0.012, 0.008, "hinge", (0, 0, 1), (-20, 20), 8.0, 0.8),
    BoneSpec("upperarm_R", "clavicle_R", (0.040, 0.012, 0.292), (0.082, 0.022, 0.242), 0.015, 0.016, "ball", (1, 0, 0), (-85, 95), 9.0, 0.9),
    BoneSpec("forearm_R", "upperarm_R", (0.082, 0.022, 0.242), (0.098, 0.056, 0.194), 0.012, 0.012, "hinge", (1, 0, 0), (-135, 10), 7.0, 0.7),
    BoneSpec("hand_R", "forearm_R", (0.098, 0.056, 0.194), (0.104, 0.072, 0.174), 0.011, 0.005, "ball", (1, 0, 0), (-50, 50), 4.0, 0.4),
    BoneSpec("thumb_R", "hand_R", (0.095, 0.068, 0.180), (0.084, 0.082, 0.172), 0.004, 0.001, "hinge", (0, 1, 0), (-65, 15), 2.0, 0.2),
    BoneSpec("fingers_R", "hand_R", (0.104, 0.072, 0.174), (0.110, 0.088, 0.158), 0.007, 0.002, "hinge", (1, 0, 0), (-10, 90), 2.5, 0.25),
    # Left Leg (4)
    BoneSpec("thigh_L", "pelvis", (-0.030, 0.000, 0.145), (-0.044, 0.022, 0.084), 0.020, 0.024, "ball", (1, 0, 0), (-90, 65), 12.0, 1.2),
    BoneSpec("shin_L", "thigh_L", (-0.044, 0.022, 0.084), (-0.040, -0.006, 0.016), 0.014, 0.016, "hinge", (1, 0, 0), (-10, 130), 10.0, 1.0),
    BoneSpec("foot_L", "shin_L", (-0.040, -0.006, 0.016), (-0.042, 0.032, 0.008), 0.011, 0.006, "ball", (1, 0, 0), (-45, 55), 6.0, 0.6),
    BoneSpec("toes_L", "foot_L", (-0.042, 0.032, 0.008), (-0.044, 0.056, 0.005), 0.007, 0.002, "hinge", (1, 0, 0), (-15, 75), 3.0, 0.3),
    # Right Leg (4)
    BoneSpec("thigh_R", "pelvis", (0.030, 0.000, 0.145), (0.044, 0.022, 0.084), 0.020, 0.024, "ball", (1, 0, 0), (-90, 65), 12.0, 1.2),
    BoneSpec("shin_R", "thigh_R", (0.044, 0.022, 0.084), (0.040, -0.006, 0.016), 0.014, 0.016, "hinge", (1, 0, 0), (-10, 130), 10.0, 1.0),
    BoneSpec("foot_R", "shin_R", (0.040, -0.006, 0.016), (0.042, 0.032, 0.008), 0.011, 0.006, "ball", (1, 0, 0), (-45, 55), 6.0, 0.6),
    BoneSpec("toes_R", "foot_R", (0.042, 0.032, 0.008), (0.044, 0.056, 0.005), 0.007, 0.002, "hinge", (1, 0, 0), (-15, 75), 3.0, 0.3),
    # 7-Segment Iconic Banded Tail (7; ~0.34 m trailing behind along -Y)
    BoneSpec("tail_01", "pelvis", (0.0, -0.026, 0.140), (0.0, -0.075, 0.128), 0.015, 0.008, "ball", (1, 0, 0), (-65, 65), 2.5, 0.4),
    BoneSpec("tail_02", "tail_01", (0.0, -0.075, 0.128), (0.0, -0.126, 0.118), 0.014, 0.007, "ball", (1, 0, 0), (-55, 55), 2.2, 0.35),
    BoneSpec("tail_03", "tail_02", (0.0, -0.126, 0.118), (0.0, -0.178, 0.112), 0.013, 0.006, "ball", (1, 0, 0), (-55, 55), 2.0, 0.3),
    BoneSpec("tail_04", "tail_03", (0.0, -0.178, 0.112), (0.0, -0.228, 0.112), 0.012, 0.005, "ball", (1, 0, 0), (-55, 55), 1.8, 0.28),
    BoneSpec("tail_05", "tail_04", (0.0, -0.228, 0.112), (0.0, -0.276, 0.118), 0.011, 0.004, "ball", (1, 0, 0), (-55, 55), 1.5, 0.25),
    BoneSpec("tail_06", "tail_05", (0.0, -0.276, 0.118), (0.0, -0.320, 0.126), 0.010, 0.003, "ball", (1, 0, 0), (-55, 55), 1.2, 0.22),
    BoneSpec("tail_07", "tail_06", (0.0, -0.320, 0.126), (0.0, -0.360, 0.136), 0.009, 0.002, "ball", (1, 0, 0), (-55, 55), 1.0, 0.20),
)


# ── Exact 36-bone Human Caregiver Deform Skeleton (~1.72 m tall) ──────────────
CAREGIVER_BONES: tuple[BoneSpec, ...] = (
    # Spine + Head + Gaze (10)
    BoneSpec("pelvis", None, (0.0, 0.0, 0.94), (0.0, 0.0, 1.06), 0.145, 11.0, "free", (0, 0, 1), (-180, 180), 0.0, 0.0),
    BoneSpec("spine_01", "pelvis", (0.0, 0.0, 1.06), (0.0, 0.0, 1.18), 0.135, 8.5, "ball", (1, 0, 0), (-25, 35), 250.0, 25.0),
    BoneSpec("spine_02", "spine_01", (0.0, 0.0, 1.18), (0.0, 0.0, 1.30), 0.140, 8.0, "ball", (1, 0, 0), (-25, 35), 250.0, 25.0),
    BoneSpec("chest", "spine_02", (0.0, 0.0, 1.30), (0.0, 0.0, 1.42), 0.155, 9.0, "ball", (1, 0, 0), (-20, 30), 260.0, 26.0),
    BoneSpec("upper_chest", "chest", (0.0, 0.0, 1.42), (0.0, 0.0, 1.50), 0.145, 4.5, "ball", (1, 0, 0), (-15, 25), 220.0, 22.0),
    BoneSpec("neck", "upper_chest", (0.0, 0.0, 1.50), (0.0, 0.01, 1.57), 0.055, 1.4, "ball", (1, 0, 0), (-45, 45), 80.0, 8.0),
    BoneSpec("head", "neck", (0.0, 0.01, 1.57), (0.0, 0.01, 1.74), 0.098, 4.5, "ball", (1, 0, 0), (-60, 60), 90.0, 9.0),
    BoneSpec("eye_L", "head", (-0.034, 0.104, 1.662), (-0.034, 0.130, 1.662), 0.0145, 0.01, "ball", (0, 0, 1), (-35, 35), 6.0, 0.8),
    BoneSpec("eye_R", "head", (0.034, 0.104, 1.662), (0.034, 0.130, 1.662), 0.0145, 0.01, "ball", (0, 0, 1), (-35, 35), 6.0, 0.8),
    BoneSpec("jaw", "head", (0.0, 0.02, 1.60), (0.0, 0.09, 1.58), 0.038, 0.3, "hinge", (1, 0, 0), (0, 35), 10.0, 1.0),
    # Left Arm + Pointing Hand (9)
    BoneSpec("clavicle_L", "upper_chest", (-0.04, 0.0, 1.46), (-0.18, 0.0, 1.45), 0.045, 0.8, "hinge", (0, 0, 1), (-20, 20), 120.0, 12.0),
    BoneSpec("upperarm_L", "clavicle_L", (-0.18, 0.0, 1.45), (-0.28, 0.01, 1.18), 0.048, 2.2, "ball", (1, 0, 0), (-90, 160), 110.0, 11.0),
    BoneSpec("forearm_L", "upperarm_L", (-0.28, 0.01, 1.18), (-0.34, 0.05, 0.94), 0.038, 1.4, "hinge", (1, 0, 0), (-145, 5), 85.0, 8.5),
    BoneSpec("hand_L", "forearm_L", (-0.34, 0.05, 0.94), (-0.36, 0.07, 0.86), 0.032, 0.45, "ball", (1, 0, 0), (-65, 65), 35.0, 3.5),
    BoneSpec("thumb_L", "hand_L", (-0.33, 0.08, 0.90), (-0.31, 0.11, 0.87), 0.010, 0.03, "hinge", (0, 1, 0), (-20, 70), 8.0, 0.8),
    BoneSpec("thumb_tip_L", "thumb_L", (-0.31, 0.11, 0.87), (-0.30, 0.13, 0.85), 0.008, 0.02, "hinge", (0, 1, 0), (-10, 70), 6.0, 0.6),
    BoneSpec("index_L", "hand_L", (-0.35, 0.08, 0.86), (-0.36, 0.10, 0.82), 0.009, 0.02, "hinge", (1, 0, 0), (-10, 90), 8.0, 0.8),
    BoneSpec("index_tip_L", "index_L", (-0.36, 0.10, 0.82), (-0.37, 0.12, 0.78), 0.007, 0.01, "hinge", (1, 0, 0), (-5, 85), 6.0, 0.6),
    BoneSpec("fingers_L", "hand_L", (-0.37, 0.06, 0.86), (-0.39, 0.07, 0.79), 0.018, 0.08, "hinge", (1, 0, 0), (-10, 95), 10.0, 1.0),
    # Right Arm + Pointing Hand (9)
    BoneSpec("clavicle_R", "upper_chest", (0.04, 0.0, 1.46), (0.18, 0.0, 1.45), 0.045, 0.8, "hinge", (0, 0, 1), (-20, 20), 120.0, 12.0),
    BoneSpec("upperarm_R", "clavicle_R", (0.18, 0.0, 1.45), (0.28, 0.01, 1.18), 0.048, 2.2, "ball", (1, 0, 0), (-90, 160), 110.0, 11.0),
    BoneSpec("forearm_R", "upperarm_R", (0.28, 0.01, 1.18), (0.34, 0.05, 0.94), 0.038, 1.4, "hinge", (1, 0, 0), (-145, 5), 85.0, 8.5),
    BoneSpec("hand_R", "forearm_R", (0.34, 0.05, 0.94), (0.36, 0.07, 0.86), 0.032, 0.45, "ball", (1, 0, 0), (-65, 65), 35.0, 3.5),
    BoneSpec("thumb_R", "hand_R", (0.33, 0.08, 0.90), (0.31, 0.11, 0.87), 0.010, 0.03, "hinge", (0, 1, 0), (-70, 20), 8.0, 0.8),
    BoneSpec("thumb_tip_R", "thumb_R", (0.31, 0.11, 0.87), (0.30, 0.13, 0.85), 0.008, 0.02, "hinge", (0, 1, 0), (-70, 10), 6.0, 0.6),
    BoneSpec("index_R", "hand_R", (0.35, 0.08, 0.86), (0.36, 0.10, 0.82), 0.009, 0.02, "hinge", (1, 0, 0), (-10, 90), 8.0, 0.8),
    BoneSpec("index_tip_R", "index_R", (0.36, 0.10, 0.82), (0.37, 0.12, 0.78), 0.007, 0.01, "hinge", (1, 0, 0), (-5, 85), 6.0, 0.6),
    BoneSpec("fingers_R", "hand_R", (0.37, 0.06, 0.86), (0.39, 0.07, 0.79), 0.018, 0.08, "hinge", (1, 0, 0), (-10, 95), 10.0, 1.0),
    # Left Leg (4)
    BoneSpec("thigh_L", "pelvis", (-0.10, 0.0, 0.94), (-0.11, 0.0, 0.50), 0.078, 7.5, "ball", (1, 0, 0), (-115, 35), 220.0, 22.0),
    BoneSpec("shin_L", "thigh_L", (-0.11, 0.0, 0.50), (-0.11, -0.01, 0.08), 0.056, 3.6, "hinge", (1, 0, 0), (-5, 140), 180.0, 18.0),
    BoneSpec("foot_L", "shin_L", (-0.11, -0.01, 0.08), (-0.11, 0.14, 0.03), 0.042, 1.0, "ball", (1, 0, 0), (-45, 50), 90.0, 9.0),
    BoneSpec("toes_L", "foot_L", (-0.11, 0.14, 0.03), (-0.11, 0.22, 0.02), 0.025, 0.2, "hinge", (1, 0, 0), (-25, 65), 35.0, 3.5),
    # Right Leg (4)
    BoneSpec("thigh_R", "pelvis", (0.10, 0.0, 0.94), (0.11, 0.0, 0.50), 0.078, 7.5, "ball", (1, 0, 0), (-115, 35), 220.0, 22.0),
    BoneSpec("shin_R", "thigh_R", (0.11, 0.0, 0.50), (0.11, -0.01, 0.08), 0.056, 3.6, "hinge", (1, 0, 0), (-5, 140), 180.0, 18.0),
    BoneSpec("foot_R", "shin_R", (0.11, -0.01, 0.08), (0.11, 0.14, 0.03), 0.042, 1.0, "ball", (1, 0, 0), (-45, 50), 90.0, 9.0),
    BoneSpec("toes_R", "foot_R", (0.11, 0.14, 0.03), (0.11, 0.22, 0.02), 0.025, 0.2, "hinge", (1, 0, 0), (-25, 65), 35.0, 3.5),
)


# ── Named Troop PBR Variants (zero re-rigging; share identical 40-bone rig) ───
TROOP_VARIANTS: dict[str, CoatVariant] = {
    "momo": CoatVariant(
        name="momo",
        display_name="Momo",
        body_rgb=(0.36, 0.17, 0.07),
        belly_rgb=(0.56, 0.39, 0.24),
        tuft_rgb=(0.90, 0.88, 0.83),
        tail_band_dark=(0.10, 0.06, 0.04),
        tail_band_light=(0.52, 0.36, 0.22),
        face_rgb=(0.52, 0.35, 0.25),
        iris_rgb=(0.68, 0.38, 0.08),
        scale=1.00,
    ),
    "pip": CoatVariant(
        name="pip",
        display_name="Pip",
        body_rgb=(0.24, 0.25, 0.28),
        belly_rgb=(0.50, 0.49, 0.47),
        tuft_rgb=(0.86, 0.83, 0.74),
        tail_band_dark=(0.08, 0.08, 0.10),
        tail_band_light=(0.44, 0.43, 0.42),
        face_rgb=(0.48, 0.36, 0.29),
        iris_rgb=(0.38, 0.44, 0.16),
        scale=0.98,
    ),
    "kiki": CoatVariant(
        name="kiki",
        display_name="Kiki",
        body_rgb=(0.50, 0.33, 0.11),
        belly_rgb=(0.68, 0.54, 0.32),
        tuft_rgb=(0.90, 0.86, 0.76),
        tail_band_dark=(0.07, 0.05, 0.04),
        tail_band_light=(0.58, 0.44, 0.24),
        face_rgb=(0.54, 0.38, 0.27),
        iris_rgb=(0.40, 0.18, 0.06),
        scale=0.96,
    ),
    "luna": CoatVariant(
        name="luna",
        display_name="Luna",
        body_rgb=(0.20, 0.11, 0.07),
        belly_rgb=(0.52, 0.40, 0.31),
        tuft_rgb=(0.88, 0.84, 0.78),
        tail_band_dark=(0.06, 0.04, 0.03),
        tail_band_light=(0.40, 0.29, 0.20),
        face_rgb=(0.48, 0.36, 0.28),
        iris_rgb=(0.52, 0.26, 0.08),
        scale=0.92,
    ),
}


def validate_skeleton(bones: Sequence[BoneSpec]) -> dict[str, BoneSpec]:
    by_name: dict[str, BoneSpec] = {}
    roots = []
    for b in bones:
        if b.name in by_name:
            raise ValueError(f"Duplicate bone name: {b.name}")
        by_name[b.name] = b
        if b.parent is None:
            roots.append(b.name)
    if len(roots) != 1 or roots[0] != "pelvis":
        raise ValueError(f"Expected single root 'pelvis', got {roots}")
    for b in bones:
        if b.parent is not None and b.parent not in by_name:
            raise ValueError(f"Bone {b.name} references missing parent {b.parent}")
    # Verify topological reachability (no cycles)
    visited: set[str] = set()
    def visit(n: str, stack: set[str]) -> None:
        if n in stack:
            raise ValueError(f"Cycle detected at bone {n}")
        if n in visited:
            return
        stack.add(n)
        p = by_name[n].parent
        if p is not None:
            visit(p, stack)
        stack.remove(n)
        visited.add(n)
    for name in by_name:
        visit(name, set())
    return by_name


def _fmt3(v: tuple[float, float, float]) -> str:
    return f"{v[0]:.5f} {v[1]:.5f} {v[2]:.5f}"


def export_mjcf_xml(
    bones: Sequence[BoneSpec],
    out_path: Path,
    model_name: str,
    scale: float = 1.0,
) -> Path:
    """Export canonical BoneSpec tree as MuJoCo / Newton MJCF XML."""
    by_name = validate_skeleton(bones)
    children: dict[str | None, list[BoneSpec]] = {}
    for b in bones:
        children.setdefault(b.parent, []).append(b)

    root = ET.Element("mujoco", model=model_name)
    ET.SubElement(root, "compiler", angle="degree", coordinate="local", inertiafromgeom="true")
    opt = ET.SubElement(root, "option", timestep="0.002", gravity="0 0 -9.81")
    opt.set("iterations", "50")

    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", type="capsule", condim="3", friction="0.9 0.05 0.01", rgba="0.72 0.56 0.42 1")
    ET.SubElement(default, "joint", damping="0.15", armature="0.001")

    worldbody = ET.SubElement(root, "worldbody")
    actuators = ET.SubElement(root, "actuator")

    def add_body(parent_el: ET.Element, spec: BoneSpec) -> None:
        if spec.parent is None:
            rel_pos = tuple(c * scale for c in spec.head)
        else:
            p_head = by_name[spec.parent].head
            rel_pos = tuple((spec.head[i] - p_head[i]) * scale for i in range(3))
        end_rel = tuple((spec.tail[i] - spec.head[i]) * scale for i in range(3))
        body_el = ET.SubElement(parent_el, "body", name=spec.name, pos=_fmt3(rel_pos))

        if spec.joint_type == "free":
            ET.SubElement(body_el, "freejoint", name=f"{spec.name}_root")
        elif spec.joint_type == "hinge":
            jname = f"{spec.name}_joint"
            ET.SubElement(
                body_el,
                "joint",
                name=jname,
                type="hinge",
                axis=_fmt3(spec.axis),
                limited="true",
                range=f"{spec.rom_deg[0]:.1f} {spec.rom_deg[1]:.1f}",
                damping=f"{max(0.02, spec.kv * 0.05):.4f}",
            )
            ET.SubElement(
                actuators,
                "position",
                name=f"{spec.name}_act",
                joint=jname,
                kp=f"{spec.kp:.2f}",
                kv=f"{spec.kv:.2f}",
                ctrlrange=f"{spec.rom_deg[0]:.1f} {spec.rom_deg[1]:.1f}",
            )
        else:
            # 3-DOF ball joint decomposed into clean hinge? Keep native ball for Newton/MuJoCo parity
            jname = f"{spec.name}_joint"
            ET.SubElement(
                body_el,
                "joint",
                name=jname,
                type="ball",
                limited="true",
                range=f"0 {max(abs(spec.rom_deg[0]), abs(spec.rom_deg[1])):.1f}",
                damping=f"{max(0.02, spec.kv * 0.05):.4f}",
            )

        # Ensure non-degenerate capsule length
        seg_len = sum(c * c for c in end_rel) ** 0.5
        if seg_len < 1e-4:
            end_rel = (0.0, 0.0, spec.radius * scale)
        ET.SubElement(
            body_el,
            "geom",
            name=f"{spec.name}_geom",
            fromto=f"0 0 0 {_fmt3(end_rel)}",
            size=f"{spec.radius * scale:.5f}",
            mass=f"{spec.mass_kg * (scale ** 3):.5f}",
        )

        if spec.name in ("eye_L", "eye_R"):
            ET.SubElement(
                body_el,
                "site",
                name=f"{spec.name}_site",
                pos=_fmt3(end_rel),
                size=f"{spec.radius * 0.5 * scale:.5f}",
                rgba="0.1 0.8 1.0 1",
            )

        for child in children.get(spec.name, []):
            add_body(body_el, child)

    add_body(worldbody, by_name["pelvis"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = ET.tostring(root, encoding="utf-8")
    pretty = minidom.parseString(raw).toprettyxml(indent="  ", encoding="utf-8")
    out_path.write_bytes(pretty)
    return out_path


assert len(MARMOSET_BONES) == 40, f"Expected 40 marmoset bones, got {len(MARMOSET_BONES)}"
assert len(CAREGIVER_BONES) == 36, f"Expected 36 caregiver bones, got {len(CAREGIVER_BONES)}"
validate_skeleton(MARMOSET_BONES)
validate_skeleton(CAREGIVER_BONES)
