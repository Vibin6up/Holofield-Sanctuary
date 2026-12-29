# Copyright 2026 Vibin6up
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""In-memory USD animation library & per-character playback/blend controller (v0.7.0).

Loads Astra's 18 standalone 30 FPS `UsdSkel.Animation` crates (`14` Marmoset +
`4` Caregiver) once into contiguous NumPy arrays (zero per-tick disk reads or USD
reopening), preserves exact per-character scaling (`Momo=1.00, Pip=0.98, Kiki=0.96,
Luna=0.92, Caregiver=1.00`), avoids double-applying rest orientations, and composes
authored body motion strictly underneath live brain control:
  - `eye_L` / `eye_R` are EXCLUDED from clip blending and driven last by live vergence/gaze.
  - `head` / `neck` layer live tracking gently over authored posture (respecting ROM).
  - `tail_01..07` layer a light damped spring turn-counterbalance on top of the authored tail.
  - `jaw` preserves authored call/eat/drink articulation.
  - `expr_*` blendshapes remain completely untouched and live-driven.

Quaternion convention throughout: `(w, x, y, z)` float32 unit quaternions.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from pxr import Usd, UsdSkel

from rigs.skeleton_schema import CAREGIVER_BONES, MARMOSET_BONES
from sanctuary.primate_motor import BehaviorState

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ANIM_DIR = REPO_ROOT / "assets" / "generated" / "animations"

MARMOSET_REF_PELVIS_Z = 0.145
CAREGIVER_REF_PELVIS_Z = 0.940

_NOMINAL_SPEEDS: dict[str, float] = {
    "walk_quad": 0.185,
    "run_bound": 0.385,
    "crawl_low_petdoor": 0.160,
    "climb_vertical": 0.280,
    "cg_walk": 0.780,
}

_LOCOMOTION_LOOPS = frozenset({"walk_quad", "run_bound", "crawl_low_petdoor"})
_UPPER_CALL_BONES = frozenset({"chest", "neck", "head", "jaw", "ear_L", "tuft_L", "ear_R", "tuft_R"})
_UPPER_EAT_BONES = frozenset({
    "spine_02", "chest", "neck", "head", "jaw",
    "ear_L", "tuft_L", "ear_R", "tuft_R",
    "clavicle_L", "upperarm_L", "forearm_L", "hand_L", "thumb_L", "fingers_L",
    "clavicle_R", "upperarm_R", "forearm_R", "hand_R", "thumb_R", "fingers_R",
})
_CG_WAVE_OVERLAY_BONES = frozenset({
    "clavicle_R", "upperarm_R", "forearm_R", "hand_R",
    "thumb_R", "thumb_tip_R", "index_R", "index_tip_R", "fingers_R",
})

_MARMOSET_ROM_RAD: dict[str, tuple[float, float]] = {
    b.name: (math.radians(b.rom_deg[0]), math.radians(b.rom_deg[1])) for b in MARMOSET_BONES
}
_CAREGIVER_ROM_RAD: dict[str, tuple[float, float]] = {
    b.name: (math.radians(b.rom_deg[0]), math.radians(b.rom_deg[1])) for b in CAREGIVER_BONES
}

_MARMOSET_CANONICAL_SET = frozenset(b.name for b in MARMOSET_BONES)
_CAREGIVER_CANONICAL_SET = frozenset(b.name for b in CAREGIVER_BONES)


# ── Fast Vectorized Quaternion & FK Helpers ((w, x, y, z)) ───────────────────

def quat_normalize_batch(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-12, norm, 1.0)
    out = arr / safe
    # Replace degenerate zero rows with identity (1, 0, 0, 0)
    bad = (norm[..., 0] <= 1e-12)
    if np.any(bad):
        out[bad] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return out


def quat_mul_batch(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    out = np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )
    return quat_normalize_batch(out)


def quat_mul_single(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    out = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )
    n = float(np.linalg.norm(out))
    return out / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def quat_from_euler_xyz_np(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    hx, hy, hz = 0.5 * rx, 0.5 * ry, 0.5 * rz
    qx = np.array([math.cos(hx), math.sin(hx), 0.0, 0.0], dtype=np.float32)
    qy = np.array([math.cos(hy), 0.0, math.sin(hy), 0.0], dtype=np.float32)
    qz = np.array([math.cos(hz), 0.0, 0.0, math.sin(hz)], dtype=np.float32)
    return quat_mul_single(qz, quat_mul_single(qy, qx))


def quat_from_axis_angle_np(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    if abs(angle_rad) < 1e-10:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ax, ay, az = axis
    inv = 1.0 / max(1e-12, math.sqrt(ax * ax + ay * ay + az * az))
    h = 0.5 * angle_rad
    s = math.sin(h)
    return np.array([math.cos(h), ax * inv * s, ay * inv * s, az * inv * s], dtype=np.float32)


def quat_slerp_batch(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Shortest-path hemisphere-aligned vectorized SLERP over `(J, 4)` quaternions."""
    u = max(0.0, min(1.0, float(t)))
    if u <= 1e-6:
        return quat_normalize_batch(q0)
    if u >= 1.0 - 1e-6:
        return quat_normalize_batch(q1)
    a = quat_normalize_batch(q0)
    b = quat_normalize_batch(q1)
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0.0, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    # Use nlerp when nearly parallel for numerical stability & speed
    linear_mask = dot[..., 0] > 0.9995
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_t = np.sin(theta)
    safe_sin = np.where(sin_t > 1e-8, sin_t, 1.0)
    wa = np.sin((1.0 - u) * theta) / safe_sin
    wb = np.sin(u * theta) / safe_sin
    out = wa * a + wb * b
    if np.any(linear_mask):
        out[linear_mask] = (1.0 - u) * a[linear_mask] + u * b[linear_mask]
    return quat_normalize_batch(out)


def quat_to_rotmat_batch(q: np.ndarray) -> np.ndarray:
    """Convert `(J, 4)` unit `(w, x, y, z)` quaternions to `(J, 3, 3)` rotation matrices."""
    qn = quat_normalize_batch(q)
    w, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.empty((qn.shape[0], 3, 3), dtype=np.float32)
    m[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    m[:, 0, 1] = 2.0 * (xy - wz)
    m[:, 0, 2] = 2.0 * (xz + wy)
    m[:, 1, 0] = 2.0 * (xy + wz)
    m[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    m[:, 1, 2] = 2.0 * (yz - wx)
    m[:, 2, 0] = 2.0 * (xz - wy)
    m[:, 2, 1] = 2.0 * (yz + wx)
    m[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return m


def compute_skeleton_fk(
    parent_indices: Sequence[int],
    translations: np.ndarray,
    rotations: np.ndarray,
    scales: np.ndarray | None = None,
    needed_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute character-local `(world_pos (J,3), world_rot (J,3,3))` matching `UsdSkel`.

    When `needed_indices` is supplied, only joints in that precomputed topologically
    ordered ancestor subset are evaluated (skipping unused fingers/toes/tail!).
    """
    n = len(parent_indices)
    world_p = np.zeros((n, 3), dtype=np.float32)
    world_r = np.zeros((n, 3, 3), dtype=np.float32)
    if needed_indices is None:
        local_r = quat_to_rotmat_batch(rotations)
        if scales is not None:
            local_r = local_r * scales[:, None, :]
        for i in range(n):
            pi = int(parent_indices[i])
            if pi < 0:
                world_p[i] = translations[i]
                world_r[i] = local_r[i]
            else:
                world_p[i] = world_p[pi] + world_r[pi] @ translations[i]
                world_r[i] = world_r[pi] @ local_r[i]
        return world_p, world_r

    sub_idx = np.asarray(needed_indices, dtype=np.int32)
    sub_r = quat_to_rotmat_batch(rotations[sub_idx])
    if scales is not None:
        sub_r = sub_r * scales[sub_idx, None, :]
    for k, i in enumerate(sub_idx):
        ii = int(i)
        pi = int(parent_indices[ii])
        if pi < 0:
            world_p[ii] = translations[ii]
            world_r[ii] = sub_r[k]
        else:
            world_p[ii] = world_p[pi] + world_r[pi] @ translations[ii]
            world_r[ii] = world_r[pi] @ sub_r[k]
    return world_p, world_r


def _smoothstep01(t: float) -> float:
    u = max(0.0, min(1.0, float(t)))
    return u * u * (3.0 - 2.0 * u)


# ── Clip Storage & In-Memory Cached Library ──────────────────────────────────

@dataclass(frozen=True)
class ClipData:
    name: str
    species: str
    fps: float
    frame_count: int
    loop: bool
    ref_pelvis_z: float
    joint_names: tuple[str, ...]
    translations: np.ndarray  # (F, J, 3) float32
    rotations: np.ndarray     # (F, J, 4) float32 (w, x, y, z), sign-aligned & unit norm
    scales: np.ndarray        # (F, J, 3) float32

    @property
    def max_frame(self) -> float:
        return float(max(1, self.frame_count - 1))

    @property
    def duration_s(self) -> float:
        return self.max_frame / max(1e-6, self.fps)

    def sample(self, frame: float, joint_remap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sample `(translations (J_tgt, 3), rotations (J_tgt, 4))` at continuous `frame`."""
        last_idx = max(0, self.frame_count - 1)
        if last_idx == 0:
            t_out = self.translations[0, joint_remap]
            q_out = self.rotations[0, joint_remap]
            return t_out.copy(), q_out.copy()

        if self.loop:
            f = float(frame) % float(last_idx)
        else:
            f = max(0.0, min(float(last_idx), float(frame)))

        i0 = min(last_idx, int(math.floor(f)))
        i1 = min(last_idx, i0 + 1)
        alpha = f - float(i0)
        if alpha <= 1e-6 or i0 == i1:
            t_s = self.translations[i0, joint_remap]
            q_s = self.rotations[i0, joint_remap]
            return t_s.copy(), q_s.copy()

        t_s = (1.0 - alpha) * self.translations[i0, joint_remap] + alpha * self.translations[i1, joint_remap]
        q_s = quat_slerp_batch(self.rotations[i0, joint_remap], self.rotations[i1, joint_remap], alpha)
        return t_s.astype(np.float32), q_s.astype(np.float32)


class SanctuaryAnimationLibrary:
    """Process-wide cached library of Astra's standalone `UsdSkel.Animation` crates."""

    _CACHE: dict[Path, "SanctuaryAnimationLibrary"] = {}
    load_count: int = 0

    def __init__(
        self,
        anim_dir: Path,
        *,
        fps: float = 30.0,
        clips: dict[str, ClipData] | None = None,
    ) -> None:
        self.anim_dir = anim_dir
        self.fps = float(fps)
        self.clips: dict[str, ClipData] = dict(clips or {})

    @property
    def available(self) -> bool:
        return len(self.clips) > 0

    def has_species(self, species: str) -> bool:
        return any(c.species == species for c in self.clips.values())

    def get(self, clip_name: str) -> Optional[ClipData]:
        return self.clips.get(clip_name)

    def clip_names(self, species: str | None = None) -> list[str]:
        if species is None:
            return sorted(self.clips.keys())
        return sorted(name for name, c in self.clips.items() if c.species == species)

    @classmethod
    def clear_cache(cls) -> None:
        cls._CACHE.clear()

    @classmethod
    def load(
        cls,
        anim_dir: Path | str | None = None,
        *,
        use_cache: bool = True,
    ) -> "SanctuaryAnimationLibrary":
        root = Path(anim_dir) if anim_dir is not None else DEFAULT_ANIM_DIR
        resolved = root.resolve()
        if use_cache and resolved in cls._CACHE:
            return cls._CACHE[resolved]

        manifest_path = resolved / "manifest.json"
        if not manifest_path.exists():
            empty = cls(resolved, fps=30.0, clips={})
            if use_cache:
                cls._CACHE[resolved] = empty
            return empty

        cls.load_count += 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fps = float(manifest.get("fps", 30.0))
        loaded: dict[str, ClipData] = {}

        for entry in manifest.get("clips", []):
            name = str(entry["name"])
            species = str(entry["species"])
            frame_count = int(entry["frame_count"])
            loop = bool(entry["loop"])
            rel_file = str(entry["file"])
            clip_path = resolved / rel_file
            if not clip_path.exists():
                continue

            stage = Usd.Stage.Open(str(clip_path))
            if stage is None:
                continue
            dp = stage.GetDefaultPrim()
            if not dp.IsValid() or not dp.IsA(UsdSkel.Animation):
                anims = [p for p in stage.Traverse() if p.IsA(UsdSkel.Animation)]
                if not anims:
                    continue
                dp = anims[0]
            anim = UsdSkel.Animation(dp)
            joints = [str(j).split("/")[-1] for j in (anim.GetJointsAttr().Get() or [])]
            expected_set = _MARMOSET_CANONICAL_SET if species == "marmoset" else _CAREGIVER_CANONICAL_SET
            if not expected_set.issubset(set(joints)):
                raise ValueError(f"Clip {name} missing canonical bones: {sorted(expected_set - set(joints))}")

            t_attr = anim.GetTranslationsAttr()
            r_attr = anim.GetRotationsAttr()
            s_attr = anim.GetScalesAttr()
            r_times = list(r_attr.GetTimeSamples() or [])
            if len(r_times) < 2:
                raise ValueError(f"Clip {name} has insufficient rotation samples: {len(r_times)}")
            # Use manifest frame_count as source of truth; sample evenly across authored time codes
            if len(r_times) >= frame_count:
                sample_times = r_times[:frame_count]
            else:
                sample_times = [float(i) for i in range(frame_count)]

            n_j = len(joints)
            trans_arr = np.empty((frame_count, n_j, 3), dtype=np.float32)
            rots_arr = np.empty((frame_count, n_j, 4), dtype=np.float32)
            scales_arr = np.ones((frame_count, n_j, 3), dtype=np.float32)

            prev_q: np.ndarray | None = None
            for fi, tc in enumerate(sample_times):
                tv = t_attr.Get(tc)
                if tv is not None:
                    trans_arr[fi] = np.asarray([[float(v[0]), float(v[1]), float(v[2])] for v in tv], dtype=np.float32)
                else:
                    trans_arr[fi] = 0.0

                rv = r_attr.Get(tc)
                if rv is not None:
                    q_row = np.asarray(
                        [[float(q.GetReal()), float(q.GetImaginary()[0]), float(q.GetImaginary()[1]), float(q.GetImaginary()[2])] for q in rv],
                        dtype=np.float32,
                    )
                    q_row = quat_normalize_batch(q_row)
                    if prev_q is not None:
                        dots = np.sum(prev_q * q_row, axis=-1, keepdims=True)
                        q_row = np.where(dots < 0.0, -q_row, q_row)
                    rots_arr[fi] = q_row
                    prev_q = q_row
                else:
                    rots_arr[fi] = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_j, 1))

                sv = s_attr.Get(tc)
                if sv is not None:
                    scales_arr[fi] = np.asarray([[float(v[0]), float(v[1]), float(v[2])] for v in sv], dtype=np.float32)

            ref_pz = MARMOSET_REF_PELVIS_Z if species == "marmoset" else CAREGIVER_REF_PELVIS_Z
            loaded[name] = ClipData(
                name=name,
                species=species,
                fps=fps,
                frame_count=frame_count,
                loop=loop,
                ref_pelvis_z=ref_pz,
                joint_names=tuple(joints),
                translations=trans_arr,
                rotations=rots_arr,
                scales=scales_arr,
            )
            # Release USD stage reference immediately (pure NumPy arrays retained in RAM)
            del stage

        lib = cls(resolved, fps=fps, clips=loaded)
        if use_cache:
            cls._CACHE[resolved] = lib
        return lib


# ── Per-Character Animation Selection, Crossfade & Live-Control Composer ─────

def select_marmoset_clip(
    behavior: BehaviorState | str,
    *,
    perched: bool = False,
    grooming_role: str = "",
    calling_kind: str = "",
) -> str:
    b = behavior if isinstance(behavior, BehaviorState) else BehaviorState(behavior)
    if b == BehaviorState.QUADRUPED_WALK:
        return "walk_quad"
    if b == BehaviorState.BOUND_GALLOP:
        return "run_bound"
    if b == BehaviorState.LOW_CRAWL_PETDOOR:
        return "crawl_low_petdoor"
    if b == BehaviorState.VERTICAL_CLIMB:
        return "climb_vertical"
    if b == BehaviorState.LEAP_HOP:
        return "leap_hop"
    if b == BehaviorState.FORAGE_EAT:
        return "forage_eat"
    if b == BehaviorState.DRINK_LAP:
        return "drink_lap"
    if b == BehaviorState.SOCIAL_GROOM:
        return "groom_receive" if grooming_role == "recipient" else "groom_give"
    if b == BehaviorState.VOCAL_CONTACT_CALL:
        return "call_trill" if calling_kind == "trill" else "call_phee"
    if b == BehaviorState.CURLED_SLEEP:
        return "sleep_curl"
    return "idle_perch_sit" if perched else "idle_quad_alert"


def select_caregiver_clip(
    *,
    speed: float,
    crouching: bool,
    waving: bool,
) -> tuple[str, Optional[str]]:
    if crouching:
        base = "cg_kneel_idle"
    elif speed > 0.08:
        base = "cg_walk"
    else:
        base = "cg_idle"
    if waving:
        if base == "cg_idle":
            return "cg_wave_call", None
        return base, "cg_wave_call"
    return base, None


@dataclass
class ComposedPose:
    clip_name: str
    frame: float
    overlay_clip: Optional[str]
    translations: np.ndarray    # (J, 3) float32
    rotations: np.ndarray       # (J, 4) float32 unit (w, x, y, z)
    scales: np.ndarray          # (J, 3) float32
    eye_L_pos: np.ndarray       # (3,) float32 character-local
    eye_R_pos: np.ndarray       # (3,) float32 character-local
    eye_L_fwd: np.ndarray       # (3,) float32 character-local
    eye_R_fwd: np.ndarray       # (3,) float32 character-local
    grip_center: np.ndarray     # (3,) float32 character-local (midpoint of palms & fingers)
    jaw_pos: np.ndarray         # (3,) float32 character-local
    oneshot_done: bool
    overlay_frame: float = 0.0


@dataclass
class _OverlayState:
    clip_name: str = ""
    frame: float = 0.0
    weight: float = 0.0
    active: bool = False
    fade_out: bool = False


class CharacterAnimationController:
    """Independent stateful animation blender for one character (marmoset or caregiver)."""

    def __init__(
        self,
        *,
        species: str,
        name: str,
        library: SanctuaryAnimationLibrary,
        target_joint_names: Sequence[str],
        rest_t: np.ndarray,
        rest_q: np.ndarray,
        rest_s: np.ndarray,
        parent_indices: Sequence[int],
        seed: int = 0,
        initial_clip: str | None = None,
    ) -> None:
        self.species = species
        self.name = name
        self.library = library
        self.target_joint_names = tuple(target_joint_names)
        self.joint_index: dict[str, int] = {jn: i for i, jn in enumerate(self.target_joint_names)}
        self.rest_t = np.asarray(rest_t, dtype=np.float32).copy()
        self.rest_q = quat_normalize_batch(np.asarray(rest_q, dtype=np.float32).copy())
        self.rest_s = np.asarray(rest_s, dtype=np.float32).copy()
        self.parent_indices = tuple(int(p) for p in parent_indices)

        self.ref_pelvis_z = MARMOSET_REF_PELVIS_Z if species == "marmoset" else CAREGIVER_REF_PELVIS_Z
        self.target_scale = float(self.rest_t[0, 2]) / self.ref_pelvis_z if self.rest_t.shape[0] > 0 else 1.0
        self._rom = _MARMOSET_ROM_RAD if species == "marmoset" else _CAREGIVER_ROM_RAD

        # Precompute exact clip-joint -> target-joint remap indices once
        self._remaps: dict[str, np.ndarray] = {}
        for cname, cdata in library.clips.items():
            if cdata.species != species:
                continue
            src_map = {jn: idx for idx, jn in enumerate(cdata.joint_names)}
            self._remaps[cname] = np.array([src_map[jn] for jn in self.target_joint_names], dtype=np.int32)

        # Deterministic per-character individuality (desynchronized troop loops!)
        phase_hash = ((seed * 2654435761) & 0xFFFFFFFF) / float(0x100000000)
        self.cadence_factor = 0.96 + 0.08 * (((seed * 48271) % 997) / 996.0)
        default_idle = initial_clip or ("idle_quad_alert" if species == "marmoset" else "cg_idle")
        self.current_clip: str = default_idle
        init_data = library.get(default_idle)
        self.current_frame: float = phase_hash * init_data.max_frame if (init_data and init_data.loop) else 0.0

        self.prev_clip: Optional[str] = None
        self.prev_frame: float = 0.0
        self.prev_rate: float = 1.0
        self.blend_elapsed: float = 0.0
        self.blend_duration: float = 0.16
        self.oneshot_done: bool = False
        self._overlay = _OverlayState()
        self._last_rate: float = 1.0

        # Subtle damped tail spring layered on top of authored tail motion
        self._tail_yaw_spring = np.zeros(7, dtype=np.float32)
        self._tail_yaw_vel = np.zeros(7, dtype=np.float32)

        # Cached eye/grip joint indices for zero-overhead FK readout
        self._idx_eye_l = self.joint_index.get("eye_L", -1)
        self._idx_eye_r = self.joint_index.get("eye_R", -1)
        self._idx_jaw = self.joint_index.get("jaw", -1)
        self._idx_neck = self.joint_index.get("neck", -1)
        self._idx_head = self.joint_index.get("head", -1)
        self._idx_hand_l = self.joint_index.get("hand_L", -1)
        self._idx_hand_r = self.joint_index.get("hand_R", -1)
        self._idx_fing_l = self.joint_index.get("fingers_L", -1)
        self._idx_fing_r = self.joint_index.get("fingers_R", -1)
        self._tail_indices = tuple(self.joint_index.get(f"tail_0{s}", -1) for s in range(1, 8))

        # Precompute minimal topologically-ordered FK ancestor chains (eye/jaw & eye/jaw+hands)
        def _ancestor_chain(targets: Sequence[int]) -> tuple[int, ...]:
            need: set[int] = set()
            for ti in targets:
                cur = int(ti)
                while cur >= 0 and cur not in need:
                    need.add(cur)
                    cur = int(self.parent_indices[cur])
            return tuple(sorted(need))

        self._fk_eye_chain = _ancestor_chain([self._idx_eye_l, self._idx_eye_r, self._idx_jaw])
        self._fk_full_hand_chain = _ancestor_chain([
            self._idx_eye_l, self._idx_eye_r, self._idx_jaw,
            self._idx_hand_l, self._idx_hand_r, self._idx_fing_l, self._idx_fing_r,
        ])

        # Precompute binary joint masks for masked upper-body overlays
        self._mask_call = np.array(
            [1.0 if jn in _UPPER_CALL_BONES else 0.0 for jn in self.target_joint_names],
            dtype=np.float32,
        )
        self._mask_eat = np.array(
            [1.0 if jn in _UPPER_EAT_BONES else 0.0 for jn in self.target_joint_names],
            dtype=np.float32,
        )
        self._mask_cg_wave = np.array(
            [1.0 if jn in _CG_WAVE_OVERLAY_BONES else 0.0 for jn in self.target_joint_names],
            dtype=np.float32,
        )

    def _compute_rate(self, clip_name: str, speed_3d: float) -> float:
        nom = _NOMINAL_SPEEDS.get(clip_name)
        if nom is None:
            return self.cadence_factor if clip_name in ("idle_quad_alert", "idle_perch_sit", "sleep_curl", "cg_idle", "cg_kneel_idle") else 1.0
        scaled_nom = nom * self.target_scale
        if speed_3d <= 1e-3:
            return 0.35 if clip_name == "crawl_low_petdoor" else 0.85
        raw_rate = (speed_3d / max(0.05, scaled_nom)) * self.cadence_factor
        return max(0.55, min(2.25, raw_rate))

    def _transition_to(self, next_clip: str, *, blend_s: float = 0.16, preserve_phase: bool = False) -> None:
        if next_clip == self.current_clip:
            return
        cur_data = self.library.get(self.current_clip)
        nxt_data = self.library.get(next_clip)
        if nxt_data is None:
            return
        self.prev_clip = self.current_clip
        self.prev_frame = self.current_frame
        self.prev_rate = self._last_rate
        self.blend_elapsed = 0.0
        self.blend_duration = max(0.04, float(blend_s))

        if preserve_phase and cur_data is not None and cur_data.max_frame > 0.0:
            u = (self.current_frame % cur_data.max_frame) / cur_data.max_frame
            self.current_frame = u * nxt_data.max_frame
        else:
            self.current_frame = 0.0
        self.current_clip = next_clip
        self.oneshot_done = False

    def trigger_overlay(self, clip_name: str) -> None:
        if clip_name not in self._remaps:
            return
        if self._overlay.active and self._overlay.clip_name == clip_name and not self._overlay.fade_out:
            return
        self._overlay = _OverlayState(clip_name=clip_name, frame=0.0, weight=0.0, active=True, fade_out=False)

    def _clear_overlay(self) -> None:
        if self._overlay.active:
            self._overlay.fade_out = True

    def step(
        self,
        *,
        target_clip: str,
        dt: float,
        speed_3d: float = 0.0,
        body_dyaw: float = 0.0,
        head_yaw: float = 0.0,
        head_pitch: float = 0.0,
        head_cock: float = 0.0,
        vergence_rad: float = 0.03,
        overlay_clip: Optional[str] = None,
        blend_s: float = 0.16,
        need_hands: bool = True,
    ) -> ComposedPose:
        dt = max(0.0, min(0.25, float(dt)))
        if target_clip not in self._remaps:
            fallback = "idle_quad_alert" if self.species == "marmoset" else "cg_idle"
            target_clip = fallback if fallback in self._remaps else next(iter(self._remaps.keys()))

        # Decide whether to transition (never prematurely restart an active one-shot!)
        if target_clip != self.current_clip:
            preserve = (self.current_clip in _LOCOMOTION_LOOPS) and (target_clip in _LOCOMOTION_LOOPS)
            t_blend = 0.08 if target_clip == "leap_hop" else (0.12 if target_clip in ("call_phee", "call_trill", "cg_wave_call") else blend_s)
            self._transition_to(target_clip, blend_s=t_blend, preserve_phase=preserve)

        # Advance primary playback clock (strictly frame-rate independent!)
        cur_data = self.library.clips[self.current_clip]
        rate = self._compute_rate(self.current_clip, speed_3d)
        self._last_rate = rate
        self.current_frame += dt * cur_data.fps * rate
        if cur_data.loop:
            if cur_data.max_frame > 0.0:
                self.current_frame %= cur_data.max_frame
            self.oneshot_done = False
        else:
            if self.current_frame >= cur_data.max_frame:
                self.current_frame = cur_data.max_frame
                self.oneshot_done = True

        # Sample primary pose (absolute joint-local rotations — ZERO double q_rest!)
        t_cur, q_cur = cur_data.sample(self.current_frame, self._remaps[self.current_clip])

        # Crossfade with previous clip using smooth Hermite curve
        if self.prev_clip is not None and self.prev_clip in self._remaps:
            self.blend_elapsed += dt
            prev_data = self.library.clips[self.prev_clip]
            self.prev_frame += dt * prev_data.fps * self.prev_rate
            if prev_data.loop and prev_data.max_frame > 0.0:
                self.prev_frame %= prev_data.max_frame
            elif not prev_data.loop:
                self.prev_frame = min(prev_data.max_frame, self.prev_frame)
            alpha = _smoothstep01(self.blend_elapsed / max(1e-4, self.blend_duration))
            if alpha >= 1.0 - 1e-4:
                self.prev_clip = None
            else:
                t_prev, q_prev = prev_data.sample(self.prev_frame, self._remaps[self.prev_clip])
                t_cur = (1.0 - alpha) * t_prev + alpha * t_cur
                q_cur = quat_slerp_batch(q_prev, q_cur, alpha)

        # Optional masked upper-body overlay (eat/call when perched, call during locomotion, wave during kneel/walk)
        active_overlay_name: Optional[str] = None
        active_overlay_frame: float = 0.0
        if overlay_clip is not None:
            self.trigger_overlay(overlay_clip)
        else:
            self._clear_overlay()

        if self._overlay.active and self._overlay.clip_name in self._remaps:
            ov_data = self.library.clips[self._overlay.clip_name]
            self._overlay.frame += dt * ov_data.fps
            if ov_data.loop and ov_data.max_frame > 0.0:
                self._overlay.frame %= ov_data.max_frame
            elif self._overlay.frame >= ov_data.max_frame:
                self._overlay.frame = ov_data.max_frame
                self._overlay.fade_out = True
            fade_step = dt / 0.12
            if self._overlay.fade_out:
                self._overlay.weight = max(0.0, self._overlay.weight - fade_step)
                if self._overlay.weight <= 1e-4:
                    self._overlay.active = False
            else:
                self._overlay.weight = min(1.0, self._overlay.weight + fade_step)

            if self._overlay.active and self._overlay.weight > 1e-4:
                active_overlay_name = self._overlay.clip_name
                active_overlay_frame = float(self._overlay.frame)
                _, q_ov = ov_data.sample(self._overlay.frame, self._remaps[self._overlay.clip_name])
                if self.species == "caregiver":
                    mask = self._mask_cg_wave
                elif self._overlay.clip_name == "forage_eat":
                    mask = self._mask_eat
                else:
                    mask = self._mask_call
                w_vec = mask * _smoothstep01(self._overlay.weight)
                ov_idx = np.flatnonzero(w_vec > 1e-4)
                if ov_idx.size > 0:
                    w_ov = _smoothstep01(self._overlay.weight)
                    q_cur[ov_idx] = quat_slerp_batch(q_cur[ov_idx], q_ov[ov_idx], float(w_ov))

        # Build exact target translations: own non-root lengths + scaled pelvis Z displacement ONLY (zero XY drift!)
        t_out = self.rest_t.copy()
        pelvis_dz = self.target_scale * (float(t_cur[0, 2]) - cur_data.ref_pelvis_z)
        t_out[0, 0] = self.rest_t[0, 0]
        t_out[0, 1] = self.rest_t[0, 1]
        t_out[0, 2] = self.rest_t[0, 2] + pelvis_dz

        q_out = quat_normalize_batch(q_cur)

        # Layer live head/neck gaze tracking gently over authored posture (muted during sleep!)
        if self.current_clip != "sleep_curl":
            hy = max(-0.75, min(0.75, float(head_yaw)))
            hp = max(-0.50, min(0.50, float(head_pitch)))
            hc = max(-0.22, min(0.22, float(head_cock)))
            if self.species == "marmoset":
                # Keep locomotion subtle so authored posture shines
                is_eating = self.current_clip == "forage_eat" or active_overlay_name == "forage_eat"
                gaze_scale = 0.55 if (is_eating or self.current_clip in ("drink_lap", "climb_vertical")) else 0.85
                hy *= gaze_scale
                hp *= gaze_scale
                hc *= 0.45 if self.current_clip in ("idle_quad_alert", "idle_perch_sit") else 0.0
            else:
                # Caregiver tracks pitch/yaw mildly
                hy *= 0.40
                hp *= 0.65
                hc = 0.0
            if self._idx_neck >= 0 and (abs(hy) > 1e-4 or abs(hp) > 1e-4 or abs(hc) > 1e-4):
                dq_n = quat_from_euler_xyz_np(0.35 * hp, 0.35 * hy, 0.35 * hc)
                q_out[self._idx_neck] = quat_mul_single(q_out[self._idx_neck], dq_n)
            if self._idx_head >= 0 and (abs(hy) > 1e-4 or abs(hp) > 1e-4 or abs(hc) > 1e-4):
                dq_h = quat_from_euler_xyz_np(0.65 * hp, 0.65 * hy, 0.65 * hc)
                q_out[self._idx_head] = quat_mul_single(q_out[self._idx_head], dq_h)

        # Subtle damped tail spring turn-counterbalance on top of authored tail (tail_04 flip compensated!)
        if self.species == "marmoset":
            k_stiff = 28.0
            c_damp = 8.0
            yaw_tgt_base = 0.0 if self.current_clip in ("climb_vertical", "sleep_curl") else max(-0.22, min(0.22, -0.75 * float(body_dyaw)))
            if dt > 0.0:
                sub = 2
                h = dt / sub
                for seg in range(7):
                    ti = self._tail_indices[seg]
                    if ti < 0:
                        continue
                    tgt_y = yaw_tgt_base * (0.95 - 0.08 * seg)
                    y = float(self._tail_yaw_spring[seg])
                    vy = float(self._tail_yaw_vel[seg])
                    for _ in range(sub):
                        vy += (k_stiff * (tgt_y - y) - c_damp * vy) * h
                        y = max(-0.35, min(0.35, y + vy * h))
                    self._tail_yaw_spring[seg] = y
                    self._tail_yaw_vel[seg] = vy
                    if abs(y) > 1e-4:
                        seg_sign = -1.0 if seg == 3 else 1.0  # tail_04 180-deg roll flip
                        q_out[ti] = quat_mul_single(q_out[ti], quat_from_axis_angle_np((0.0, 0.0, 1.0), seg_sign * y))

        # CRITICAL: Exclude eye_L & eye_R from clip blending completely — strictly live-driven LAST!
        v = max(0.0, min(0.45, float(vergence_rad)))
        if self._idx_eye_l >= 0:
            q_out[self._idx_eye_l] = quat_mul_single(self.rest_q[self._idx_eye_l], quat_from_axis_angle_np((0.0, 0.0, 1.0), -v))
        if self._idx_eye_r >= 0:
            q_out[self._idx_eye_r] = quat_mul_single(self.rest_q[self._idx_eye_r], quat_from_axis_angle_np((0.0, 0.0, 1.0), +v))

        q_out = quat_normalize_batch(q_out)
        fk_chain = self._fk_full_hand_chain if need_hands else self._fk_eye_chain
        wp, wr = compute_skeleton_fk(self.parent_indices, t_out, q_out, self.rest_s, needed_indices=fk_chain)

        # Forward axis of character-local eye bones (+Y in rest bind frame)
        def _eye_info(idx: int, fallback: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
            if idx < 0:
                return np.array(fallback, dtype=np.float32), np.array([0.0, 1.0, 0.0], dtype=np.float32)
            fwd = wr[idx] @ np.array([0.0, 1.0, 0.0], dtype=np.float32)
            fn = float(np.linalg.norm(fwd))
            fwd = fwd / fn if fn > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            return wp[idx].copy(), fwd.astype(np.float32)

        el_p, el_f = _eye_info(self._idx_eye_l, (-0.018, 0.22, 0.19))
        er_p, er_f = _eye_info(self._idx_eye_r, (0.018, 0.22, 0.19))

        if self._idx_hand_l >= 0 and self._idx_hand_r >= 0:
            mid_h = 0.5 * (wp[self._idx_hand_l] + wp[self._idx_hand_r])
            if self._idx_fing_l >= 0 and self._idx_fing_r >= 0:
                mid_f = 0.5 * (wp[self._idx_fing_l] + wp[self._idx_fing_r])
                grip = (0.5 * (mid_h + mid_f)).astype(np.float32)
            else:
                grip = mid_h.astype(np.float32)
        else:
            grip = np.array([0.0, 0.14 * self.target_scale, 0.18 * self.target_scale], dtype=np.float32)

        jaw_p = wp[self._idx_jaw].copy() if self._idx_jaw >= 0 else 0.5 * (el_p + er_p)

        return ComposedPose(
            clip_name=self.current_clip,
            frame=float(self.current_frame),
            overlay_clip=active_overlay_name,
            translations=t_out,
            rotations=q_out,
            scales=self.rest_s,
            eye_L_pos=el_p,
            eye_R_pos=er_p,
            eye_L_fwd=el_f,
            eye_R_fwd=er_f,
            grip_center=grip,
            jaw_pos=jaw_p,
            oneshot_done=self.oneshot_done,
            overlay_frame=active_overlay_frame,
        )


__all__ = [
    "DEFAULT_ANIM_DIR",
    "MARMOSET_REF_PELVIS_Z",
    "CAREGIVER_REF_PELVIS_Z",
    "ClipData",
    "ComposedPose",
    "SanctuaryAnimationLibrary",
    "CharacterAnimationController",
    "select_marmoset_clip",
    "select_caregiver_clip",
    "quat_normalize_batch",
    "quat_mul_batch",
    "quat_slerp_batch",
    "compute_skeleton_fk",
]
