# Holofield-Sanctuary · Astra Animation Library Handoff

**Date:** 2026-12-28  
**Target Repo:** `Vibin6up/Holofield-Sanctuary` (`main`, `v0.5.5`)  
**Purpose:** Author high-quality, anatomically believable Blender `4.2 LTS` animation clips for the **40-bone Marmoset (`Callithrix jacchus`)** rig (`Momo`, `Pip`, `Kiki`, `Luna`) and the **36-bone Human Caregiver** rig, exported as standalone in-place `UsdSkel.Animation` `.usdc` clips so our runtime can blend them cleanly under live Holofield brain control (gaze, stereo vergence, facial expressions, tail spring physics).

---

## 1. Repository Pointers (Single Source of Truth)

| File | Role |
| :--- | :--- |
| [`rigs/skeleton_schema.py`](../rigs/skeleton_schema.py) | **Single source of truth.** Exact `MARMOSET_BONES` (`40`) and `CAREGIVER_BONES` (`36`) names, hierarchy, and ROM limits. |
| [`docs/ASTRA_CHARACTER_HANDOFF.md`](./ASTRA_CHARACTER_HANDOFF.md) | Companion character mesh & rigging spec (proportions, coordinate conventions, expression blendshapes). |
| `assets/generated/` *(gitignored)* | Hero rigs (`marmoset_momo.usdc`, `marmoset_pip.usdc`, `marmoset_kiki.usdc`, `marmoset_luna.usdc`, `caregiver.usdc`). |
| `assets/cache/hero-work/` *(gitignored)* | Astra's existing Blender hero working files & source `.blend` rigs. |

**Hands-Off Rule:** Do **not** modify runtime files (`sanctuary/`, `scripts/run_sanctuary_*.py`, `tests/`). Export animations strictly into `assets/generated/animations/`.

---

## 2. Technical Export Contract (Must Match 1-to-1)

1. **Frame Rate:** **30 FPS** exact (`timeCodesPerSecond = 30`).
2. **Coordinate Space:** Blender **Z-up**, meters, character facing **`+Y`**, `+X` = character right, planted feet/paws resting on **`Z = 0.0`**.
3. **In-Place Root Motion:** **Zero forward/lateral XY translation** on `pelvis` (keep XY centered on `0, 0`). Only subtle vertical Z bob/crouch is allowed — world locomotion, collision, and jumping arcs are driven by the Sanctuary runtime physics.
4. **Canonical Bone Names Only:** Must match `rigs/skeleton_schema.py` exactly (`40` bones for Marmoset, `36` bones for Caregiver). Do **not** rename, drop, or add deform bones.
5. **What NOT to Bake (Left Live-Driven by Brains):**
   - Do **NOT** bake `eye_L` / `eye_R` rotations (live stereo vergence + saccades).
   - Do **NOT** bake `expr_happy`, `expr_sad`, `expr_scared`, `expr_mad`, or `expr_loving` blendshapes (live neuromodulator expression blending).
   - Keep `neck` and `head` **neutral or very subtle** on locomotion clips so live gaze tracking layers cleanly on top.
6. **Clean Looping:** For every clip marked **`loop: true`**, frame `0` and frame `N - 1` must match smoothly in position, velocity, and tangent.
7. **Output Layout:**
   - `assets/generated/animations/marmoset/<clip_name>.usdc`
   - `assets/generated/animations/caregiver/<clip_name>.usdc`
   - `assets/generated/animations/manifest.json` — JSON listing every exported clip:
     ```json
     {
       "fps": 30,
       "clips": [
         {
           "name": "walk_quad",
           "species": "marmoset",
           "file": "marmoset/walk_quad.usdc",
           "frame_count": 24,
           "loop": true
         }
       ]
     }
     ```
   - Each `.usdc` must contain a valid `UsdSkel.Animation` prim with `joints`, `translations`, `rotations` (unit quaternions), and `scales` time-sampled at 30 FPS.

---

## 3. Marmoset Animation List (`40`-Bone *Callithrix jacchus*)

| # | Clip Name | Frames @ 30 FPS | Loop | Anatomical & Motion Notes |
| :- | :--- | :-: | :-: | :--- |
| 1 | `idle_quad_alert` | 90 | Yes | Relaxed horizontal quadrupedal stance, subtle breathing, slight weight shift & occasional curious head-cock. |
| 2 | `idle_perch_sit` | 90 | Yes | Haunch-seated alert perch (window ledge, stump, branches); tail hanging & swaying gently for balance. |
| 3 | `walk_quad` | 24 | Yes | **Diagonal-sequence quadrupedal walk (`LH → RF → RH → LF`)**, clear hip/shoulder articulation, knee/elbow lift, smooth S-curve non-prehensile tail balance. |
| 4 | `run_bound` | 16 | Yes | Fast primate half-bound / gallop with visible sagittal spine flexion-extension and counterbalance tail pump. |
| 5 | `crawl_low_petdoor` | 24 | Yes | Belly-low sneak/crawl with forepaws reaching forward alternately to push through the cabin pet flap or dense bushes. |
| 6 | `climb_vertical` | 24 | Yes | Steep/vertical trunk & ramp claw-cling climb; elbows & knees splayed wide, tail pressed straight as a stabilizing prop. |
| 7 | `leap_hop` | 20 | No | Crouch anticipation → stretched mid-air spring → forepaw-first cushioned landing (for stepping stones, stumps, perches). |
| 8 | `forage_eat` | 45 | Yes | Seated on haunches, raising both hands cleanly to snout, nibbling/chewing jaw motion with subtle head bob. |
| 9 | `drink_lap` | 40 | Yes | Low quadrupedal lean over stream bank, lapping jaw motion with one quick mid-clip alert head-lift glance. |
| 10 | `groom_give` | 45 | Yes | Seated upright-crouched, alternating delicate finger-combing/parting fur motions in front of chest. |
| 11 | `groom_receive` | 45 | Yes | Relaxed seated/reclined posture leaning slightly sideways, ears softly tucked. |
| 12 | `call_phee` | 36 | No | Tall alert posture, chin lifted, ear tufts flared wide, jaw opening smoothly for a long isolation call. |
| 13 | `call_trill` | 24 | No | Friendly close-range chirp/trill with quick subtle jaw flutter and relaxed curiosity. |
| 14 | `sleep_curl` | 90 | Yes | Tightly curled ball for the hearth basket/rug, head tucked near paws, tail wrapped around body, slow steady breathing. |

> Note: Keep marmoset tail motion natural and **non-prehensile** (common marmosets balance and prop with their tail; they do not wrap/hang by it like spider monkeys).

---

## 4. Caregiver Animation List (`36`-Bone Human Avatar — Optional Bonus)

| # | Clip Name | Frames @ 30 FPS | Loop | Motion Notes |
| :- | :--- | :-: | :-: | :--- |
| 1 | `cg_idle` | 90 | Yes | Natural relaxed standing breath & slight weight shift. |
| 2 | `cg_walk` | 30 | Yes | Natural gentle walk cycle (in-place, relaxed arm swing). |
| 3 | `cg_kneel_idle` | 60 | Yes | Kneeling down at marmoset eye level with an open, welcoming posture. |
| 4 | `cg_wave_call` | 45 | No | Friendly hand wave / beckoning gesture toward the troop. |

---

## 5. Verification Before Handoff Back

Run both checks inside `/home/superman66c/Desktop/6upLabs/Building/Holofield-Sanctuary`:

```bash
.venv-sanctuary/bin/python - <<'PY'
import json, math
from pathlib import Path
from pxr import Usd, UsdSkel
from rigs.skeleton_schema import MARMOSET_BONES, CAREGIVER_BONES

anim_root = Path("assets/generated/animations")
manifest = json.loads((anim_root / "manifest.json").read_text())
expected = {
    "marmoset": {b.name for b in MARMOSET_BONES},
    "caregiver": {b.name for b in CAREGIVER_BONES},
}
for clip in manifest["clips"]:
    p = anim_root / clip["file"]
    assert p.exists(), f"Missing {p}"
    st = Usd.Stage.Open(str(p))
    anims = [x for x in st.Traverse() if x.IsA(UsdSkel.Animation)]
    assert anims, f"No UsdSkel.Animation in {p}"
    a = UsdSkel.Animation(anims[0])
    jnames = {j.split("/")[-1] for j in (a.GetJointsAttr().Get() or [])}
    missing = expected[clip["species"]] - jnames
    assert not missing, f"{clip['name']} missing bones: {missing}"
    times = a.GetRotationsAttr().GetTimeSamples()
    assert len(times) >= 2, f"{clip['name']} has no rotation keyframes"
    rots = list(a.GetRotationsAttr().Get(times[0]))
    for q in rots:
        mag = math.sqrt(q.GetReal() ** 2 + sum(c * c for c in q.GetImaginary()))
        assert abs(mag - 1.0) < 1e-3, f"Non-unit quaternion in {clip['name']}"
print(f"OK: verified {len(manifest['clips'])} animation clips")
PY

.venv-sanctuary/bin/pytest tests/ -v
```

Report back which clips were exported, any bone-axis notes, and preview renders/turntables if helpful.
