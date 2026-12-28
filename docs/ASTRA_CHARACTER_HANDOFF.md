# Holofield-Sanctuary · Astra Character Modeling & Rigging Handoff

**Date:** 2026-12-28  
**Target Repo:** `Vibin6up/Holofield-Sanctuary` (`main`, `v0.1.0` Stage S2 complete)  
**Purpose:** Upgrade the starter procedural **4-marmoset troop (`Momo`, `Pip`, `Kiki`, `Luna`)** and **Human Caregiver** meshes into high-quality, anatomically believable, smoothly rigged 3D characters that drop straight into the existing Stage S2 pipeline and pass all `14/14` automated `.glb` + `.usdc` (`UsdSkel`) + MJCF `.xml` gates.

---

## 1. Repository Pointers (Single Source of Truth)

| File | Role |
| :--- | :--- |
| [`rigs/skeleton_schema.py`](../rigs/skeleton_schema.py) | **Single source of truth.** Defines exact **`MARMOSET_BONES` (40)**, **`CAREGIVER_BONES` (36)**, **`TROOP_VARIANTS`** (`momo`, `pip`, `kiki`, `luna`), joint ROM/PD params, and `export_mjcf_xml()`. |
| [`scripts/build_marmoset_rig.py`](../scripts/build_marmoset_rig.py) | Headless Blender `4.2 LTS` builder & `--swap-mesh` hot-swap hook exporting `marmoset_<name>.glb`, `marmoset_<name>.usdc`, `marmoset_canonical.xml`, and `preview_troop.png`. |
| [`scripts/build_caregiver_rig.py`](../scripts/build_caregiver_rig.py) | Headless Blender `4.2 LTS` builder exporting `caregiver.glb`, `caregiver.usdc`, `caregiver.xml`, and `preview_caregiver.png`. |
| [`tests/test_stage_s2_rigs_and_assets.py`](../tests/test_stage_s2_rigs_and_assets.py) | Automated Stage S2 gate suite (`14/14` tests) verifying schema trees, `.glb` skin/eye/weight limits, `.usdc` `UsdSkel` bindings, MJCF bodies/sites, and asset licenses. |
| `assets/generated/` *(gitignored)* | Output folder for exported `.glb`, `.usdc`, `.xml`, and preview `.png` files. |

**Local Toolchain:**
- **Blender:** `blender` (`4.2.23 LTS` portable, installed user-locally in `~/.local/bin/blender`, no `sudo`).
- **Python Environment:** `.venv-sanctuary/bin/python` (CPython `3.11`, includes `usd-core`, `trimesh`, `pillow`, `numpy`, `pyyaml`, `pytest`).

---

## 2. Canonical Skeleton Contract (Zero Drift)

Do **not** rename, drop, or add deform bones without updating both `rigs/skeleton_schema.py` and the tests — every `.glb`, `.usdc`, and `.xml` export must match these exact names 1-to-1.

- **Coordinate Space (Authoring in Blender):** Z-up, meters, character facing **`+Y`**, `+X` = character right, soles resting cleanly at **`Z = 0.0`**.
- **Export Space:** glTF `.glb` exported with `export_yup=True` (`export_skins=True`, `export_def_bones=True`); OpenUSD `.usdc` exported with `export_armatures=True`, `only_deform_bones=True`, `generate_preview_surface=True`.

### A. Common Marmoset (`Callithrix jacchus`) — Exact **40** Deform Bones

Anatomical proportions validated against `PrimatoModelling/marmo3Dpose` (`Apache-2.0`): `~0.24 m` crown-to-rump upright + `~0.34 m` banded tail (`~0.58 m` total) at `scale = 1.00`.

| Group (Count) | Exact Bone Names & Hierarchy | Notes |
| :--- | :--- | :--- |
| **Root & Spine (4)** | `pelvis` *(root)* → `spine_01` → `spine_02` → `chest` | Free-joint root at `(0, 0, 0.145)` |
| **Neck & Head (2)** | `chest` → `neck` → `head` | Eyes clearly above snout & mouth (`eye Z = 0.376`, `jaw Z = 0.348`) |
| **Face, Gaze & Ear Tufts (7)** | `head` → `eye_L`, `eye_R`, `jaw`, `ear_L` → `tuft_L`, `ear_R` → `tuft_R` | `eye_L` at `(-0.018, 0.068, 0.376)`, `eye_R` at `(0.018, 0.068, 0.376)`, `r = 0.0095` |
| **Left Arm (6)** | `chest` → `clavicle_L` → `upperarm_L` → `forearm_L` → `hand_L` → `thumb_L`, `fingers_L` | Opposable thumb + grasping fingers |
| **Right Arm (6)** | `chest` → `clavicle_R` → `upperarm_R` → `forearm_R` → `hand_R` → `thumb_R`, `fingers_R` | Opposable thumb + grasping fingers |
| **Left Leg (4)** | `pelvis` → `thigh_L` → `shin_L` → `foot_L` → `toes_L` | Foot rests on `Z = 0.0` |
| **Right Leg (4)** | `pelvis` → `thigh_R` → `shin_R` → `foot_R` → `toes_R` | Foot rests on `Z = 0.0` |
| **Banded Tail (7)** | `pelvis` → `tail_01` → `tail_02` → `tail_03` → `tail_04` → `tail_05` → `tail_06` → `tail_07` | Trails along `-Y` (`~0.34 m`, spring-damper balance chain) |

### B. Human Caregiver — Exact **36** Deform Bones

Standing upright (`~1.72 m` tall) facing `+Y`, soles at `Z = 0.0`.

| Group (Count) | Exact Bone Names & Hierarchy | Notes |
| :--- | :--- | :--- |
| **Spine & Head (10)** | `pelvis` *(root)* → `spine_01` → `spine_02` → `chest` → `upper_chest` → `neck` → `head` → `eye_L`, `eye_R`, `jaw` | `eye_L` at `(-0.034, 0.104, 1.662)`, `eye_R` at `(0.034, 0.104, 1.662)`, `r = 0.0145` |
| **Left Arm & Pointing Hand (9)** | `upper_chest` → `clavicle_L` → `upperarm_L` → `forearm_L` → `hand_L` → (`thumb_L` → `thumb_tip_L`, `index_L` → `index_tip_L`, `fingers_L`) | Articulated index + thumb for teaching gestures |
| **Right Arm & Pointing Hand (9)** | `upper_chest` → `clavicle_R` → `upperarm_R` → `forearm_R` → `hand_R` → (`thumb_R` → `thumb_tip_R`, `index_R` → `index_tip_R`, `fingers_R`) | Articulated index + thumb for teaching gestures |
| **Left Leg (4)** | `pelvis` → `thigh_L` → `shin_L` → `foot_L` → `toes_L` | Soles at `Z = 0.0` |
| **Right Leg (4)** | `pelvis` → `thigh_R` → `shin_R` → `foot_R` → `toes_R` | Soles at `Z = 0.0` |

*Optional Caregiver Base:* You may use **MPFB2 / MakeHuman** outputs (`CC0 1.0`, unrestricted) remapped strictly to the `36` bone names above, or author a clean-room sculpted humanoid mesh.

---

## 3. Mesh, Topology, Skinning & Material Spec

### Topology & Polycount
- **Marmosets:** **`8,000 – 15,000` triangles** per character (smooth quad-dominant silhouette with proper continuous shoulders, hips, neck, rounded snout, sculpted brow ridge, recessed eye sockets, expressive puffy ear tufts, slender grasping hands/feet with tiny claws, and smooth tapered tail). Add clean deformation edge loops around elbows, knees, shoulders, hips, wrists, ankles, neck, and each tail segment.
- **Human Caregiver:** **`12,000 – 25,000` triangles** (natural relaxed anatomy, realistic clothing folds/collar/boots, clean hands with separate thumb & index finger for pointing).
- **Avoid primitive segmented seams:** The current starter rigs are composed of overlapping spheres/capsules. Upgrade them to continuous, organic watertight surfaces (subdivision/remesh + smooth normals + baked normal/roughness/AO maps).

### Mandatory Separate Eye & First-Person Meshes
- **Eyes (`eye_L_mesh`, `eye_R_mesh`):** MUST be separate UV-mapped glossy sphere meshes (roughness `~0.04–0.08`, `Coat Weight = 1.0`) seated cleanly in sculpted eye sockets so they **never** sink inside the face mask or clip during rotation.
  - Orient UV front pole toward **`+Y`** (`u=0.5, v=0.5`) with high-contrast off-white sclera, colored iris with dark limbal ring, and crisp dark pupil so gaze direction stays unmistakably readable in **`64×64` stereo retina frames**.
  - Weight `100%` of `eye_L_mesh` vertices to `eye_L` and `100%` of `eye_R_mesh` vertices to `eye_R`.
- **Caregiver First-Person Hiding:** Keep `head_mesh`, `eye_L_mesh`, and `eye_R_mesh` separate from the body/hands mesh and set custom Blender object property **`firstPersonHidden = True`** so Visitor mode hides only the user's own head while marmosets see the full head & eye gaze.

### Skinning Rules (Critical for `UsdSkel` + glTF + Isaac Sim 5.1)
1. **Zero rigid bone parenting.** Parent all meshes directly to the armature object (`parent_type = "OBJECT"`) using an `Armature` modifier + vertex groups — never `parent_type = "BONE"`.
2. **Deform bones only.** Zero `MCH-*`, `ORG-*`, or `WGT-*` helper bones in the exported armature.
3. **Max 4 bone influences per vertex.** Enforce `vertex_group_limit_total(limit=4)` and `vertex_group_normalize_all()` so glTF emits `JOINTS_0` / `WEIGHTS_0` only (no `JOINTS_1`).
4. **Apply all transforms** (`location`, `rotation`, `scale`) so meshes and armature share the world origin cleanly in `UsdSkel`.
5. **Preserve rest-pose joint alignment** with `rigs/skeleton_schema.py` (exact `head`/`tail` positions scaled by `variant.scale`). Slight natural tweaks to proportions must be reflected in `rigs/skeleton_schema.py` AND re-validated via `pytest`.

### PBR Materials & Troop Coat Differentiation (`Momo`, `Pip`, `Kiki`, `Luna`)
Use **Principled BSDF** with packed PNG textures (albedo `sRGB`, roughness/normal/AO `Non-Color`, `1K–2K` per character — keeps all 4 marmosets + caregiver well under `~200 MB` VRAM). Target organic **grizzled agouti fur** via high-frequency directional fur/normal/roughness + subtle sheen (`Sheen Weight`), **never** periodic grid/plaid patterns.

Keep all 4 marmosets immediately distinguishable even at `64×64` resolution:

| Variant | Display | Scale | Body Fur & Belly | Ear Tufts & Blaze | Banded Tail | Iris |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| `momo` | **Momo** | `1.00` | Warm grizzled rufous-ochre + soft tan belly | Fluffy snow-white tufts + white forehead blaze | Rich dark espresso / warm ochre rings | Amber |
| `pip` | **Pip** | `0.98` | Cool silver-taupe / ash-grey + pale silver belly | Cream-white tufts + pale blaze | Charcoal / light ash rings | Hazel-olive |
| `kiki` | **Kiki** | `0.96` | Golden-buff crown/shoulders + warm cream belly | Warm ivory tufts + blaze | Near-black / golden-buff rings | Bright chestnut |
| `luna` | **Luna** | `0.92` | Cinnamon-sable back + soft fawn belly *(slightly juvenile)* | Soft ivory cheeks/tufts + blaze | Deep cocoa / muted tan rings | Dark amber |

- **Human Caregiver:** Warm natural skin, dark-brown hair, muted forest-green sanctuary field shirt, charcoal trousers, worn leather boots — high visual contrast against the wooden cabin, hearth glow, and marmosets.

### License Rule (Strict)
All authored meshes, sculpts, textures, and procedural scripts MUST be **100% clean-room original** (`Apache-2.0` / `CC0`) or derived strictly from **`CC0 1.0`** sources (e.g., MPFB2 outputs). **Do NOT** use Mixamo, Ready Player Me, Adobe/Fab/Megascans Standard assets, `SMAL`/`Animal3D`, or any `CC BY-NC*` / ShareAlike assets.

---

## 4. Delivery & Automated Verification Gates

Deliver your upgrade cleanly as **reproducible Blender `4.2` Python build scripts** (updated `scripts/build_marmoset_rig.py` / `scripts/build_caregiver_rig.py` or a new generator invoked by them) — **do not commit binary `.glb`, `.usdc`, `.blend`, or `.png` files** (keep `assets/generated/` gitignored).

Run and verify locally:

```bash
# 1. Build all 4 marmoset variants + MJCF + preview render
blender --background --python scripts/build_marmoset_rig.py -- --out-dir assets/generated

# 2. Build Human Caregiver + MJCF + preview render
blender --background --python scripts/build_caregiver_rig.py -- --out-dir assets/generated

# 3. Run all 14 Stage S2 verification gates (must be 14/14 PASS)
.venv-sanctuary/bin/pytest -v
```

**Visual Check (Required before reporting done):**
- Inspect `assets/generated/preview_troop.png` and `assets/generated/preview_caregiver.png` from front 3/4 view AND verify in a quick posed test frame (e.g., bending elbows, knees, head pitch, jaw open, tail curl, eyes verged inward) that:
  1. Eyes sit cleanly forward inside sockets with crisp sclera/iris/pupil — zero clipping or burying.
  2. Iconic white/cream ear tufts, forehead blaze, and alternating banded tail read clearly for all 4 marmosets.
  3. Zero exploded vertices, hard capsule seams, or flipped normals under limb bending.
  4. All 4 troop coats are unmistakably distinct at a glance.

---

## 5. Hard Guardrails

- Work **only** inside `Holofield-Sanctuary` (do **not** touch `Holofield`, live Observatory portals, `Solis`, `Seppia`, `Strata`, `Hermes`, GPU power caps, or `systemd` timers).
- Do **not** install global system packages or use `sudo` — use existing `blender` (`4.2.23 LTS`) and `.venv-sanctuary`.
- Do **not** commit downloaded/generated binaries or private host metadata (IPs, usernames, secrets); run a staged-diff privacy check before committing.
- Report exact triangle counts per mesh, texture sizes, `pytest -v` output (`14/14`), and preview render paths when done.

---

## 6. Ready-to-Paste Start Prompt for Astra

```text
Read `docs/ASTRA_CHARACTER_HANDOFF.md` and `rigs/skeleton_schema.py` in `Holofield-Sanctuary` and upgrade the starter procedural meshes into high-quality, organic, cleanly textured and smoothly skinned 3D characters:
1. All 4 Common Marmosets (`Momo`, `Pip`, `Kiki`, `Luna`) matching the exact 40-bone canonical skeleton (`8k–15k` tris each, separate glossy `eye_L_mesh`/`eye_R_mesh` with `+Y` iris UVs, organic fur/normal/roughness PBR, iconic fluffy ear tufts, forehead blaze, and 7-segment banded tail).
2. The Human Caregiver matching the exact 36-bone canonical skeleton (`12k–25k` tris, relaxed sanctuary attire, articulated thumb+index pointing hands, separate `firstPersonHidden=True` head & eyes).

Use the local `blender` (4.2.23 LTS) and `.venv-sanctuary` Python 3.11 environment. Keep all scripts clean-room Apache-2.0 / CC0 (zero binaries committed to git). Do not touch `Holofield` or any live services. Export `.glb`, `.usdc` (`UsdSkel`), `.xml` (MJCF), render front 3/4 + posed-articulation previews (visually inspect them!), and verify `.venv-sanctuary/bin/pytest -v` passes 14/14.
```
