# Holofield-Sanctuary

**Hyperrealistic OpenUSD / NVIDIA Isaac Sim 6.3 3D habitat, full 5-channel CC0/MIT-0/Public Domain PBR asset pipeline, and canonical 40-bone articulated marmoset + 36-bone caregiver rigs — streaming lossless stereo vision and physics state over `SanctuaryTransport` to [`Vibin6up/Holofield`](https://github.com/Vibin6up/Holofield) brains.**

> **Status: `v0.4.0` — Wave A Photorealism Overhaul Complete** (hardware-instanced split CC0 flora/rocks/fruits with cabin exclusion, organic root-buttressed spline trees with seamless bark-to-moss blend & `Bark007` secondary forks, rolling outer woodland horizon + 32 instanced perimeter trees + RTX distance fog, baked `2K` multi-zone terrain composite with contact AO, terrain-following slatted fence, full cabin millwork (raised porch, posts, rafter tails, fascia, ridge cap, ceiling/collar ties, foundation plinth, honey-pine interior walls, timber mantel, soot firebrick, clear glass, mounted lantern), feathered RGBA flame cards + night hearth-bounce GI, real Lagarde rain wetness via `UsdUVTexture.scale` + `clearcoat`, continuous circadian sun/moon arc + `dikhololo_night_2k.hdr` + upper-hemisphere NASA 4K `StarDome`, and Warp rain-streak quads / fluttering snow; **`22.03 FPS` / `3,682 MiB` VRAM / `22/22` tests passing**).

---

## Architecture: Brain ≠ World

`Holofield-Sanctuary` separates the 3D physical world, assets, and articulated bodies from the neural architecture in [`Vibin6up/Holofield`](https://github.com/Vibin6up/Holofield):

- **`Vibin6up/Holofield`** — `SU(2)`/`S²`/`H³` spinor ganglia, `Holons`/`MoRAM`, recursive `GHRR` language, `HomeostaticDrives`, `SM_86` CUDA kernels, Lean 4 proofs, and `SanctuaryTransport` client.
- **`Vibin6up/Holofield-Sanctuary`** (this repo) — `assets/manifest.yaml` + fetcher, canonical 40-bone marmoset & 36-bone caregiver Blender rigging pipeline (hot-swappable with Astra hero meshes), OpenUSD Isaac Sim `6.3` indoor/outdoor cabin & weather scene (Stage S3 / S4.5), primate CPG+IK controller (Stage S4), and dual-GPU direct-LAN TCP streaming (Stage S5).

Both communicate strictly over `SanctuaryTransport` (local double-buffered `/dev/shm` or `TCP_NODELAY`), with **lossless RGB stereo eye frames** (`64×64` `sinh`-foveated).

---

## Roadmap

- [x] **Stage S1** (in `Holofield` `v3.2.0`): `SanctuaryTransport` protocol, `64×64` stereo vision burn, extended thermal/wetness/pain/circadian `HomeostaticDrives`, 4-marmoset troop (`Momo, Pip, Kiki, Luna`).
- [x] **Stage S2** (`v0.1.0`, this repo): Isolated `uv` + Python `3.11` toolchain, portable Blender `4.2 LTS`, `CC0`/`MIT-0`/`Public Domain` asset fetcher, canonical 40-bone marmoset rig (`4` coat variants) + 36-bone caregiver rig exporting synchronized `.usdc` (`UsdSkel`), `.glb`, and MJCF `.xml`.
- [x] **Stage S3** (`v0.2.0`, this repo): **NVIDIA Isaac Sim `6.3.0.0`** OpenUSD `15m × 15m` Sanctuary (cabin + hinged `RevoluteJoint` pet-flap door + permanent warm hearth + 3 climbable mossy trees with `Capsule` colliders + 3 bushes + 9 rigid-body fruits + water stream + 15-min sun/moon/stars circadian sky + GPU Warp roof-occluded rain/snow & Lagarde wetness + single-pass `render_product_tiled` `8×64×64` stereo eyes + `UsdSkel` expression hook `apply_expression_weights()`).
- [x] **Stage S4** (`v0.3.0`, this repo): Hierarchical Primate Diagonal-Sequence CPG + Analytical 2-Bone IK + Metric Stereo Eye-Vergence + 7-Bone Tail Spring-Damper + Live `UsdSkel.Animation` (`q_final = q_rest * q_delta`) + thread-safe `TCP_NODELAY` closed-loop server running **4 trained `Holofield` `EmbodiedMarmoset3D` brains** (`64×64` lossless RGB, zero symbolic coordinates).
- [x] **Stage S4.5 / Wave A** (`v0.3.1`–`v0.4.0`, this repo): Full **5-channel PBR**, **`33/33` CC0/PD assets**, split & hardware-instanced flora/boulders/fruits (`+850k` dup tris eliminated, zero grass clipping), organic spline trees with root flares & seamless `bark_moss` blend, gouged bark scars with dripping amber gum, outer woodland terrain berm + 32 instanced perimeter trees + RTX fog, terrain-following horizontal slatted fence, cabin architectural shell (fascia/rafter tails/ridge/ceiling/collar ties/plinth/raised porch/posts), honey-pine interior walls, soot firebrick + timber mantel + chimney cap, feathered RGBA flame cards (`doNotCastShadows=True`), mounted `PorchLantern` with iron bracket & candle core, real Lagarde rain wetness (`UsdUVTexture.scale` + `clearcoat`), continuous circadian sun/moon arc + `dikhololo_night_2k.hdr` + upper-hemisphere NASA 4K `StarDome`, night hearth-bounce GI, persistent Warp GPU precipitation with rain-streak quads & fluttering snow, and **~100° wide-FOV stereo primate eyes**.
- [ ] **Stage S5**: Dual-3090 offload over direct-LAN TCP + live Phase 4 Audio/Voice.

---

## Quickstart (Stage S2)

```bash
# 1. Create isolated Python 3.11 environment
uv venv --python 3.11 .venv-sanctuary
uv pip install --python .venv-sanctuary/bin/python -e ".[dev]"

# 2. Fetch curated CC0 / MIT-0 / Public Domain sanctuary assets
.venv-sanctuary/bin/python scripts/fetch_sanctuary_assets.py --max-res 2k

# 3. Build canonical 40-bone marmosets (Momo, Pip, Kiki, Luna) & 36-bone caregiver
blender --background --python scripts/build_marmoset_rig.py -- --out-dir assets/generated
blender --background --python scripts/build_caregiver_rig.py -- --out-dir assets/generated

# 4. Run Stage S2 + S3 + S4 verification gates (22/22 PASS)
.venv-sanctuary/bin/pytest tests/ -v

# 5. Build OpenUSD 15m x 15m Sanctuary & render Isaac Sim 6.3 RTX snapshots
blender --background --python scripts/convert_assets_to_usd.py
PYTHONPATH=. .venv-sanctuary/bin/python sanctuary/scene_builder.py --out assets/generated/sanctuary_world.usdc
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
LD_LIBRARY_PATH="$HOME/.local/opt/blender-4.2.23-linux-x64/lib/mesa" \
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
.venv-isaac/bin/python scripts/run_sanctuary_s3.py --snapshot-dir assets/generated/s3_renders
```

### Verified Wave A RTX 3090 Benchmark (`v0.4.0`, `Isaac Sim 6.3.0.0`, Driver `620.73.04`, CUDA `13`)
- **Single-pass `render_product_tiled`:** `8` stereo `64×64` wide-FOV (`~100°`) eyes + `1280×720` Visitor RTX + `960×540` Cabin Interior RTX (day & night) + PhysX 5 + GPU Warp `cuda:0`
- **Wave A Full Overhaul:** `33/33` CC0/PD assets, `1.71 s` warm boot, **`22.03 FPS`** steady-state, **`3,682 MiB` / `24,576 MiB`** VRAM (`>20 GiB` headroom), day interior mean **`41.16`**, sunset rain **`57.24`**, night hearth **`15.70`**

### Verified Stage S4 Closed-Loop 4-Brain Benchmark (`v0.3.1`, `Isaac Sim 6.3.0.0` ↔ `Holofield` CUDA)
- **Closed-Loop Speed:** **`28.86 FPS`** (`34.65 ms` server / **`35.0 ms`** full `TCP_NODELAY` round-trip) | **Combined VRAM:** **`3,899 MiB` / `24,576 MiB`** (`11.1 MiB` peak Torch VRAM for 4 brains)
- **60-Tick Rollout:** Total distance **`5.6125 m`**, peak joint articulation **`47.3°`**, **`3` fruits harvested** (`Momo: 1.06 m / 1 fruit`, `Pip: 1.36 m / 1 fruit`, `Kiki: 1.45 m / 1 fruit`, `Luna: 1.75 m` inside cabin near hearth)
- **Verification:** **`22/22` pytest gates passing** in `0.50 s`

```bash
# 6. Run live 60-tick closed-loop 4-brain rollout (Isaac Sim 6.3 server <-> Holofield client)
python3 scripts/run_sanctuary_s4_closed_loop.py --ticks 60 --snapshot-dir assets/generated/s4_renders
```

### Hot-Swapping Hero Meshes (Astra / Blender)

`scripts/build_marmoset_rig.py --swap-mesh path/to/hero_marmoset.glb` binds an external static mesh onto the exact same 40-bone canonical deform skeleton and exports synchronized `.glb`, `.usdc`, and `.xml`.

---

## Asset License Policy

No downloaded textures, `.usdc`/`.glb`/`.blend` hero binaries, or third-party proprietary packs are committed to git. `scripts/fetch_sanctuary_assets.py` enforces a hard allowlist (`ALLOWED_LICENSES = {"CC0", "MIT-0", "Public Domain"}`). See [`NOTICE`](NOTICE) for full attributions and exclusions.

## License

Apache License, Version 2.0 (`Copyright 2026 Vibin6up`). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
