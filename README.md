# Holofield-Sanctuary

**Hyperrealistic OpenUSD / NVIDIA Isaac Sim 5.1 3D habitat, CC0/MIT-0/Public Domain 4K PBR asset pipeline, and canonical 40-bone articulated marmoset + 36-bone caregiver rigs — streaming lossless stereo vision and physics state over `SanctuaryTransport` to [`Vibin6up/Holofield`](https://github.com/Vibin6up/Holofield) brains.**

> **Status: `v0.1.0` — Stage S2 Complete** (isolated Python `3.11` + `uv` + portable Blender `4.2 LTS`, verified `CC0`/`MIT-0`/`Public Domain` asset fetcher, synchronized `.usdc` (`UsdSkel`) + `.glb` + MJCF `.xml` canonical rigs for **Momo, Pip, Kiki, Luna**, and the **Human Caregiver**).

---

## Architecture: Brain ≠ World

`Holofield-Sanctuary` separates the 3D physical world, assets, and articulated bodies from the neural architecture in [`Vibin6up/Holofield`](https://github.com/Vibin6up/Holofield):

- **`Vibin6up/Holofield`** — `SU(2)`/`S²`/`H³` spinor ganglia, `Holons`/`MoRAM`, recursive `GHRR` language, `HomeostaticDrives`, `SM_86` CUDA kernels, Lean 4 proofs, and `SanctuaryTransport` client.
- **`Vibin6up/Holofield-Sanctuary`** (this repo) — `assets/manifest.yaml` + fetcher, canonical 40-bone marmoset & 36-bone caregiver Blender rigging pipeline (hot-swappable with Astra hero meshes), OpenUSD Isaac Sim 5.1 indoor/outdoor cabin & weather scene (Stage S3), primate CPG+IK controller (Stage S4), and dual-GPU direct-LAN TCP streaming (Stage S5).

Both communicate strictly over `SanctuaryTransport` (local double-buffered `/dev/shm` or `TCP_NODELAY`), with **lossless RGB stereo eye frames** (`64×64` `sinh`-foveated).

---

## Roadmap

- [x] **Stage S1** (in `Holofield` `v3.2.0`): `SanctuaryTransport` protocol, `64×64` stereo vision burn, extended thermal/wetness/pain/circadian `HomeostaticDrives`, 4-marmoset troop (`Momo, Pip, Kiki, Luna`).
- [x] **Stage S2** (`v0.1.0`, this repo): Isolated `uv` + Python `3.11` toolchain, portable Blender `4.2 LTS`, `CC0`/`MIT-0`/`Public Domain` asset fetcher, canonical 40-bone marmoset rig (`4` coat variants) + 36-bone caregiver rig exporting synchronized `.usdc` (`UsdSkel`), `.glb`, and MJCF `.xml`.
- [ ] **Stage S3**: NVIDIA Isaac Sim 5.1 OpenUSD `15m × 15m` Sanctuary (cabin + hinged pet-flap door + permanent warm hearth + climbable mossy trees + regrowing fruit bushes + natural stream + 15-min sun/moon/stars circadian sky + roof-occluded rain/snow + Lagarde wetness shader).
- [ ] **Stage S4**: Hierarchical Primate Diagonal-Sequence CPG + Analytical 2-Bone IK + Eye-Vergence + 7-Bone Tail Spring-Damper driving closed-loop troop brains.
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

# 4. Run Stage S2 schema, .glb, .usdc (UsdSkel), MJCF & license verification gates
.venv-sanctuary/bin/pytest -v
```

### Hot-Swapping Hero Meshes (Astra / Blender)

`scripts/build_marmoset_rig.py --swap-mesh path/to/hero_marmoset.glb` binds an external static mesh onto the exact same 40-bone canonical deform skeleton and exports synchronized `.glb`, `.usdc`, and `.xml`.

---

## Asset License Policy

No downloaded textures, `.usdc`/`.glb`/`.blend` hero binaries, or third-party proprietary packs are committed to git. `scripts/fetch_sanctuary_assets.py` enforces a hard allowlist (`ALLOWED_LICENSES = {"CC0", "MIT-0", "Public Domain"}`). See [`NOTICE`](NOTICE) for full attributions and exclusions.

## License

Apache License, Version 2.0 (`Copyright 2026 Vibin6up`). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
