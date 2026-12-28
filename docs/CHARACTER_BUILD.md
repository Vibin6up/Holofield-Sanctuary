# Sanctuary character handoff • 2026-12-28

The owner chose common marmosets and preferred the swept-back ponytail portrait. The [local gallery](CHARACTER_GALLERY.html) uses the generated PNGs. Build from the repository root. Source baseline is d3e0af9011e3fb5d4e37d8a1d6ad59aae7200340.

## Rebuild

Use Blender 4.2.23 LTS and the existing Sanctuary Python 3.11 environment. The marmosets use only original geometry and procedural maps. The caregiver uses original clothing, hands and eyes around a fitted CC0 MakeHuman head. Sources are [MPFB core anatomy](https://github.com/makehumancommunity/mpfb2/tree/30c159e4632ce72a6c0c6ec9650987cf432608cc/src/mpfb/data), [MakeHuman system assets](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html) (ponytail01 and eyebrow001), and [Skins 01](https://static.makehumancommunity.org/assets/assetpacks/skins01.html) (Margaret Toigo's freckled diffuse PNG). The builder verifies SHA-256 before loading, fits the cards via their authored offsets, preserves per-corner face UVs, tints the hair and skin, and masks unused areas. No add-on or third-party Python implementation is included. Reference photos are excluded.

On a fresh checkout, populate the ignored folder once. The asset manifest test also needs the normal S2 inventory.

```bash
set -e
mkdir -p assets/downloaded/hero
(
  cd assets/downloaded/hero
  base=https://raw.githubusercontent.com/makehumancommunity/mpfb2/30c159e4632ce72a6c0c6ec9650987cf432608cc/src/mpfb/data
  curl -fLsS "$base/3dobjs/base.obj" -o base.obj
  for region in african asian caucasian; do
    file=$region-female-young.target.gz
    curl -fLsS "$base/targets/macrodetails/$file" -o "$file"
  done
  packs=https://files.makehumancommunity.org/asset_packs
  curl -fLsS "$packs/skins01/skins01_cc0.zip" -o skins01_cc0.zip
  curl -fLsS "$packs/makehuman_system_assets/makehuman_system_assets_cc0.zip" -o mh-system.zip
)
```

Build and verify with the pinned toolchain. The preview renderer uses CPU Cycles at 20 samples with seed 71. The coat and tuft seeds are 321 and 31. Outputs stay in assets/generated. USD files require the adjacent textures directory. GLBs embed their images. Keep generated files out of Git.

```bash
set -e
for name in marmoset caregiver; do
  ~/.local/bin/blender -b --factory-startup -t 6 --python-exit-code 1 --python "scripts/build_${name}_rig.py" -- --out-dir assets/generated
done
.venv-sanctuary/bin/python scripts/hero_verify.py
.venv-sanctuary/bin/pytest -v
```

## Results

| Character | Body | Head incl. hair | Eyes each | Total triangles | Texture widths and counts |
|---|---:|---:|---:|---:|---|
| Momo, Pip, Kiki, Luna each | 5,862 | 7,616 | 716 | 14,910 | 256 × 8, 512 × 6, 1024 × 4 |
| Caregiver | 8,406 | 14,024 | 716 | 23,862 | 512 × 9, 1024 × 6, 2048 × 2 |

All 14 tests passed in the isolated Stage S2 checkout. The additional verifier reads skin weights, eye ownership, GLB UV centers, USD texture resolution, hair alpha connections, first-person flags, joint bindings and expression buffers. The two MJCF files retain the schema capsule physics. Motion and face animation are separate. The neutral Basis is the base geometry. On head_mesh, apply expr_happy, expr_sad, expr_scared, expr_mad or expr_loving from zero to one. For the welcome pose use 0.8 loving, a gentle head cant and slightly converged eyes. The USD animation source must bind the corresponding blend shape names and weights to drive these live.

## Visual review and scope

Compared the generated caregiver against publisher descriptions for [three](https://mint.gg/free-3d-models/brazilian-woman-character) [finished](https://mint.gg/free-3d-models/realistic-young-black-woman) [alternatives](https://mint.gg/free-3d-models/realistic-middle-aged-woman). Their single-mesh listings did not establish separate gaze, pointing or expression controls. No Mint files were used. Tested several CC0 complexions and rendered ponytail01, bob02, braid01, long01 and short02 on the same head. The ponytail exposes both eyes and keeps the hair away from the front collar.

Independent reviewers scored the ponytail welcome portrait about 6/10 for realism and 7–7.5/10 for warmth. The troop scored 5.5/10 for realism and 8/10 for close-up recognition. These are subjective visual judgments. Temple seams, sleeve folds, grouped fingers, stylized head proportions and pointed fur cards remain visible. The characters use skinned intersecting layers, including open hair cards, and are not single watertight solids. Directional maps were generated procedurally. No dedicated AO bake, high-poly groom, exhaustive joint sweep, or VRAM benchmark was performed.

The two 64 × 64 perspective samples per subject are close-up CPU renders with a 36 mm baseline. They do not validate foveation, gaze discrimination or expression playback in Isaac. A separate CPU check with Sanctuary scene_builder and UsdSkelTroopDriver from 1d5e8a0 bound all four rigs and advanced each ten steps with 40 rotations. No live rollout, service change or GPU handoff.
