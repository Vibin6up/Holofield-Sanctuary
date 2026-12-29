# Sanctuary character handoff • 2026-12-29

The owner chose common marmosets and preferred the swept-back ponytail portrait. The [local gallery](CHARACTER_GALLERY.html) uses the generated PNGs. Build from the repository root. Source baseline is d3e0af9011e3fb5d4e37d8a1d6ad59aae7200340.

## Rebuild

Use Blender 4.2.23 LTS and the existing Sanctuary Python 3.11 environment. The marmosets use only original geometry and procedural maps. The caregiver uses original clothing and eyes with a fitted CC0 MakeHuman head, continuous neck, forearms and hands. Sources are [MPFB core anatomy](https://github.com/makehumancommunity/mpfb2/tree/30c159e4632ce72a6c0c6ec9650987cf432608cc/src/mpfb/data), [MakeHuman system assets](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html) (ponytail01 and eyebrow001), and [Skins 01](https://static.makehumancommunity.org/assets/assetpacks/skins01.html) (Margaret Toigo's freckled diffuse PNG). The builder verifies SHA-256 before loading, fits the cards via their authored offsets, preserves per-corner face UVs, tints the hair and skin, and masks unused areas. No add-on or third-party Python implementation is included. Reference photos are excluded.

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

Build and verify with the pinned toolchain. The preview renderer uses CPU Cycles at 20 samples with seed 71. The coat seed is 321. Tuft geometry uses 31 plus the variant index, tuft opacity uses 713. Outputs stay in assets/generated. USD files require the adjacent textures directory. GLBs embed their images. Keep generated files out of Git.

```bash
set -e
for name in marmoset caregiver; do
  ~/.local/bin/blender -b --factory-startup -t 6 --python-exit-code 1 --python "scripts/build_${name}_rig.py" -- --out-dir assets/generated
done
.venv-sanctuary/bin/python scripts/hero_verify.py
.venv-sanctuary/bin/pytest -v
```

## Refinement pass • 29 December 2026

Realism pass from d164024f82186c03b315bd8883ddfac6dbb57eb4. Keep the original rig schema unchanged. The Blender studio checks every posed hinge against its signed range, ball rotation against its cone and each local quaternion against its rest frame. The mouth rests closed. The positive-X jaw limit points toward closure in the authored frame. An open-jaw physics motion still needs separate validation.

| Character | Body | Head with hair | Each eye | Total triangles | Maps by width |
|---|---:|---:|---:|---:|---|
| Momo | 8,212 | 5,998 | 360 | 14,930 | 128 × 1, 256 × 15, 512 × 11, 1024 × 6 |
| Pip | 8,268 | 5,998 | 360 | 14,986 | 128 × 1, 256 × 15, 512 × 11, 1024 × 6 |
| Kiki | 8,220 | 5,998 | 360 | 14,938 | 128 × 1, 256 × 15, 512 × 11, 1024 × 6 |
| Luna | 8,192 | 5,998 | 360 | 14,910 | 128 × 1, 256 × 15, 512 × 11, 1024 × 6 |
| Caregiver | 9,022 | 14,822 | 516 | 24,876 | 512 × 9, 1024 × 5, 2048 × 2 |

### Baking the sculpt and fur

The regular marmoset build runs the bake on the CPU with no external sculpt files. `hero_relief.py` smooths and displaces small batches of triangular patches over the face, tongue, trunk, limbs and digits. Each patch retains its parent UV correspondence. Only the change in surface normals relative to the smooth reference and a small cavity tint transfer to the maps. This avoids imprinting the low-resolution triangle boundaries in grazing light.

`hero_fur.py` traces curved fibres at twice the output width and height, resolving the upper strand at crossings before filtering. The surface shader uses this field for pigment, roughness and normal variation. Short tapered cards still shape the silhouette. Keep the texture names stable for the Sanctuary fur overrides. No high-resolution geometry or extra texture slots ship with the models.

### Facial proportions and articulation

The four marmosets retain their 40 original bind transforms. The scalp slopes back above the eye sockets and the muzzle projects forward. The iris uses a frontal projection at the +Y pole. The visible hemisphere has denser rings than the back. The export verifier checks sphere radii, ownership and the corneal UVs in USD, plus the front pole in glTF. For these marmosets the authored eye roughness is 0.177 with 0.032 coat weight. Full coat made the window reflection obscure the pupil on GLB reimport. Gaze and facial shapes stay live.

The nasal pad shares the muzzle boundary. A common relief function shapes both the nostril recesses and the pigment map. Build the facial mask first so the outer edge of the pad can sample it. Two extra loops round the chin. The lips share an edge with the facial skin and converge at one vertex at each corner of the mouth. The cheek, lip and brow profiles vary across the four animals. The five live expression shapes share those profiles.

Tapered fringe follows the underlying joint weights around the shoulders, cheeks and limbs. The torso count varies because each seeded groom drops locks that would overlap the front collar. Check for dark clumps in silhouette when changing the number of alpha layers. The curved fingers retain their original claw contacts. Test the drink and walk clips whenever moving the distal surfaces.

The lower lip follows the jaw more strongly near the centre than at the corners. The added limb rings, blended shoulder weights and short fur smooth the silhouette during flexion. Tapered tail fur extends past the final joint. The seven-joint chain and MJCF collision shapes stay unchanged. The tail surface measures about 1.328–1.332 times the upright crown-to-rump span, excluding flyaways. Recheck clearance around branches in the assembled scene.

### Form 7 anatomy and groom

The vault narrows and slopes behind the orbital rim. The nape fills the gap below the occiput while the shoulders taper. The rigid eye spheres retain their pivots. The iris bake lifts the radial amber fibres around the dark pupil. The eyelids and lips have rounder cross sections. Gaze, expression controls and animation clips remain independent of render resolution.

Each pinna has 53 curved ribbons across three depths. The seeded body groom (896 plus the variant index) splits a four-triangle lock into two offset sprays. The tail uses 220 tapered sprays around the rings, with roots and tips weighted to successive rings. These are textured surfaces. Use fractional cutout opacity in RTX and inspect grazing views of the tufts and back. Dark or opaque rectangles usually indicate lost alpha.

Check the marmoset triangle counts after changes. Momo uses 14,930, Pip 14,986, Kiki 14,938 and Luna 14,910. The lighter claws still reach the contact targets. The heel changes spare the loaded sole. Test walking, drinking and climbing after rebuilding.

### Sunlight comparison

The coat uses directional underfur and banded, tapered outer strands. The face has a closer-fitting eye surround, smaller muzzle, jaw-weighted chin and shaded mouth with a narrow painted incisor edge. The verifier samples the orbital mask against the eye sphere in neutral and each expression. Intentional inner lid overlap is excluded.

With the V9 action library available, render the exported GLBs on the shared action rig. Set ACTIONS to the absolute path to SanctuaryActions.blend. The script normalizes scale for comparison in memory. It writes seven PNGs per animal, including paired studio and hard sun views for call_phee frame 16, idle_perch_sit frame 28 and walk_quad frame 6. The seventh image uses softer daylight. These CPU Cycles images test the model. Check RTX shadows and opacity separately in the build.

```bash
for name in momo pip kiki luna; do
  ~/.local/bin/blender -b "$ACTIONS" -t 5 --python-exit-code 1 -P scripts/preview_marmoset_coat.py -- assets/generated "$name" full
done
```

### Driving the controls

The marmosets use eyelid contour and mouth shape to separate expressions at small image sizes. In `expr_scared` the upper lids lift and the lower lips part while the mouth corners pull down. The morph uses the original jaw weights to move the chin and its fur together. It leaves the actual jaw joint available for calls. The inner upper lids rise for `expr_sad` and lower for `expr_mad`. The affectionate pose pairs a gentle smile with a softer squint. Check neutral, half strength and full strength from the same camera whenever tuning these cues.

The neutral face is Basis. Drive one of `expr_happy`, `expr_sad`, `expr_scared`, `expr_mad` or `expr_loving` from zero to one on head_mesh. The welcome portrait uses 0.8 loving. The independent eye meshes face +Y. The head and both eyes remain first-person hideable on the human. The tests cover individual expression sweeps. Arbitrary mixtures can still collide.

The left and right forearms are fitted in mirrored wrist frames, with the roll distributed toward the elbow. The unchanged 36-bone skeleton has one bone for the last three fingers on each hand. Their joint bends are sampled as **additional body blend shapes** before skinning. For each hand, interpolate between adjacent samples only. At zero all weights are zero. At 25%, 50%, 75% or 100% set only the corresponding `grip_L_25`, `grip_L_50`, `grip_L_75` or `grip_L_100` to one. The right side uses `grip_R_*`. At 62.5%, for example, use 0.5 on each of 50 and 75. Keep thumb and index rotations independent. To reproduce the point, use `grip_L_100` at one with the rotations in scripts/hero_studio.py. An application must send the body and head weights to the corresponding GLB or UsdSkel animation channels. Bone-only playback will miss the curled grip. The MJCF files contain the schema capsules, without facial or grip shapes.

### What changed

The owner requested slimmer arms, a narrower body and a distinct uniform. The blue field shirt and indigo trim avoid relying on red–green discrimination, which varies among [common marmosets](https://pmc.ncbi.nlm.nih.gov/articles/PMC4126041/). Both dichromatic and trichromatic individuals have [short-wavelength sensitivity](https://pmc.ncbi.nlm.nih.gov/articles/PMC2655435/). In a separate 64-pixel RGB comparison against five saved Sanctuary scene images, the blue shirt had greater blue-channel separation than green or slate. Luminance separation varied. The comparison used a studio render against saved backgrounds, without simulating individual photoreceptors, learned associations or illumination changes in Isaac.

The four bodies vary in girth, facial contour, coat, ear span and tail tip. The bind pose stays upright for compatibility. Perching is a studio pose with individual tail arcs and temporary supports fitted to the paws. The supports are excluded from exports. Stereo diagnostics use a 36 mm baseline and show centered gaze plus opposite 9° offsets at two distances. The studio renders use CPU Cycles. Long-range gaze is still hard to distinguish at 64 pixels.

### Validation and limits

All 14 Stage S2 tests passed in the character checkout. The separate verifier checks both exports for weighted joints, separate eye ownership, first-person flags, morph names, isolated face orientation at 25, 50, 75 and 100 percent, and grip side and edge lengths. It checks GLB nose, lip and skin roughness separately. Final CPU checks also included the scene animation binding in the integration checkout.

The studio poses rotate the pelvis to bring the torso near horizontal. Each animal has its own eye, head, tail and expression settings. See `pose` in scripts/hero_studio.py. The grip diagnostic fits transverse cylinders to the deformed palm and sole geometry once per animal. It holds the cylinders fixed for five finger and toe angles, then returns to the closed pose. The log gives the minimum projected triangle clearance in millimetres for each limb and a separate diagnostic for the lowest third of the digit triangles. It tests geometric clearance in this pose only. It does not measure contact force, friction or motion in Isaac.

The coat uses alpha-mapped curved layers with separate root, band and tip pigmentation. The verifier checks opacity in both exports. Blender 4.2.23 exported a white sheen factor of 1 even with low shader weights. The builder leaves that extension off and uses baked coat color, normals and roughness. The caregiver’s nails inherit the local skin weights, with a rigid fit at each finger curl sample to limit distortion. Both heels stay down in the studio point.

The three critics identified angular fingertips, stiff garment panels and visible fur transitions in close views. The mesh uses overlapping cloth and alpha cards. No watertightness, physical grasp, open jaw, live Isaac playback, real-time memory or photorealism claim is implied.

Compared the generated caregiver against publisher descriptions for [three](https://mint.gg/free-3d-models/brazilian-woman-character) [finished](https://mint.gg/free-3d-models/realistic-young-black-woman) [alternatives](https://mint.gg/free-3d-models/realistic-middle-aged-woman). Their single-mesh listings did not establish separate gaze, pointing or expression controls. No Mint files were used. Tested several CC0 complexions and rendered ponytail01, bob02, braid01, long01 and short02 on the same head. The ponytail exposes both eyes and keeps the hair away from the front collar.
