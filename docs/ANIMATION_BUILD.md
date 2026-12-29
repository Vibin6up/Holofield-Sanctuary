# Sanctuary motion library

Use Blender 4.2 LTS with the canonical rig builder and Python 3.11 with
`usd-core`. The two reference files in `assets/generated` are
`marmoset_momo.usdc` and `caregiver.usdc`. They supply joint paths, joint
order and the exact bind frames used in the exported characters.

From the Sanctuary root on the animation branch, run

```bash
.venv-sanctuary/bin/python scripts/export_animation_library.py
.venv-sanctuary/bin/python scripts/export_animation_library.py --verify-only
```

Pass `--assets` to select another generated asset directory, `--work-dir`
to retain the editable Blender actions and sample dump in a separate folder,
or `--blender` to override the default `~/.local/bin/blender`.

The builder saves `SanctuaryActions.blend` in the work directory. Select an
armature and switch actions in the Action Editor. The file contains the two
control skeletons and all 18 actions. It uses no external textures or meshes.
The default work directory is `assets/cache/animation`. Only the 18 standalone
USD crates and `manifest.json` go in `assets/generated/animations`.

## Playback

- Each file has a single default prim named for its clip. Samples run from
  0 through `frame_count - 1` inclusive at 30 time codes per second. A loop's
  final sample matches the first. Wrap time modulo `frame_count - 1` to avoid
  an extra hold. Play the four one-shots through their last sample.
- Use +Y forward and Z up in meters. A pose includes its own standing,
  crouching, perched or kneeling pelvis height. Leave XY motion and the jump
  trajectory to physics. The perch and vertical climb need clearance below
  their contact plane for the hanging tail.
- Rotations are absolute joint-local quaternions, composed as
  `q_rest * q_delta`. Apply once. Use each target's own rest translations
  and add the scaled pelvis height difference from Momo's 0.145 m bind height.
  Equivalently, multiply all clip translations by the target's uniform
  scale before blending. Momo uses 1.00, Pip 0.98, Kiki 0.96 and Luna 0.92.
  The caregiver uses 1.00. Directly copying Momo's translations onto Luna
  would change her limb lengths.
- All canonical names are required by the binding contract. USD stores one
  rotation array per time code, so both eye slots carry the unchanged rest
  quaternion. There are no Blender eye F-curves or USD blendshape tracks.
  Exclude both eye slots from the clip blend and apply live gaze last.
  Quadrupedal neck and head pitch compensate for the upright bind pose.
  The locomotion head stays level in character space. Use the authored tail
  as the balance target for a live spring layer.
- The motion scripts use neutral armature axes, then conjugate by each
  Blender bone basis, including the roll change at `tail_04`. Negative X
  opens the jaw, positive X flexes the elbow and negative X flexes the knee.
  For these three hinges, negate the armature-space angle before comparing
  it to the signed schema limits. Other hinge axes retain their schema signs.
  The solver adjusts the bend plane around the target ray before limiting
  a ball joint to its MJCF cone. These files are for skeletal playback.
  Live physics control still needs its own axis conversion and collision checks.

## Mouth and food contacts

The marmoset head uses jaw weights across the lip edges, dark oral lining
and chin hair. Both calls use only the existing jaw joint for mouth opening.
The contact check requires the revised marmoset heroes with the oral
material subset. Older hero meshes can still bind the clips but will not
show the revised lip opening.

The wrist targets for `forage_eat` follow a common fruit center in the
skeleton frame. The nominal diameter is 32 mm for Momo. Scale this reference
by the same factor as the character. No prop or attachment is included in
the animation. The lift leads into three short bites around frames 15, 22
and 29.

## Checks

The exporter checks every sample for the reference joint order, frame grid,
normalized rotations, quaternion sign continuity, constant eye rest values,
unchanged non-root translations and scales, and zero pelvis XY. It also
checks loop endpoint equality and first-order linear and angular seam
velocities, the ball-joint cone magnitude and each hinge axis and signed
range after bind-frame conversion before installing the files.

Run `.venv-sanctuary/bin/python scripts/check_motion_contacts.py` to check
the skinned hero surfaces on an in-memory USD stage. Supply the same
`--assets` directory as the exporter. The checks cover takeoff drift, landing
order and descent, sleep support, bound suspension, crawl clearance, grip depth, boot
support and kneeling. They also check lip opening and closing during
calls, inward finger and toe placement during feeding, relative
forepaw and hind-foot travel during the walk, and claw travel
at the vertical grip plane. The 1 mm contact tolerance accounts for the finite vertex
sampling and interpolation at loop seams. Support distances are measured
on the visible mesh. They do not predict forces or runtime collisions.

Run the independent checks in
[the handoff](ASTRA_ANIMATION_HANDOFF.md#5-verification-before-handoff-back)
after building.
