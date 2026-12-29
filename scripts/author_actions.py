# SPDX-License-Identifier: Apache-2.0
"""Headless Blender 4.2 action authoring and sampling for export_animation_library.py."""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_marmoset_rig import build_armature, clear_scene  # noqa: E402
from scripts import sanctuary_motion as motion  # noqa: E402
from rigs.skeleton_schema import MARMOSET_BONES, CAREGIVER_BONES  # noqa: E402


def author(arm, bones, name, count, loop, make_pose):
    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = count - 1
    action = bpy.data.actions.new(name)
    arm.animation_data_create().action = action
    action.use_fake_user = True
    basis = {b.name: b.matrix_local.to_quaternion() for b in arm.data.bones}
    poses = [make_pose(bones, name, i / (count - 1)) for i in range(count)]
    # Match the last incoming and first outgoing angular displacement on
    # the quaternion sphere, including on the short 16-frame bound.
    if loop:
        poses[0].height = poses[-1].height = (poses[1].height + poses[-2].height) / 2
        for joint, q in poses[1].local.items():
            poses[0].local[joint] = poses[-1].local[joint] = poses[-2].local[joint].slerp(q, 0.5)
    for b in arm.pose.bones:
        if b.name in ("eye_L", "eye_R"):
            continue
        b.rotation_mode = "QUATERNION"
        q = basis[b.name]
        prev = None
        for i, pose in enumerate(poses):
            rotation = (q.inverted() @ pose.local.get(b.name, motion.Quaternion()) @ q).normalized()
            if prev is not None and rotation.dot(prev) < 0:
                rotation.negate()
            prev = rotation
            b.rotation_quaternion = rotation
            b.keyframe_insert("rotation_quaternion", frame=i, group=b.name)
            if b.name == "pelvis":
                b.location = q.inverted() @ Vector((0, 0, pose.height - bones[0].head[2]))
                b.keyframe_insert("location", frame=i, group=b.name)
    for fc in action.fcurves:
        for key in fc.keyframe_points:
            key.interpolation = "LINEAR"
    frames = []
    for i in range(count):
        scene.frame_set(i)
        frames.append(
            {
                "z": arm.pose.bones["pelvis"].head.z,
                "q": {
                    b.name: list(b.rotation_quaternion.normalized())
                    for b in arm.pose.bones
                    if b.name not in ("eye_L", "eye_R")
                },
            }
        )
    return dict(name=name, frame_count=count, loop=loop, frames=frames)


def main(out):
    assert bpy.app.version[:2] == (4, 2)
    clear_scene()
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.render.fps_base = 1
    data = []
    for species, bones, clips, fn in (
        ("marmoset", MARMOSET_BONES, motion.MARMOSET, motion.marmoset),
        ("caregiver", CAREGIVER_BONES, motion.CAREGIVER, motion.caregiver),
    ):
        arm = build_armature(bones, species.title() + "Armature", 1)
        for name, count, loop in clips:
            print("Authoring", name, flush=True)
            data.append(dict(species=species, **author(arm, bones, name, count, loop, fn)))
        arm.animation_data.action = bpy.data.actions[clips[0][0]]
    scene.frame_end = 89
    scene.frame_set(0)
    (out / "actions.json").write_text(json.dumps(data))
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "SanctuaryActions.blend"))


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))
