# SPDX-License-Identifier: Apache-2.0
"""CPU comparison only. Invoke from Sanctuary with the V9 action file open."""

import sys
import bpy
from pathlib import Path
from mathutils import Vector

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
dest, who, mode = sys.argv[sys.argv.index("--") + 1 :]
scene.cycles.samples = 6 if mode == "draft" else 12
out = Path(dest).resolve()
scene.cycles.seed = 71
scene.cycles.max_bounces = 2
scene.cycles.use_denoising = True
scene.cycles.denoising_use_gpu = False
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.render.use_persistent_data = True
scene.world = bpy.data.worlds.new("Sky")
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.52, 0.63, 0.71, 1)
bg.inputs[1].default_value = 0.86
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
arm = bpy.data.objects["MarmosetArmature"]
bpy.ops.import_scene.gltf(filepath=str(out / ("marmoset_" + who + ".glb")))
# Normalize the comparison to Momo’s size on the actions rig in memory only.
for ob in [q for q in bpy.context.selected_objects if q.type == "MESH"]:
    ob.parent = arm
    ob.scale *= 1 / dict(momo=1, pip=0.98, kiki=0.96, luna=0.92)[who]
    for m in ob.modifiers:
        if m.type == "ARMATURE":
            m.object = arm
arm.animation_data.action = bpy.data.actions["call_phee"]
scene.frame_set(16)
pose = arm.pose.bones
target = (pose["eye_L"].head + pose["eye_R"].head) * 0.325 + 0.35 * pose["jaw"].head
bpy.ops.object.camera_add()
cam = scene.camera = bpy.context.object
cam.data.type = "PERSP"
cam.data.sensor_width = 24.0
cam.data.lens = 40.0
cam.data.clip_start = 0.001
cam.location = target + Vector((0.14, 0.36, 0.01))
cam.rotation_euler = (
    (-(cam.location - target + Vector((0, 0, 0.03)))).to_track_quat("-Z", "Y").to_euler()
)


def light(kind, loc, energy):
    bpy.ops.object.light_add(type=kind, location=loc)
    o = bpy.context.object
    o.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    o.data.energy = energy
    return o


def shot(name):
    scene.render.filepath = str(out / (who + "_" + name + ".png"))
    bpy.ops.render.render(write_still=True)


studio = [light("AREA", (2, 2, 4), 630), light("AREA", (-2, -2, 2), 360)]
for o in studio:
    o.data.size = 2.5


def aim(n, f, offset, width, focus=None):
    arm.animation_data.action = bpy.data.actions[n]
    scene.frame_set(f)
    at = Vector(focus) if focus is not None else pose["head"].head.copy() + Vector((0, 0.035, 0.006))
    cam.location = at + Vector(offset)
    cam.data.lens = 24 * Vector(offset).length / width
    cam.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()


def daylight(on):
    for o in studio:
        o.hide_render = on
    sun.hide_render = not on
    bg.inputs[1].default_value = 0.32 if on else 0.86


sun = light("SUN", (0.55, 0.32, 1), 9)
sun.data.angle = 0.014
if mode == "draft":
    scene.render.resolution_percentage = 75
daylight(False)
shot("studio")
daylight(True)
shot("direct")
if mode == "draft":
    scene.render.resolution_percentage = 60
daylight(False)
aim("idle_perch_sit", 28, (-0.18, 0.56, 0.074), 0.245)
shot("portrait")
aim("walk_quad", 6, (1, 0.68, 0.25), 0.73, (0, -0.025, 0.123))
shot("walk")
if mode != "draft":
    daylight(True)
    aim("idle_perch_sit", 28, (-0.18, 0.56, 0.074), 0.245)
    shot("sun_perch")
    aim("walk_quad", 6, (1, 0.68, 0.25), 0.73, (0, -0.025, 0.123))
    shot("sun_walk")
if mode == "full":
    # Extra daylight view. Retain the hard-sun test above for direct comparisons.
    daylight(True)
    bg.inputs[1].default_value = 0.93
    sun.data.energy = 5.6
    sun.data.angle = 0.046
    sun.rotation_euler = (-Vector((-0.65, 1, 0.99))).to_track_quat("-Z", "Y").to_euler()
    scene.cycles.samples = 22
    scene.cycles.transparent_max_bounces = 20
    scene.render.resolution_x = 900
    scene.render.resolution_y = 900
    aim("idle_perch_sit", 28, (-0.235, 0.79, 0.022), 0.22)
    shot("daylight")
