# SPDX-License-Identifier: Apache-2.0
"""CPU look development. Pose controls use world axes in the neutral pose."""

import bpy
from mathutils import Vector, Quaternion
from math import radians
from scripts.hero_surface import EXPRESSIONS


def pose(arm, human):
    def turn(name, axis, deg):
        b = arm.pose.bones[name]
        b.rotation_mode = "QUATERNION"
        b.rotation_quaternion = Quaternion(
            b.bone.matrix_local.to_3x3().inverted() @ Vector(axis), radians(deg)
        )

    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    turn("head", x, -8)
    turn("neck", z, 14)
    turn("eye_L", z, -4 if human else -12)
    turn("eye_R", z, 4 if human else 12)
    turn("jaw", x, -2 if human else -7)
    turn("upperarm_L", x, 15 if human else 20)
    turn("forearm_L", x, 46 if human else 55)
    turn("forearm_R", x, 35)
    turn("fingers_L", x, 78 if human else 86)
    turn("thumb_L", y, -8 if human else 23)
    turn("thigh_R", x, 22)
    turn("shin_R", x, -40)
    if human:
        turn("index_tip_R", x, 39)
        turn("head", y, 7)
        turn("hand_L", y, 16)
        wrist = arm.pose.bones["hand_L"]
        wrist.rotation_quaternion = wrist.rotation_quaternion @ Quaternion(
            Vector((0, 1, 0)), radians(84)
        )
        b = arm.pose.bones["upperarm_L"]
        b.rotation_quaternion = (
            Quaternion(b.bone.matrix_local.to_3x3().inverted() @ Vector(z), radians(54))
            @ b.rotation_quaternion
        )
    else:
        turn("spine_01", x, -20)
        turn("spine_02", x, -13)
        turn("head", x, 22)
        turn("thigh_L", x, 43)
        turn("thigh_R", x, 43)
        turn("shin_L", x, -84)
        turn("shin_R", x, -84)
        turn("foot_L", x, 41)
        turn("foot_R", x, 41)
        turn("fingers_R", x, 48)
        for i in range(1, 8):
            turn("tail_%02d" % i, (-0.72, 0, 0.8), 23)
        turn("tuft_R", y, 15)


def studio(out, arms, human):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 20
    scene.cycles.max_bounces = 3
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_use_gpu = False
    scene.render.resolution_percentage = 100
    scene.cycles.seed = 71
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.color = (0.21, 0.24, 0.26)
    unit = 1 if human else 0.25

    def obj(data):
        o = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(o)
        return o

    camera = obj(bpy.data.cameras.new("Portrait"))
    camera.data.type = "ORTHO"
    scene.camera = camera
    bpy.ops.mesh.primitive_plane_add(size=400)
    floor = bpy.context.object
    stone = bpy.data.materials.new("Slate")
    stone.diffuse_color = (0.115, 0.16, 0.154, 1)
    floor.data.materials.append(stone)
    for name, pos, energy, color, width in [
        ("Window", (2, 2.7, 3.4), 220, (1, 0.85, 0.69), 2.0),
        ("Bounce", (-2, 2, 1.7), 110, (0.67, 0.83, 1), 2.4),
        ("Edge", (-1, -2, 2.8), 330, (1, 0.81, 0.56), 1.6),
        ("Eye", (0, 2, 2.3), 25, (1, 0.95, 0.85), 0.48),
    ]:
        lamp = obj(bpy.data.lights.new(name, "AREA"))
        lamp.data.energy = energy * unit**2
        lamp.data.color = color
        lamp.data.size = width * unit
        if human:
            lamp.data.shape = "DISK"
        lamp.location = Vector(pos) * unit
        lamp.rotation_euler = (Vector((0, 0, unit)) - lamp.location).to_track_quat("-Z", "Y").to_euler()

    def render(label, center, angle, width, w, h):
        camera.data.ortho_scale = width
        camera.location = Vector(center) + Vector(angle) * unit
        camera.rotation_euler = (-Vector(angle)).to_track_quat("-Z", "Y").to_euler()
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        scene.render.filepath = str(out / ("preview_" + label + ".png"))
        bpy.ops.render.render(write_still=True)

    label = "caregiver" if human else "troop"

    def group(posed):
        n = len(arms)
        for i, arm in enumerate(arms):
            arm.location.z = 0
            if posed:
                bpy.context.view_layer.update()
                mesh = next(o for o in arm.children if "Body" in o.name)
                obj = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())

                def minimum(prefix):
                    groups = {g.index for g in obj.vertex_groups if g.name.startswith(prefix)}
                    return min(
                        v.co.z for v in obj.data.vertices if any(g.group in groups for g in v.groups)
                    )

                arm.location.z = -minimum(("toes_", "foot_"))
                if not human:
                    clearance = minimum("tail_") + arm.location.z
                    print("Tail clearance", clearance)
                    assert clearance > 0
            arm.location.x = ((n - 1) * 0.5 - i) * (0.405 if posed else 0.337)
            arm.rotation_euler.z = radians(20 if not posed else 25)
        if human:
            render(label + ("_posed" if posed else ""), (0, 0, 0.9), (0, 5, 0.32), 2.06, 720, 1000)
        else:
            render(
                label + ("_posed" if posed else ""),
                (0, 0, 0.21),
                (0, 5, 0.5),
                max(0.53, n * (0.427 if posed else 0.358)),
                max(720, 448 * n),
                720 if n < 3 else 648,
            )

    group(False)
    for arm in arms[1:]:
        arm.location.x = 5
    arm = arms[0]
    arm.location.x = 0
    arm.rotation_euler.z = 0
    head = next(o for o in arm.children if o.name.startswith("head_mesh"))
    for key in ("neutral", *EXPRESSIONS):
        for block in head.data.shape_keys.key_blocks[1:]:
            block.value = float(block.name == "expr_" + key)
        render(
            label + "_" + key,
            (0, 0.05, 1.648) if human else (0, 0.04, 0.373),
            (0, 5, 0.08),
            0.315 if human else 0.19,
            480,
            420,
        )
    for block in head.data.shape_keys.key_blocks[1:]:
        block.value = 0
    for arm in arms:
        pose(arm, human)
    if human:
        head.data.shape_keys.key_blocks["expr_loving"].value = 0.8
        render("caregiver_welcome", (0.005, 0.045, 1.644), (-2.6, 5, 0.36), 0.355, 720, 680)
    group(True)
    # Actual two-camera pinhole samples, kept separate from foveated runtime tests.
    for other in arms[1:]:
        other.location.x = 5
    arm.location.x = 0
    arm.rotation_euler.z = 0
    for b in arm.pose.bones:
        b.matrix_basis = b.matrix_basis.Identity(4)
    arm.location.z = 0
    bpy.context.view_layer.update()
    camera.data.type = "PERSP"
    camera.data.lens = 36
    camera.data.sensor_width = 36
    for eye, baseline in [("L", -0.018), ("R", 0.018)]:
        origin = Vector((0, 0.05, 1.66) if human else (0, 0.05, 0.375))
        render(label + "_64_" + eye, origin, (baseline / unit, 0.34 if human else 0.8, 0), 1, 64, 64)
