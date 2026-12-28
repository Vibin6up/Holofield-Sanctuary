# SPDX-License-Identifier: Apache-2.0
"""CPU look development. Pose controls use world axes in the neutral pose."""

import bpy
from mathutils import Vector, Quaternion
from math import radians
from scripts.hero_surface import EXPRESSIONS


def pose(arm, human, index=0):
    """Rotate about rest-frame axes, exactly as in the MJCF body frames."""
    from rigs.skeleton_schema import MARMOSET_BONES, CAREGIVER_BONES

    specs = {b.name: b for b in (CAREGIVER_BONES if human else MARMOSET_BONES)}
    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)

    def turn(name, axis, deg, twist=0):
        spec = specs[name]
        q = Quaternion(Vector(axis), radians(deg)) @ Quaternion(Vector(z), radians(twist))
        if spec.joint_type == "hinge":
            assert not twist and axis == spec.axis and spec.rom_deg[0] <= deg <= spec.rom_deg[1], name
        elif spec.joint_type == "ball":
            assert q.angle <= radians(max(map(abs, spec.rom_deg))) + 1e-5, name
        b = arm.pose.bones[name]
        frame = b.bone.matrix_local.to_quaternion()
        b.rotation_mode = "QUATERNION"
        b.rotation_quaternion = frame.inverted() @ q @ frame
        assert (frame @ b.rotation_quaternion @ frame.inverted()).rotation_difference(q).angle < 0.002
        print("pose", name, deg, twist)

    # In this +Y bind pose positive X closes the jaw. Start relaxed.
    turn("jaw", x, 0)
    turn("eye_L", z, -3 if human else -2)
    turn("eye_R", z, 3 if human else 2)
    if human:
        turn("head", y, 6)
        turn("neck", z, 14)
        turn("upperarm_L", x, 78, 40)
        turn("forearm_L", x, 4)
        turn("hand_L", x, -8, -59)
        turn("fingers_L", x, 2)
        turn("index_L", x, -6)
        turn("index_tip_L", x, -1)
        turn("thumb_L", y, -6)
        turn("thumb_tip_L", y, 0)
        turn("upperarm_R", x, 9)
        turn("forearm_R", x, 4)
        turn("index_tip_R", x, 4)
        turn("index_R", x, 1)
        turn("fingers_R", x, 1)
        turn("thigh_R", x, -3)
        turn("shin_R", x, 1)
        turn("foot_R", x, -5)
        turn("toes_R", x, 7)
        return

    lean = [63, 67, 69, 71][index]
    turn("spine_01", x, -28)
    turn("spine_02", x, -24)
    turn("chest", x, 52 - lean)
    turn("neck", x, 32)
    turn("head", x, lean - 35, [-7, 9, -12, 5][index])
    for sign, side in [(-1, "_L"), (1, "_R")]:
        # Flex within the signed elbow/knee limits. The bind limbs are bent already.
        hip = [39, 42, 46, 51][index]
        turn("thigh" + side, x, hip)
        turn("shin" + side, x, -10)
        turn("foot" + side, x, 10 - hip)
        turn("toes" + side, x, -4)
        turn("upperarm" + side, x, lean - 10, sign * [18, 22, 18, 26][index] + (4 if index == 1 else 0))
        turn("forearm" + side, x, 9)
        turn("hand" + side, x, 7)
        turn("fingers" + side, x, -10)
        turn("thumb" + side, y, -sign * 21)
        turn("tuft" + side, y, sign * (4 + index))
    for i, angle in enumerate(
        (
            [7, 4, -9, -14, -11, 5, 13],
            [9, -8, -17, -3, 9, 9, 3],
            [6, 3, -6, -9, -18, -5, -8],
            [4, -9, -19, -14, 9, 18, 26],
        )[index]
    ):
        turn("tail_%02d" % (i + 1), x, angle, [6, -4, 6, -7][index])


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
    camera.data.clip_start = 0.005
    scene.camera = camera
    bpy.ops.mesh.primitive_plane_add(size=400)
    floor = bpy.context.object
    stone = bpy.data.materials.new("Slate")
    stone.diffuse_color = (0.115, 0.16, 0.154, 1)
    floor.data.materials.append(stone)
    floor.visible_glossy = False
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
        lamp.data.shape = "DISK"
        if name == "Edge":
            lamp.visible_glossy = False
        if name == "Bounce":
            lamp.data.size = 3.6 * unit
            lamp.visible_glossy = False
        if name == "Window":
            lamp.data.size = 0.92 * unit
        lamp.location = Vector(pos) * unit
        lamp.rotation_euler = (Vector((0, 0, unit)) - lamp.location).to_track_quat("-Z", "Y").to_euler()

    if not human:
        # Broad frontal fill keeps the end of the lineup legible.
        light = obj(bpy.data.lights.new("Canopy", "AREA"))
        light.data.shape = "RECTANGLE"
        light.data.size = 2.4
        light.data.size_y = 0.68
        light.location = (0, 0.8, 0.73)
        light.rotation_euler = Vector((0, -0.8, -0.46)).to_track_quat("-Z", "Y").to_euler()
        light.data.energy = 32
        light.visible_glossy = False
        for side in (-1, 1):
            glint = obj(bpy.data.lights.new("Softbox", "AREA"))
            glint.data.shape = "DISK"
            glint.data.size = 0.11
            glint.location = (side * 0.72, 0.61, 0.55)
            glint.rotation_euler = Vector((0, -0.61, -0.23)).to_track_quat("-Z", "Y").to_euler()
            glint.data.energy = 2.15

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
            arm.rotation_euler.z = radians(20 if not posed else 33)
            arm.location.x = ((n - 1) * 0.5 - i) * (0.475 if posed else 0.337)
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

                if human:
                    # Balance the pelvis over the planted sole and the pushing toe.
                    # Keep the free joint in charge, leaving limb lengths unchanged.
                    root = arm.pose.bones["pelvis"]
                    root.rotation_mode = "QUATERNION"
                    frame = root.bone.matrix_local.to_quaternion()
                    roll = 0.0
                    for _ in range(5):
                        gap = minimum(("toes_R", "foot_R")) - minimum(("toes_L", "foot_L"))
                        if abs(gap) < 0.0001:
                            break
                        roll += gap / 0.22
                        root.rotation_quaternion = (
                            frame.inverted() @ Quaternion(Vector((0, 1, 0)), roll) @ frame
                        )
                        bpy.context.view_layer.update()
                        obj = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
                    gap = minimum(("toes_R", "foot_R")) - minimum(("toes_L", "foot_L"))
                    print("Boot contact gap (m)", gap)
                    assert abs(gap) < 0.00025
                arm.location.z = -minimum(("toes_", "foot_"))
                if not human:
                    clearance = minimum("tail_") + arm.location.z
                    print("Tail clearance", clearance)
                    assert clearance > 0

                    # Fit a studio-only branch to the evaluated curled hands.
                    def support(prefixes, dy, dz, radius):
                        import math

                        groups = {g.index for g in obj.vertex_groups if g.name.startswith(prefixes)}
                        pts = [
                            v.co
                            for v in obj.data.vertices
                            if any(g.group in groups and g.weight > 0.25 for g in v.groups)
                        ]
                        y = sum(p.y for p in pts) / len(pts) + dy
                        z = min(p.z for p in pts) + dz
                        r = min(math.hypot(p.y - y, p.z - z) for p in pts)
                        r = min(r, radius)
                        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=r, depth=0.258)
                        log = bpy.context.object
                        log.parent = arm
                        log.location = (0, y, z)
                        log.rotation_euler.y = radians(90)
                        bark = bpy.data.materials.new("Perch")
                        bark.diffuse_color = (0.12, 0.064, 0.035, 1)
                        log.data.materials.append(bark)
                        print("Perch", i, y, z, r)
                        return z - r

                    low = support(("hand_", "fingers_", "thumb_"), -0.015, 0.004, 0.025)
                    rear = support(("foot_", "toes_"), 0.0, -0.021, 0.03)
                    # Join the two rungs, with supports extending to the floor.
                    arm.location.z = -min(rear, low)
                    bars = [o for o in arm.children if o.name.startswith("Cylinder")]
                    a, b = [o.location.copy() for o in bars]
                    for sign in (-1, 1):
                        bpy.ops.mesh.primitive_cylinder_add(
                            vertices=24, radius=0.008, depth=(a - b).length
                        )
                        post = bpy.context.object
                        post.parent = arm
                        post.location = (a + b) * 0.5 + Vector((sign * 0.114, 0, 0))
                        post.rotation_euler = (a - b).to_track_quat("Z", "Y").to_euler()
                        post.data.materials.append(bars[0].data.materials[0])
                    if i == 0:
                        bpy.context.view_layer.update()
                        render(
                            "perch_side",
                            arm.location + Vector((-0.04, 0.05, 0.155)),
                            (-4, -2.6, 0.25),
                            0.75,
                            1040,
                            648,
                        )
        if human:
            render(label + ("_posed" if posed else ""), (0, 0, 0.9), (0, 5, 0.32), 2.06, 720, 1000)
        else:
            render(
                label + ("_posed" if posed else ""),
                (0.033 if posed else 0, 0, 0.22 if posed else 0.21),
                (0, 8, 0.72),
                max(0.72 if posed else 0.53, n * (0.523 if posed else 0.358)),
                max(720, 448 * n),
                720 if n < 3 else 648,
            )

    if human:
        for side, sign in [("L", -1), ("R", 1)]:
            for view, angle in [("palm", (-2 * sign, 1, 0.1)), ("back", (2 * sign, -1, 0.1))]:
                render("hand_" + side + "_" + view, (sign * 0.355, 0.073, 0.87), angle, 0.24, 380, 420)
    group(False)
    if human:
        render("uniform_64", (0, 0, 1.1), (0, 5, 0.35), 1.56, 64, 64)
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
    for i, arm in enumerate(arms):
        pose(arm, human, i)
    if human:
        body = next(o for o in arm.children if "Body" in o.name)
        body.data.shape_keys.key_blocks["grip_L_100"].value = 1
        head.data.shape_keys.key_blocks["expr_loving"].value = 0.8
        render("caregiver_welcome", (0.005, 0.045, 1.644), (-2.6, 5, 0.36), 0.355, 720, 680)
        bpy.context.view_layer.update()
        center = arm.pose.bones["index_L"].head
        render("point", center, (2.6, 1.35, 0.3), 0.32, 640, 480)
        render("point_reverse", center, (-2.6, -1.35, 0.3), 0.32, 640, 480)
    group(True)
    # Actual two-camera pinhole samples, kept separate from foveated runtime tests.
    for obj in scene.objects:
        if obj.name.startswith("Cylinder"):
            obj.hide_render = True
    camera.data.type = "PERSP"
    camera.data.lens = 36
    camera.data.sensor_width = 36
    for i, arm in enumerate(arms):
        for other in arms:
            other.location.x = 5
        arm.location = (0, 0, 0)
        arm.rotation_euler.z = 0
        for b in arm.pose.bones:
            b.matrix_basis = b.matrix_basis.Identity(4)
        bpy.context.view_layer.update()
        scale = arm.data.bones["head"].head_local.z / (1.57 if human else 0.335)
        origin = Vector((0, 0.05, 1.66) if human else (0, 0.05, 0.375)) * scale
        actor = (
            next(o.name.split("_")[1] for o in arm.children if "Body" in o.name) if not human else label
        )
        for distance, turn in [("near", -9), ("far", 9), ("", 0)]:
            for side in ("L", "R"):
                bone = arm.pose.bones["eye_" + side]
                bone.rotation_mode = "QUATERNION"
                axis = bone.bone.matrix_local.to_3x3().inverted() @ Vector((0, 0, 1))
                bone.rotation_quaternion = Quaternion(axis, radians(turn))
            for eye, baseline in [("L", -0.018), ("R", 0.018)]:
                caption = actor + "_" + distance if distance else label if i == 0 else actor
                depth = (0.34 if human else 0.8) * (1.7 if distance == "far" else 1)
                render(caption + "_64_" + eye, origin, (baseline / unit, depth, 0), 1, 64, 64)
