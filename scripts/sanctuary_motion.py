# SPDX-License-Identifier: Apache-2.0
"""Sanctuary action choreography. Angles in degrees in the neutral armature frame.

All targets are in meters, relative to a stationary ground origin. The bones
are never translated to reach targets. Only the pelvis has a location curve.
"""

from math import acos, atan2, cos, degrees, hypot, pi, radians, sin, tau

from mathutils import Quaternion, Vector

# name, inclusive sample count, repeat
MARMOSET = (
    ("idle_quad_alert", 90, True),
    ("idle_perch_sit", 90, True),
    ("walk_quad", 24, True),
    ("run_bound", 16, True),
    ("crawl_low_petdoor", 24, True),
    ("climb_vertical", 24, True),
    ("leap_hop", 20, False),
    ("forage_eat", 45, True),
    ("drink_lap", 40, True),
    ("groom_give", 45, True),
    ("groom_receive", 45, True),
    ("call_phee", 36, False),
    ("call_trill", 24, False),
    ("sleep_curl", 90, True),
)
CAREGIVER = (
    ("cg_idle", 90, True),
    ("cg_walk", 30, True),
    ("cg_kneel_idle", 60, True),
    ("cg_wave_call", 45, False),
)


def turn(x=0, y=0, z=0):
    return (
        Quaternion((0, 0, 1), radians(z))
        @ Quaternion((0, 1, 0), radians(y))
        @ Quaternion((1, 0, 0), radians(x))
    )


def ramp(t, a, b):
    u = min(1, max(0, (t - a) / (b - a)))
    return u * u * (3 - 2 * u)


def pulse(t, a, b, c, d):
    return ramp(t, a, b) * (1 - ramp(t, c, d))


def step(phase, duty):
    """Constant-speed stance, cubic return with matched velocities at both ends."""
    u = phase % 1
    if u < duty:
        return 0.5 - u / duty, 0
    f = (u - duty) / (1 - duty)
    return 0.5 + (f * f * (3 - 2 * f) - u) / duty, sin(f * pi) ** 2


SIDES = ((-1, "_L"), (1, "_R"))


class Pose:
    """World-space FK with two-link IK accounting for splay and pre-bent bind limbs."""

    def __init__(self, bones, height):
        self.spec = {b.name: b for b in bones}
        self.base = {b.name: Vector(b.head) for b in bones}
        self.height = height
        self.world = {None: Quaternion()}
        self.pos = {}
        self.local = {}

    def put(self, name, rotation, absolute=False):
        parent = self.spec[name].parent
        if parent:
            self.pos[name] = self.point(parent, self.base[name])
        else:
            self.pos[name] = Vector((0, 0, self.height))
        frame = self.world[parent]
        q = frame.inverted() @ rotation if absolute else rotation
        spec = self.spec[name]
        if spec.joint_type == "ball":
            # MJCF uses the greater magnitude of the two limits for a cone.
            limit = radians(max(map(abs, spec.rom_deg)) - 0.05)
            q.normalize()
            if q.w < 0:
                q.negate()
            if q.angle > limit:
                q = Quaternion(q.axis, limit)
        self.local[name] = q
        self.world[name] = frame @ q

    def point(self, name, point):
        return self.pos[name] + self.world[name] @ (Vector(point) - self.base[name])

    def swivel(self, name, axis, base, preferred):
        """Find the closest bend plane inside the cone without moving the effector.

        A twist around the shoulder-to-wrist (or hip-to-ankle) ray leaves
        the endpoint fixed. Its relative quaternion scalar is a*cos(t/2)
        + b*sin(t/2). Invert that interval before shortening any reach.
        """
        spec = self.spec[name]
        inv = self.world[spec.parent].inverted()
        a = (inv @ base).w
        b = (inv @ Quaternion((0, *axis)) @ base).w
        center = atan2(b, a)
        wanted = radians(preferred) / 2
        center += pi * round((wanted - center) / pi)
        edge = cos(radians(max(map(abs, spec.rom_deg)) - 0.1) / 2)
        radius = acos(min(1, edge / max(1e-8, hypot(a, b))))
        return Quaternion(axis, 2 * (center + min(radius, max(-radius, wanted - center)))) @ base

    def limb(self, side, arm, target, end, pole=0):
        """Solve a hinge about rest X. Flexion opens the elbow toward +Y,
        brings the heel toward -Y. Pole angle banks the bend outwards.
        """
        a, b, c = [
            n + side for n in (("upperarm", "forearm", "hand") if arm else ("thigh", "shin", "foot"))
        ]
        root = self.point(self.spec[a].parent, self.base[a])
        dst = Vector(target) - root
        v = self.base[b] - self.base[a]
        w = self.base[c] - self.base[b]
        l1, l2 = hypot(v.y, v.z), hypot(w.y, w.z)
        cosine = (dst.length_squared - (v.x + w.x) ** 2 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        bend = degrees(acos(min(1, max(-1, cosine)))) * (1 if arm else -1)
        angle = bend - degrees(atan2(w.y, -w.z) - atan2(v.y, -v.z))
        # In the +Y bind pose elbow flexion is +X and knee flexion is -X.
        lo, hi = self.spec[b].rom_deg
        angle = min(-lo, max(-hi, angle))
        if arm:
            angle = min(131, angle)
        hinge = turn(angle)
        src = v + hinge @ w
        # Resolve the sagittal rotation before the lateral correction. This
        # keeps the bend plane stable as the wrist passes above the shoulder.
        pitch = degrees(atan2(dst.y, -dst.z) - atan2(src.y, -src.z))
        swing = turn(pitch)
        align = (swing @ src).rotation_difference(dst)
        self.put(a, self.swivel(a, dst.normalized(), align @ swing, pole), True)
        self.put(b, hinge)
        self.put(c, end, True)


def back(p, angles, neck, look, roll=0, yaw=0, twist=0):
    for name, x, f in zip(("pelvis", "spine_01", "spine_02", "chest"), angles, (1, 0.35, -0.35, -1)):
        p.put(name, turn(x, roll * f, twist * f), True)
    if "upper_chest" in p.spec:
        p.put("upper_chest", turn(angles[-1], 0, -twist), True)
    p.put("neck", turn(neck, roll * 0.4, yaw * 0.3), True)
    p.put("head", turn(look, roll * 0.25, yaw), True)


def tail(p, t, pitch, yaw, sweep=0, pump=0):
    # Absolute headings avoid accumulating roll at the fourth tail link.
    for i, (x, z) in enumerate(zip(pitch, yaw)):
        wave = tau * t - 0.58 * i
        p.put(f"tail_{i + 1:02}", turn(x + pump * sin(wave), 0, z + sweep * sin(wave)), True)


def paw(p, side, s, arm, location, pitch, spread, curl=0, pole=0):
    p.limb(side, arm, location, turn(pitch, 0, -s * spread), s * pole)
    if arm:
        p.put("thumb" + side, turn(y=-s * (12 + 0.55 * abs(curl))))
        p.put("fingers" + side, turn(curl))
    else:
        p.put("toes" + side, turn(curl))


def curve(t, *knots):
    """Smooth staged beats with independently timed holds."""
    for (a, va), (b, vb) in zip(knots, knots[1:]):
        if t <= b:
            return va + (vb - va) * ramp(t, a, b)
    return knots[-1][1]


def support_paw(p, side, s, location, pitch, spread, curl, pole, plant=False):
    """Roll around the central claw instead of resting on the thumb tip."""
    _, y, z = location
    load = 1 - ramp(z, 0.0315, 0.045)
    # Central claw tip in Momo's reference mesh, in meters.
    tip = Vector((s * 0.10476845, 0.07733276, 0.15049445))
    pitch -= 10.5 * load
    curl += 1.8 * load
    pos = Vector(location)
    # Resolve wrist orientation again after shifting the target. The
    # forearm frame can change when the wrist approaches its joint limit.
    for _ in range(16 if plant else 3):
        paw(p, side, s, True, pos, pitch, spread, curl, pole)
        p.put("thumb" + side, turn(y=s * (10 * load - 3 * (1 - load))))
        if not load:
            break
        contact = p.point("fingers" + side, tip)
        offset = contact - p.pos["hand" + side]
        if plant:
            # Keep the pad centered even at the wrist cone during the drinking glance.
            pos += Vector((s * 0.068, y + 0.035, 0)) - contact
            continue
        pos.y = y + load * (0.035 - offset.y)
        pos.z = z - load * (0.0311 + offset.z)


def four_feet(bones, name, t):
    w = t * tau
    walk = name == "walk_quad"
    run = name == "run_bound"
    crawl = name == "crawl_low_petdoor"
    leap = name == "leap_hop"
    drink = name == "drink_lap"
    stride = walk or run or crawl
    breath = sin(w - 0.73) + 0.13 * sin(2 * w - 0.36)
    cock = pulse(t, 0.24, 0.4, 0.51, 0.79) if name == "idle_quad_alert" else 0
    look = pulse(t, 0.262, 0.426, 0.505, 0.69) if drink else 0
    chest_lift = (
        pulse(t, 0.298, 0.452, 0.501, 0.675) * (1 - 0.085 * ramp(t, 0.443, 0.523)) if drink else 0
    )
    twist = (4.4 if walk else 3.3 if crawl else 0) * sin(w)
    roll = (2.5 if walk or crawl else 0.65) * sin(w)
    z = 0.116 + 0.00135 * sin(w)
    spine = (-45, -74, -92 + 2.3 * breath, -94 + 2.3 * breath)
    # A shoulder accepts weight as the curious tilt settles.
    if name == "idle_quad_alert":
        roll += 4.4 * pulse(t, 0.33, 0.47, 0.62, 0.84)
    neck, aim = -51, -8
    f = t * 19
    if walk:
        z = 0.115 - 0.0024 * cos(2 * w)
        spine = (-37, -77, -97 + 2 * sin(2 * w - 0.25), -94 + 1.6 * sin(2 * w - 0.7))
    if crawl:
        z = 0.089 - 0.002 * cos(2 * w)
        spine = (-30, -72, -101.2 + 2.65 * sin(2 * w - 0.81), -95 + 1.6 * sin(2 * w - 1.23))
    if run:
        # One short gathered beat before the rear drive and extended flight.
        push = cos(w - 2.14)
        z = 0.116 + 0.011 * push - 0.004 * cos(2 * w - 1.1) + 0.005 * sin(w - 0.5)
        spine = (-31 - 10 * push, -73 - 8 * push, -100 + 5 * sin(w - 1.25), -93 + 3 * sin(w + 0.4))
        neck = -52
    if leap:
        gather = pulse(f, 0, 3.6, 4, 6.8)
        drive = pulse(f, 4, 7, 8.25, 13.5)
        load = pulse(f, 13, 15.6, 16, 19)
        z = 0.116 - 0.022 * gather + 0.013 * drive - 0.016 * load
        spine = (
            -39 + 9 * gather - 7 * drive,
            -77 + 6 * gather - 6 * drive,
            -95 + 5 * gather - 5 * load,
            -94 + 3 * drive - 3 * load,
        )
        neck = -53
    if drink:
        z = 0.101 + 0.0017 * sin(w)
        spine = (-48, -90 + 8 * chest_lift, -115 + 17 * chest_lift, -119 + 24 * chest_lift)
        neck = -84 + 34 * look
        aim = -57 + 56 * look + 1.7 * sin(6 * w)
    p = Pose(bones, z)
    back(p, spine, neck, aim + 6 * cock, roll, 12 * cock - 13 * look, twist)
    if cock:
        p.put("head", turn(aim + 6 * cock, 12 * cock, 12 * cock), True)
    lapse = pulse(t, 0.24, 0.32, 0.68, 0.758) if drink else 0
    p.put(
        "jaw",
        turn(
            -(1 - lapse)
            * (
                (5.7 + 4.6 * sin(6 * w + 0.35 * sin(2 * w)))
                * (1 - 0.26 * pulse(t, 0.65, 0.696, 0.739, 0.79))
            )
            if drink
            else 0
        ),
    )
    for s, side in SIDES:
        hind = 0 if s < 0 else 0.5
        front = 0.75 if s < 0 else 0.25
        if run:
            hind = 0.015 if s < 0 else 0.065
            front = 0.53 if s < 0 else 0.615
        duty = 0.275 if run else 0.635 if crawl else 0.588
        h, hl = step(t - hind, duty) if stride else (0, 0)
        phase = (t - front) % 1
        if (walk or crawl) and phase > duty:
            # Faster early swing leaves more time to settle without
            # changing the duration or velocities at either end.
            u = (phase - duty) / (1 - duty)
            phase += (1 - duty) * (0.46 if crawl else 0.6) * u * u * (1 - u) * (1 - u)
        a, al = step(phase, duty) if stride else (0, 0)
        p.put("clavicle" + side, turn(z=s * (3 + 13 * a + s * leap * 9 * pulse(f, 11, 13, 14.6, 16.8))))
        reach = 0.072 if run else 0.068 if walk else 0.062
        hy = -0.009 + reach * h - (0.005 if crawl else 0)
        hz = 0.016 + (0.031 if run else 0.017) * hl
        fy = 0.154 + reach * a
        fz = 0.0311 + (0.031 if run else 0.015) * al
        ankle = -11 * hl
        wrist = 26 - (6 if walk else 11) * al
        fingers = 13 - 9 * al
        pole = 14
        if (walk or crawl) and phase <= duty:
            sink = sin(pi * phase / duty) ** 2
            wrist += 2.1 * sink
            fingers -= 3.2 * sink

        if walk:
            # Begin recovery extension before contact and stagger each shoulder.
            fy -= 0.005 + 0.001 * sin(tau * ((t - front) % 1) - 0.4) * al
        if not stride and not leap:
            release = (
                0.5
                + 0.5 * s * sin(w - 0.2)
                + 0.38 * s * pulse(t, 0.39, 0.54, 0.65, 0.88) * (name == "idle_quad_alert")
            )
            wrist += 1.6 * (release - 0.5)
            fingers += 2.7 * (release - 0.5)

        if run:
            # Roll onto the distal toes, then fold the leg during recovery.
            heel = pulse((t - hind) % 1, 0.191, 0.376, 0.38, 0.55)
            ankle -= 18 * heel
            hz += 0.019 * heel
            hy += (
                0.004 * heel
                - 0.007 * hl
                - 0.003 * pulse((t - hind) % 1, 0.27, 0.347, 0.366, 0.48)
                - 0.009
            )
            # Release the last hind digit before the catching arm extends.
            hz += 0.010 * pulse((t - hind) % 1, 0.265, 0.409, 0.425, 0.52)
            fy += 0.003 * al - 0.009
            fz += 0.007 * pulse((t - front) % 1, 0.71, 0.82, 0.9, 0.98)
        if crawl:
            fy += 0.018 + 0.004 * al
            fz = 0.0311 + 0.012 * al if al else fz
            wrist = 26 - 5 * al if al else wrist
            pole = 22
        if stride:
            # The wrist trails the elbow at release, then the digits open
            # before contact. Preserve the straight path of a loaded paw.
            swing = (phase - duty) / (1 - duty)
            if swing > 0:
                articulation = sin(tau * swing) * al
                wrist += (6 if run else 3) * articulation + 2 * al
                fingers += 3 * al - 7 * articulation
                fy += 0.002 * articulation
        if drink:
            fy = 0.189
        if leap:
            # Keep both feet locked through the crouch. Forelimbs release
            # first and the elbows absorb the landing after the fingers touch.
            hy = curve(
                f,
                (0, -0.009),
                (5, -0.009),
                (7.76 + 0.15 * s, -0.081),
                (14.2 + s * 0.36, -0.005),
                (15, -0.009),
            )
            hz = curve(f, (0, 0.016), (5, 0.016), (8, 0.036), (11.62 + s * 0.14, 0.052), (15, 0.016))
            ankle = curve(f, (0, 0), (5, 0), (8, -16), (10.5, -22), (15, 0))
            fy = curve(f, (0, 0.154), (4, 0.154), (8, 0.205), (10, 0.21), (13, 0.174), (19, 0.174))
            fz = curve(f, (0, 0.0311), (4, 0.0311), (8, 0.057), (10.5, 0.053), (13, 0.0311))
            catch = pulse(f, 13, 14.7 + 0.67 * s, 15.7 + 0.31 * s, 18.5)
            wrist = 26 - 9 * pulse(f, 4, 8, 9, 13) + 3 * catch

            fingers = 13 - 10 * pulse(f, 4, 8, 9, 13) - 2.6 * catch

        paw(p, side, s, False, (s * 0.048, hy, hz), ankle, 7, 8 * hl, pole)
        support_paw(
            p,
            side,
            s,
            (s * (0.059 + 0.007 * al * crawl), fy, fz),
            wrist,
            8 - (5 * al if stride else 0),
            fingers,
            -22 if crawl else -15,
            plant=drink,
        )
    tail(
        p,
        t,
        (-4, -1, 4, 4, -1, -8, -12),
        (0, 6, 10, 9, 2, -5, -9),
        7 if stride else 3 + 2 * cock,
        10 if run else 3 + 7 * leap * pulse(f, 3, 7, 10, 16),
    )
    return p


def climb(bones, t):
    w = tau * t
    p = Pose(bones, 0.142 + 0.002 * sin(2 * w))
    back(
        p,
        (23, -9, -16 + 3 * sin(2 * w), -11 + 4 * sin(2 * w - 0.6)),
        4,
        14,
        7 * sin(w - 0.4),
        0,
        10 * sin(w - 0.26),
    )
    for s, side in SIDES:
        # Claws disengage before the ankle sweeps up. Spread the toes on
        # the return, then hook them back against the same bark plane.
        stride = (t - (0.5 if s > 0 else 0)) % 1
        h, hl = step(stride, 0.56)
        # Keep the tips clear until the upward sweep has finished.
        clearance = 0.006 * pulse(stride, 0.79, 0.905, 0.945, 1)

        release = pulse(stride, 0.56, 0.725, 0.76, 1)
        fold = pulse(stride, 0.605, 0.80, 0.83, 1)
        reach = (t - (0.75 if s < 0 else 0.25)) % 1
        peel = pulse(reach, 0.56, 0.74, 0.80, 1)
        a, al = step(reach, 0.56)
        p.put("clavicle" + side, turn(z=s * (10 + 13 * a)))
        paw(
            p,
            side,
            s,
            False,
            (
                s * (0.083 + 0.006 * hl),
                0.090 - 0.018 * hl - 0.012 * release - clearance,
                0.087 + 0.058 * h + 0.001 * hl,
            ),
            41 - 14 * fold,
            6 + 10 * hl,
            30 - 39 * release,
            23,
        )
        paw(
            p,
            side,
            s,
            True,
            (s * (0.084 - 0.009 * al), 0.107 - 0.023 * al, 0.312 + 0.058 * a),
            109 - 14 * al + 6 * (peel - al),
            5 - 9 * al,
            29 - 36 * peel,
            -41,
        )
    tail(p, t, (46, 60, 71, 79, 86, 90, 93), (0,) * 7, 3, 1.5)
    return p


def feed_grip(p, t, s, side):
    """Opposing pads around a small fruit. Both wrists share the same center."""
    lift = pulse(t, 0.025, 0.323, 0.658, 0.985)
    hold = pulse(t, 0.04, 0.18, 0.81, 0.98)
    regrip = pulse(t, 0.402, 0.463, 0.495, 0.564) if s > 0 else 0.7 * pulse(t, 0.524, 0.578, 0.61, 0.675)
    # The lip reference follows the skull, independent of jaw flexion.
    upper = p.point("head", (0, 0.084, 0.351))
    fruit = Vector((0, 0.147, 0.108)).lerp(upper + Vector((0, 0.0115, -0.0128)), lift)
    fruit.y += 0.016 * sin(lift * pi)
    fruit.z -= 0.0014 * lift * (1 - cos(6 * tau * t + 0.47 * sin(2 * tau * t)))
    target = fruit + Vector(
        (
            s * (0.0391 + 0.0006 * regrip),
            -0.016 + 0.0005 * s - 0.001 * regrip,
            -0.001 - 0.001 * lift + 0.001 * s - 0.002 * regrip,
        )
    )
    pitch = 52 + 5 * lift - 4 * regrip
    wrist = turn(pitch, s * (9 + 2.3 * regrip), s * (45 + lift + 2 * hold - 3 * regrip))
    p.limb(side, True, target, wrist, -18 * s + 4 * sin(lift * pi) + s * 2 * regrip)
    p.put("fingers" + side, turn(26 + 7 * hold - 10 * regrip + 2 * s))
    p.put("thumb" + side, turn(y=s * (9 + 4 * hold - 6 * regrip)))
    return fruit


def seated(bones, name, t):
    w = tau * t
    breath = sin(w) + 0.15 * sin(2 * w + 0.4)
    sleep = name == "sleep_curl"
    groom = name == "groom_give"
    receive = name == "groom_receive"
    eat = name == "forage_eat"
    phee = name == "call_phee"
    trill = name == "call_trill"
    call = pulse(t, 0.07, 0.27, 0.71, 0.97) if phee or trill else 0
    bite = pulse(t, 0.02, 0.3, 0.73, 0.97) if eat else 0
    glance = pulse(t, 0.14, 0.31, 0.56, 0.79) if name == "idle_perch_sit" else 0
    z = 0.050 + 0.00045 * breath + 0.00055 * call
    if sleep:
        z = 0.03455 + 0.00008 * breath
    p = Pose(bones, z)
    lean = 3 + 1.8 * breath if receive else 0.05 * breath if sleep else 0.75 * breath
    spine = (26, -12 + breath, -21, -14 + 1.4 * breath)
    head = -5 + (6 - 2 * ramp(t, 0.31, 0.52)) * glance
    neck = -5
    if sleep:
        spine = (-8, -51 + 1.25 * breath, -81, -104 - 1.1 * breath)
        neck, head = -102, -55
    elif receive:
        spine = (25, -6, 1, -6 + breath)
        neck, head = -13, -19 + 1.5 * breath
    elif groom or eat:
        spine = (26, -16, -32, -25 + 2 * breath)
        neck, head = -20, -25 + 2 * sin(3 * w) - 7 * bite
    elif phee or trill:
        lift = (0.28 if trill else 1 - 0.18 * ramp(t, 0.3, 0.66)) * call
        spine = (26, -12 + 5 * lift, -19 + 10 * lift, -14 + 11 * lift)
        neck = -4 + (4 if trill else 10) * call
        head = -3 + (
            25 * pulse(t, 0.035, 0.24, 0.68, 0.975)
            if phee
            else (6 + 2.6 * sin(5 * w - 0.5) + 1.8 * pulse(t, 0.33, 0.45, 0.46, 0.56)) * call
        )
    back(p, spine, neck, head, lean, 20 * glance + 6 * trill * sin(w), -3 * glance)
    if groom:
        # Track the switch from one picking hand to the other.
        p.put("head", turn(head, 0, 5 * sin(w - 0.31)), True)
    if receive:
        settle = pulse(t, 0.1, 0.39, 0.52, 0.91)
        p.put("chest", turn(-6 + breath - 2 * settle, 8 + 4.5 * settle, 8 + 4 * settle), True)
        p.put("neck", turn(-12, 11, 8), True)
        p.put("head", turn(head, 16 + 4 * pulse(t, 0.19, 0.49, 0.61, 0.98), 11), True)
    if sleep:
        p.put("neck", turn(neck, 21, -13), True)
        p.put("head", turn(head, 37, -26), True)
    p.put(
        "jaw",
        turn(
            -(
                (21 + 1.3 * sin(3 * w) - 2.6 * ramp(t, 0.48, 0.72)) * call
                if phee
                else (7.3 + 4.6 * sin(5 * w + 0.34 * sin(w)) + 1.5 * pulse(t, 0.46, 0.58, 0.67, 0.75))
                * call
                * (1 - 0.21 * ramp(t, 0.713, 0.85))
                if trill
                else bite * ramp(t, 0.25, 0.33) * (5 + 4 * cos(6 * w + 0.47 * sin(2 * w)))
            )
        ),
    )
    for s, side in SIDES:
        p.put("clavicle" + side, turn(z=s * (10 if groom or eat else 5 + 4 * call)))
        if sleep:
            paw(
                p,
                side,
                s,
                False,
                (
                    s * (0.071 if s > 0 else 0.079),
                    -0.007 if s > 0 else -0.015,
                    0.01715 if s > 0 else 0.0227,
                ),
                0,
                20,
                3,
                54,
            )
        elif eat:
            # Tuck the ankles back before turning the toes toward the food.
            paw(p, side, s, False, (s * 0.056, 0.064 + 0.0015 * s, 0.016), 0, -17, 0, 12)
        else:
            paw(p, side, s, False, (s * 0.067, 0.092 + s * 0.002, 0.0158), 0, 6, 0, 14)
        pole = -26
        spread = -9
        if eat:
            feed_grip(p, t, s, side)
            continue
        if groom:
            # A brace, two uneven short pinches, a change of supporting
            # hand, then a slower rake. The two hands never mirror a cycle.
            if s < 0:
                pick = pulse(t, 0.08, 0.14, 0.16, 0.23) + 0.69 * pulse(t, 0.245, 0.295, 0.32, 0.41)
                brace = pulse(t, 0.40, 0.52, 0.85, 0.98)
            else:
                pick = 0.84 * pulse(t, 0.512, 0.583, 0.605, 0.685) + 0.55 * pulse(
                    t, 0.70, 0.77, 0.78, 0.89
                )
                brace = 1 - pulse(t, 0.36, 0.48, 0.84, 0.985)
            pinch = (
                pulse(t, 0.112, 0.184, 0.199, 0.294) + 0.67 * pulse(t, 0.283, 0.343, 0.354, 0.422)
                if s < 0
                else 0.86 * pulse(t, 0.54, 0.62, 0.64, 0.72) + 0.59 * pulse(t, 0.737, 0.814, 0.83, 0.93)
            )
            target = (
                s * (0.025 - 0.006 * brace - 0.017 * pick),
                0.143 + 0.006 * brace + 0.011 * pick - 0.006 * pinch,
                0.148 - 0.008 * brace + 0.006 * pick + 0.003 * s * sin(w - 0.6),
            )
            pitch = 61 + 6 * pick - 4 * brace + 3 * pinch
            curl = 11 + 25 * pinch + 4 * brace
            spread = -18 - 7 * pick
            pole = -18
        elif sleep:
            target = (s * 0.048, 0.162 + 0.008 * s, 0.02786)
            pitch, curl = 39, 6
            spread = -18
        else:
            adjust = (
                pulse(t, 0.19, 0.362, 0.565, 0.84)
                if s > 0 and name == "idle_perch_sit"
                else 0.2 * glance
            )
            if receive:
                target = (
                    s * 0.065,
                    0.059
                    + 0.003 * s
                    - (0.008 * settle if s > 0 else 0.004 * pulse(t, 0.27, 0.55, 0.65, 0.94)),
                    0.104 - 0.001 * s + (0.001 * breath - 0.007 * settle if s > 0 else 0),
                )
            else:
                target = (
                    s * 0.065,
                    0.062 + s * 0.001 + 0.006 * adjust,
                    0.098
                    - 0.002 * s
                    + 0.006 * adjust
                    + 0.0009 * sin(w + 0.8 * s)
                    + 0.002 * trill * call,
                )
            rest = sin(w - 0.77 * s)
            pitch, curl = 18 + 5 * adjust + 1.4 * rest, 10 + 4 * adjust + 1.9 * sin(w - 0.83 * s - 0.42)
            spread -= 2 * adjust
            if name == "idle_perch_sit" and s < 0:
                curl -= 5 + 3 * glance
                pitch -= 6 + 4 * glance
            if receive and s < 0:
                pitch -= 3 * pulse(t, 0.19, 0.48, 0.69, 0.94)
            if receive and s > 0:
                curl -= 5 * settle
        paw(p, side, s, True, target, pitch, spread, curl, pole)
    if sleep:
        tail(p, t, (3, -8, -9, -4, 4, 10, 14), (32, 74, 115, 153, 176, 201, 237), 0.3)
    elif name == "idle_perch_sit":
        tail(p, t, (8, 25, 48, 69, 78, 81, 78), (0,) * 7, 9, 3)
    else:
        tail(p, t, (-4, -6, -4, -5, 3, 7, 11), (12, 30, 51, 70, 87, 104, 122), 3, 1.5)
    return p


def marmoset(bones, name, t):
    if name == "climb_vertical":
        p = climb(bones, t)
    elif name in (
        "walk_quad",
        "run_bound",
        "leap_hop",
        "crawl_low_petdoor",
        "idle_quad_alert",
        "drink_lap",
    ):
        p = four_feet(bones, name, t)
    else:
        p = seated(bones, name, t)
    for s, side in SIDES:
        fan = pulse(t, 0.012, 0.154, 0.64, 0.95) if name == "call_phee" else 0
        tuck = name in ("groom_receive", "sleep_curl")
        flick = (
            pulse(t, 0.40, 0.49, 0.5, 0.6)
            if name == "call_trill"
            else pulse(t, 0.49, 0.54, 0.55, 0.62)
            if name in ("idle_quad_alert", "idle_perch_sit")
            else 0
        )
        p.put(
            "ear" + side,
            turn(
                z=s
                * (
                    (18 - (3 * ramp(t, 0.36, 0.62) if s > 0 else 0)) * fan
                    - 14 * tuck
                    + flick * (7 + 4 * s)
                )
            ),
        )
        p.put("tuft" + side, turn(y=s * (21 * fan - 17 * tuck + 6 * flick + 1.5 * sin(tau * t))))
    return p


def boot(u, up):
    """Roll the sole around its heel or the toe pad in the +Y bind pose."""
    heel = 15 * pulse(u, 0.365, 0.56, 0.62, 0.81)
    toe = 9 * (1 - ramp(u, 0, 0.107) + ramp(u, 0.865, 1))
    pitch = toe - heel
    curl = 0.8 * heel
    a = radians(pitch)
    b = radians(pitch + curl)
    # Lowest support vertices measured relative to the ankle and toe joints.
    clearance = max(
        0.08 * cos(a) + 0.057 * sin(a), 0.05 * cos(a) - 0.15 * sin(a) + 0.03 * cos(b) - 0.055 * sin(b)
    )
    # Move the ankle about the support vertex as the boot rolls.
    if pitch >= 0:
        travel = 0.057 * (1 - cos(a)) + 0.08 * sin(a)
    else:
        travel = 0.15 * (cos(a) - 1) + 0.05 * sin(a) + 0.055 * (cos(b) - 1) + 0.03 * sin(b)
    return clearance + 0.045 * up, pitch, curl, travel


def caregiver(bones, name, t):
    walk = name == "cg_walk"
    kneel = name == "cg_kneel_idle"
    wave = name == "cg_wave_call"
    w = tau * t
    breath = sin(w - 0.35) + 0.13 * sin(2 * w + 0.25)
    shift = sin(w + 0.34)
    lift = pulse(t, 0.035, 0.30, 0.689, 0.994) if wave else 0
    swing = sin(2.6 * w - 0.6) * pulse(t, 0.18, 0.32, 0.72, 0.85) if wave else 0
    z = 0.933 + 0.0008 * breath
    if walk:
        z = 0.9275 - 0.0065 * cos(2 * (w + 0.17 * tau) - 0.8)
    if kneel:
        z = 0.4826
    p = Pose(bones, z)
    twist = -4 * cos(w + 0.17 * tau) if walk else 0 if kneel else 1.65 * shift
    roll = 2.3 * sin(w + 0.17 * tau) if walk else -0.63 if kneel else 0.74 * shift
    lean = -12 if kneel else -3 if walk else -1
    back(
        p,
        (0, lean * 0.6, lean, lean + 1.15 * breath),
        -16 if kneel else -3,
        -24 + 1.65 * breath if kneel else -3 - 6 * lift,
        roll,
        -6 * lift,
        twist,
    )
    if walk:
        # Carry the rib cage toward the stance leg without translating the root.
        weight = -3.5 * sin(w + 0.17 * tau - 0.21)
        p.put("spine_01", turn(lean * 0.6, weight, twist * 0.35), True)
        p.put("spine_02", turn(lean, weight, -twist * 0.35), True)
        p.put("chest", turn(lean + 0.65 * breath, weight * 0.81, -twist), True)
        p.put("upper_chest", turn(lean + 0.65 * breath, weight * 0.55, -twist), True)
        p.put("neck", turn(-3, weight * 0.21), True)
        p.put("head", turn(-3, weight * 0.12), True)
    else:
        p.put("spine_01", turn(lean * 0.6, roll * 0.7 + 1.6 * shift, twist * 0.45), True)
        # Re-evaluate all children in the new frame before the arm solve.
        p.put("spine_02", turn(lean, roll + 1.4 * shift, -twist * 0.35), True)
        p.put("chest", turn(lean + 1.15 * breath, 1.25 * shift, -twist), True)
        settle = 1.5 + 1.05 * sin(w - 0.6) if name == "cg_idle" else 0
        p.put(
            "upper_chest",
            turn(lean + 1.15 * breath, 1.2 * sin(w + 0.09) - 3.5 * lift + settle, -twist - 0.8 * settle),
            True,
        )
        p.put("neck", turn(-16 if kneel else -3, 0.8 * sin(w + 0.13), -2 * lift), True)
        p.put(
            "head",
            turn(-24 + 1.65 * breath if kneel else -3 - 6 * lift, sin(w - 0.08) - 3 * lift, -6 * lift),
            True,
        )
    for s, side in SIDES:
        u = (t + 0.17 - (0 if s < 0 else 0.5)) % 1
        stride, up = step(u, 0.61) if walk else (0, 0)
        if kneel:
            p.limb(side, False, (s * 0.155, -0.323, 0.1465), turn(-129, 0, -s * 7), s * 4)
            p.put("toes" + side, turn(10))
        else:
            height, pitch, curl, travel = boot(u, up) if walk else (0.08, 0, 0, 0)
            ankle = (
                s * 0.099,
                0.393 * stride - (-0.003 if walk else 0.014) - travel + 0.029 * s * (not walk),
                height,
            )
            p.limb(side, False, ankle, turn(pitch, 0, -s * 5))
            p.put("toes" + side, turn(curl))
        wave_arm = lift if s > 0 else 0
        p.put("clavicle" + side, turn(z=s * (3 + 5 * wave_arm)))
        follow = 0
        if kneel:
            p.limb(
                side,
                True,
                (
                    s * 0.225,
                    0.387 + 0.027 * s + (0.011 + 0.005 * s) * sin(w - 0.38 * s),
                    0.605 + 0.053 * s + (0.011 if s > 0 else 0.007) * sin(w - 0.5 * s),
                ),
                turn(y=s * (42 + 4 * sin(w - 0.62 - 0.4 * s)))
                @ turn(58 + 3 * sin(w - 0.8 * s), 0, s * 12),
                -s * 18,
            )
        else:
            pendulum = -14 * cos(tau * u - 0.3) if walk else s * 1.25 * sin(w - 0.45 * s) - 1.7 * s
            follow = sin(2.6 * w - 0.13) * pulse(t, 0.23, 0.37, 0.72, 0.86) if s > 0 and wave else 0
            p.put(
                "upperarm" + side,
                turn(
                    -8 + pendulum + 63 * wave_arm,
                    s
                    * (
                        9
                        - 39 * wave_arm
                        + 4 * follow
                        + ((3.9 if s < 0 else 2.4) if name == "cg_idle" else 0)
                    ),
                    s * (6 - 35 * wave_arm - 7 * follow),
                ),
            )
            p.put(
                "forearm" + side,
                turn(
                    12
                    + (
                        3.1 + 5 * sin(tau * u - 0.42)
                        if walk
                        else 2 * s + 1.3 * sin(w - 0.65 + (0.85 * s if name == "cg_idle" else 0))
                    )
                    + 89 * wave_arm
                    + 4 * follow
                ),
            )
            ease = sin(w - 0.35 * s) if name == "cg_idle" else 0
            lag = sin(tau * u - 0.44) if walk else 0.32 * ease
            wrist = p.world["forearm" + side] @ turn(
                -5 + 2 * ease - 4.6 * lag, s * 2 * lag, s * 1.3 * lag
            )
            if wave_arm:
                # Wave from the wrist with the palm out and the elbow leading.
                greeting = turn(y=19 * swing) @ turn(164 + 4 * follow, 0, -96 - 8 * swing)
                wrist = wrist.slerp(greeting, 0.86 * wave_arm * (1 - 0.46 * ramp(t, 0.715, 0.94)))
            p.put("hand" + side, wrist, True)
        bend = 14 - 3 * s if kneel else 16 + 2 * s
        trail = sin(tau * u - 0.77) if walk else sin(w - 0.74 * s - 0.37)
        bend += 2 * trail
        if walk:
            bend += 7 + 4 * cos(tau * u - 0.5) ** 2
        if name == "cg_idle" and s < 0:
            bend += 6 + 2 * breath
        if wave_arm:
            bend += 4 * pulse(t, 0.74, 0.835, 0.88, 1)
        p.put(
            "fingers" + side,
            turn(bend - (bend - 2) * wave_arm + 1.6 * breath + 5 * follow**2 * wave_arm),
        )
        relax = 3 * sin(w - 0.8) if kneel and s < 0 else 1.6 * trail * (1 - wave_arm)
        p.put("index" + side, turn(9 + 6 * walk - 8 * wave_arm + relax))
        p.put("index_tip" + side, turn(9 + 4 * walk - 8 * wave_arm))
        p.put(
            "thumb" + side, turn(y=-s * (12 - 9 * wave_arm - relax + 3 * wave_arm * ramp(t, 0.7, 0.82)))
        )
        p.put("thumb_tip" + side, turn(y=-s * 6))
    return p
