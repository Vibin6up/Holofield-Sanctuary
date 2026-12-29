# SPDX-License-Identifier: Apache-2.0
"""Sanctuary action choreography. Angles in degrees in the neutral armature frame.

All targets are in meters, relative to a stationary ground origin. The bones
are never translated to reach targets. Only the pelvis has a location curve.
"""

from math import acos, atan2, cos, degrees, hypot, radians, sin, tau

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
    return 0.5 + (f * f * (3 - 2 * f) - u) / duty, sin(f * 3.141592653589793) ** 2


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
        self.world[name] = rotation if absolute else frame @ rotation
        self.local[name] = frame.inverted() @ rotation if absolute else rotation

    def point(self, name, point):
        return self.pos[name] + self.world[name] @ (Vector(point) - self.base[name])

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
        if arm:
            angle = min(131, angle)
        hinge = turn(angle)
        src = v + hinge @ w
        # Resolve the sagittal rotation before the lateral correction. This
        # keeps the bend plane stable as the wrist passes above the shoulder.
        pitch = degrees(atan2(dst.y, -dst.z) - atan2(src.y, -src.z))
        swing = turn(pitch)
        align = (swing @ src).rotation_difference(dst)
        self.put(a, Quaternion(dst.normalized(), radians(pole)) @ align @ swing, True)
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


def four_feet(bones, name, t):
    w = t * tau
    walk = name == "walk_quad"
    run = name == "run_bound"
    crawl = name == "crawl_low_petdoor"
    leap = name == "leap_hop"
    drink = name == "drink_lap"
    look = pulse(t, 0.31, 0.42, 0.48, 0.61) if drink else 0
    cock = pulse(t, 0.27, 0.40, 0.52, 0.77) if name == "idle_quad_alert" else 0
    gather = pulse(t, 0.00, 0.19, 0.21, 0.37) if leap else 0
    fly = pulse(t, 0.21, 0.39, 0.59, 0.79) if leap else 0
    land = pulse(t, 0.56, 0.75, 0.79, 1) if leap else 0
    stride = walk or crawl or run
    twist = (4 if walk else 3 if crawl else 0) * sin(w)
    roll = (1.6 if stride else 0.7) * sin(w)
    z = 0.117 + 0.002 * sin(w)
    spine = (-52, -74, -88, -93)
    if walk:
        z = 0.115 - 0.002 * cos(2 * w)
    if crawl:
        z = 0.083 - 0.002 * cos(2 * w)
        spine = (-44, -72, -90, -95)
    if run:
        pump = sin(w - 0.45)
        z = 0.109 + 0.006 * pump
        spine = (-50 + 10 * pump, -73 - 6 * pump, -89 - 7 * pump, -92 + 3 * pump)
    if leap:
        z = 0.117 - 0.024 * gather + 0.009 * fly - 0.014 * land
        spine = (
            -52 + 10 * gather - 9 * fly,
            -74 - 7 * fly,
            -88 + 9 * gather - 7 * land,
            -93 - 7 * gather - 5 * land,
        )
    if drink:
        z = 0.098 + 0.002 * sin(w)
        spine = (-59, -86 + 5 * look, -110 + 16 * look, -119 + 23 * look)
    p = Pose(bones, z)
    neck = -51
    aim = -8
    if drink:
        neck = -84 + 37 * look
        aim = -57 + 56 * look + 1.6 * sin(6 * w)
    back(p, spine, neck, aim + 6 * cock, roll, 12 * cock - 13 * look, twist)
    if cock:
        p.put("head", turn(aim + 6 * cock, 12 * cock, 12 * cock), True)
    p.put("jaw", turn(-(1 - look) * (6 + 5 * sin(6 * w)) if drink else 0))
    for s, side in SIDES:
        # Contacts at 0, .25, .50, .75 in LH, RF, RH, LF order.
        hind = 0 if s < 0 else 0.5
        front = 0.75 if s < 0 else 0.25
        if run:
            hind = 0 if s < 0 else 0.055
            front = 0.46 if s < 0 else 0.57
        duty = 0.43 if run else 0.7 if crawl else 0.63
        h, hl = step(t - hind, duty) if stride else (0, 0)
        f, fl = step(t - front, duty) if stride else (0, 0)
        p.put("clavicle" + side, turn(z=s * (3 + f * 13)))
        reach = 0.084 if run else 0.07 if walk else 0.063
        hy = -0.005 + reach * h - 0.048 * fly + 0.022 * gather + 0.02 * land
        hz = (
            0.016
            + (0.033 if run else 0.024) * hl
            + 0.025 * fly
            + 0.015 * pulse(t, 0.52, 0.65, 0.68, 0.85) * leap
        )
        fy = 0.153 + reach * f + 0.034 * fly + 0.015 * land
        fz = 0.0311 + (0.028 if run else 0.021) * fl + 0.027 * fly
        if crawl:
            fy += 0.018 + 0.012 * fl
            fz += 0.019 * fl
        if drink:
            fy += 0.049
        paw(p, side, s, False, (s * 0.047, hy, hz), -14 * hl - 18 * fly, 7, 8 * hl, 32 if crawl else 12)
        paw(
            p,
            side,
            s,
            True,
            (s * 0.058, fy, fz),
            26 - 14 * fl - 10 * fly,
            8,
            13 - 13 * fl,
            -31 if crawl else -15,
        )
    tail(
        p,
        t,
        (-4, -1, 4, 4, -1, -8, -12),
        (0, 6, 10, 9, 2, -5, -9),
        7 if stride else 3,
        11 if run else 3 + 7 * fly,
    )
    return p


def climb(bones, t):
    p = Pose(bones, 0.142 + 0.003 * sin(2 * tau * t))
    back(p, (-9, -8, -6, -4), 6, 15, 2 * sin(tau * t), 0, 4 * sin(tau * t))
    for s, side in SIDES:
        h, hl = step(t - (0.5 if s > 0 else 0), 0.63)
        f, fl = step(t - (0.75 if s < 0 else 0.25), 0.63)
        p.put("clavicle" + side, turn(z=s * (8 + 8 * f)))
        paw(p, side, s, False, (s * 0.081, 0.083 - 0.022 * hl, 0.111 + 0.086 * h), 32, 6, 39, 52)
        paw(p, side, s, True, (s * 0.088, 0.102 - 0.026 * fl, 0.323 + 0.09 * f), 103, 5, 30, -57)
    tail(p, t, (46, 60, 71, 79, 86, 90, 93), (0,) * 7, 3, 1.5)
    return p


def seated(bones, name, t):
    w = tau * t
    breath = sin(w)
    sleep = name == "sleep_curl"
    groom = name == "groom_give"
    receive = name == "groom_receive"
    eat = name == "forage_eat"
    phee = name == "call_phee"
    trill = name == "call_trill"
    call = pulse(t, 0.06, 0.27, 0.71, 0.97) if phee or trill else 0
    bite = pulse(t, 0.02, 0.3, 0.73, 0.97) if eat else 0
    glance = pulse(t, 0.14, 0.31, 0.56, 0.79) if name == "idle_perch_sit" else 0
    z = (0.039 if receive else 0.032) + 0.0006 * breath
    if phee:
        z += 0.012 * call
    if sleep:
        z = 0.054 + 0.0008 * breath
    p = Pose(bones, z)
    lean = 5 * breath if receive else 0
    spine = (-14, -15 + breath, -14, -10 + 1.4 * breath)
    head = -5 + 5 * glance
    neck = -4
    if sleep:
        spine = (-47, -60 + breath, -77, -106 + breath)
        neck, head = -110, -63
    elif receive:
        spine = (4, 8, 5, -2 + breath)
        neck, head = -12, -21 + 2 * breath
    elif groom or eat:
        spine = (-14, -23, -25, -23 + 2 * breath)
        neck, head = -19, -27 + 2 * sin(3 * w) - 7 * bite
    elif phee or trill:
        spine = (-12, -13 + 6 * call, -11 + 6 * call, -9 + 6 * call)
        neck, head = -2 + 9 * call, -3 + (24 if phee else 9) * call
    back(p, spine, neck, head, lean, 20 * glance + 6 * trill * sin(w), 0)
    if receive:
        p.put("head", turn(head, 14 + lean, 10), True)
    p.put(
        "jaw",
        turn(
            -(
                (19 + 1.1 * sin(3 * w)) * call
                if phee
                else (6 + 4 * sin(5 * w)) * call
                if trill
                else bite * (6 + 5 * cos(6 * w))
            )
        ),
    )
    for s, side in SIDES:
        p.put("clavicle" + side, turn(z=s * (10 if groom or eat else 3)))
        paw(
            p,
            side,
            s,
            False,
            (s * (0.069 if sleep else 0.06), 0.047 if sleep else 0.086, 0.016),
            0,
            15,
            0,
            47 if sleep else 22,
        )
        wave = s * sin(2 * w)
        if eat:
            snout = p.point("head", (s * 0.018, 0.078, 0.344))
            start = Vector((s * 0.033, 0.125, 0.092))
            end = snout + Vector((s * 0.006, -0.018, -0.024 + 0.002 * cos(6 * w)))
            target = start.lerp(end, bite) + Vector((0, 0.03 * sin(bite * 3.14159265), 0))
            pitch = 56 + 43 * bite
            curl = 18 + 12 * bite
        elif groom:
            target = (s * (0.031 + 0.009 * wave), 0.157 + 0.01 * wave, 0.135 + 0.019 * s * cos(2 * w))
            pitch = 53 + 15 * wave
            curl = 17 + 16 * s * sin(2 * w - 0.9)
        elif sleep:
            target = (s * 0.073, 0.16, 0.032)
            pitch, curl = 26, 13
        else:
            target = (s * 0.05, 0.078 + 0.004 * wave, 0.085 + 0.006 * wave + 0.013 * call)
            pitch, curl = 14, 8
        paw(p, side, s, True, target, pitch, -12, curl, -32)
    if sleep:
        tail(p, t, (31, 9, -4, -4, 6, 10, 14), (34, 78, 123, 158, 177, 202, 238), 1)
    elif name == "idle_perch_sit":
        tail(p, t, (8, 25, 48, 69, 78, 81, 78), (0,) * 7, 9, 3)
    else:
        tail(p, t, (-6, -9, -5, -5, 3, 7, 11), (12, 30, 51, 70, 87, 104, 122), 3, 1.5)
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
        fan = pulse(t, 0.04, 0.23, 0.7, 1) if name == "call_phee" else 0
        tuck = name in ("groom_receive", "sleep_curl")
        flick = (
            pulse(t, 0.49, 0.54, 0.55, 0.62)
            if name in ("idle_quad_alert", "idle_perch_sit", "call_trill")
            else 0
        )
        p.put("ear" + side, turn(z=s * (14 * fan - 14 * tuck + flick * (7 + 4 * s))))
        p.put("tuft" + side, turn(y=s * (16 * fan - 17 * tuck + 6 * flick + 1.5 * sin(tau * t))))
    return p


def caregiver(bones, name, t):
    walk = name == "cg_walk"
    kneel = name == "cg_kneel_idle"
    wave = name == "cg_wave_call"
    w = tau * t
    breath = sin(w)
    lift = pulse(t, 0.03, 0.31, 0.72, 0.99) if wave else 0
    swing = sin(2 * w - 1.1) * pulse(t, 0.2, 0.33, 0.71, 0.84) if wave else 0
    z = 0.935 + 0.002 * breath
    if walk:
        z = 0.914 - 0.013 * cos(2 * w - 0.68)
    if kneel:
        z = 0.4855 + 0.002 * breath
    p = Pose(bones, z)
    twist = -4 * cos(w) if walk else 1.5 * breath
    roll = 2 * breath if walk else 1.1 * breath
    lean = -12 if kneel else -4 if walk else -1
    back(
        p,
        (0, lean * 0.6, lean, lean + 1.1 * breath),
        -16 if kneel else -3,
        -24 + 2 * breath if kneel else -3 - 7 * lift,
        roll,
        -6 * lift,
        twist,
    )
    for s, side in SIDES:
        u = (t - (0 if s < 0 else 0.5)) % 1
        stride, up = step(u, 0.61) if walk else (0, 0)
        if kneel:
            p.limb(side, False, (s * 0.159, -0.323, 0.1465), turn(-129, 0, -s * 7), s * 4)
            p.put("toes" + side, turn(10))
        else:
            heel = 12 * pulse(u, 0.36, 0.54, 0.61, 0.8) if walk else 0
            toe = 7 * (1 - ramp(u, 0, 0.11) + ramp(u, 0.87, 1)) if walk else 0
            ankle = (
                s * 0.107,
                0.425 * stride - 0.014 + 0.034 * s * (not walk),
                0.08 + 0.061 * up + 0.0036 * heel + 0.0012 * toe,
            )
            p.limb(side, False, ankle, turn(toe - heel, 0, -s * 5))
            p.put("toes" + side, turn(heel * 0.8))
        wave_arm = lift if s > 0 else 0
        p.put("clavicle" + side, turn(z=s * (3 + 5 * wave_arm)))
        if kneel:
            p.limb(
                side,
                True,
                (s * 0.244, 0.385 + 0.01 * breath, 0.63 + 0.019 * s * breath),
                turn(48, 0, -s * 28),
                -s * 16,
            )
        else:
            pendulum = -13 * cos(tau * u - 0.3) if walk else s * 1.5 * breath
            # Shoulder raises first, wrist follows the elbow into the wave.
            p.put("upperarm" + side, turn(-7 + pendulum + 65 * wave_arm, s * (9 - 32 * wave_arm), s * 6))
            p.put("forearm" + side, turn(10 + 3 * walk * sin(tau * u) + 96 * wave_arm))
            p.put(
                "hand" + side, turn(-3 + 5 * wave_arm, (24 * swing if s > 0 else 0), -s * wave_arm * 34)
            )
        p.put("fingers" + side, turn(9 - 7 * wave_arm + 2 * breath))
        p.put("index" + side, turn(5 - 5 * wave_arm))
        p.put("index_tip" + side, turn(6 - 6 * wave_arm))
        p.put("thumb" + side, turn(y=-s * (11 - 8 * wave_arm)))
        p.put("thumb_tip" + side, turn(y=-s * 5))
    return p
