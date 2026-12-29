# SPDX-License-Identifier: Apache-2.0
"""Offline contact regressions for the Sanctuary hero rigs. No runtime imports."""

import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel


def sample_body(assets, model, clip, *, mouth=False):
    """Skin the hero in a temporary stage. Measurements use dominant joint groups in mm."""
    stage = Usd.Stage.CreateInMemory()
    stage.SetTimeCodesPerSecond(30)
    hero = stage.DefinePrim("/Hero")
    hero.GetReferences().AddReference(str(assets / (model + ".usdc")), "/root")
    action = stage.DefinePrim("/Action")
    action.GetReferences().AddReference(str(assets / "animations" / clip["file"]))
    (skel,) = [UsdSkel.Skeleton(p) for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton)]
    suffix = "head_mesh" if mouth else "_Body"
    (mesh,) = [
        UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and p.GetName().endswith(suffix)
    ]
    names = [j.split("/")[-1] for j in skel.GetJointsAttr().Get()]
    UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([action.GetPath()])
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(skel.GetPrim().GetParent()), Usd.PrimDefaultPredicate)
    query = cache.GetSkelQuery(skel)
    assert query.GetAnimQuery().GetPrim() == action
    skin = cache.GetSkinningQuery(mesh.GetPrim())
    bind = UsdSkel.BindingAPI(mesh.GetPrim())
    count = len(mesh.GetPointsAttr().Get())
    indices, weights = [
        np.asarray(p.ComputeFlattened()).reshape(count, -1)
        for p in (bind.GetJointIndicesPrimvar(), bind.GetJointWeightsPrimvar())
    ]
    labels = np.array(names)[indices[np.arange(count), weights.argmax(axis=1)]]
    groups = {
        side + tag: np.isin(labels, [n + "_" + side for n in stems])
        for side in ("L", "R")
        for tag, stems in (
            ("H", ("foot", "toes")),
            ("F", ("hand", "thumb", "fingers")),
            ("K", ("thigh", "shin")),
        )
    }
    if mouth:
        # Select lip edges by material and geometry, independent of vertex order.
        (oral,) = [
            UsdGeom.Subset(p) for p in mesh.GetPrim().GetChildren() if p.GetName().endswith("_oral")
        ]
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        ids = np.unique(faces[np.asarray(oral.GetIndicesAttr().Get())])
        xyz = np.asarray(mesh.GetPointsAttr().Get())
        middle = ids[np.abs(xyz[ids, 0]) < 1e-5]
        assert len(middle) > 1
        groups = {"lips": middle[np.argsort(xyz[middle, 2])[[0, -1]]]}
    else:
        for side in ("L", "R"):
            for joint in ("hand", "fingers", "foot", "toes"):
                groups[side + joint] = labels == joint + "_" + side
    samples = {key: [] for key in groups}
    for f in range(clip["frame_count"]):
        pts = mesh.GetPointsAttr().Get()
        assert skin.ComputeSkinnedPoints(query.ComputeSkinningTransforms(f), pts, f)
        xyz = np.asarray(pts) * 1000
        for k, mask in groups.items():
            samples[k].append(xyz[mask])
    return {k: np.array(v) for k, v in samples.items()}


def check(assets):
    data = json.loads((assets / "animations/manifest.json").read_text())
    clips = {c["name"]: c for c in data["clips"]}

    def sample(name):
        return sample_body(
            assets, "caregiver" if name.startswith("cg_") else "marmoset_momo", clips[name]
        )

    def height(body, k):
        return body[k][:, :, 2].min(axis=1)

    for name in ("call_phee", "call_trill"):
        lips = sample_body(assets, "marmoset_momo", clips[name], mouth=True)["lips"]
        aperture = np.linalg.norm(lips[:, 1] - lips[:, 0], axis=1)
        assert max(aperture[0], aperture[-1]) < 1.5
        if name == "call_phee":
            assert aperture[10:25].min() > 10
        else:
            peaks = (aperture[1:-1] > aperture[2:]) & (aperture[1:-1] > aperture[:-2])
            assert np.count_nonzero(peaks & (aperture[1:-1] > 5)) >= 3
        print(f"{name} center lip separation {aperture.min():.2f}–{aperture.max():.2f} mm")

    meal = sample("forage_eat")
    for side, sign in (("L", -1), ("R", 1)):
        # Distances from the midline in the character's +Y forward frame.
        for base, tip in (("hand", "fingers"), ("foot", "toes")):
            inward = sign * (
                meal[side + base][:, :, 0].mean(axis=1) - meal[side + tip][:, :, 0].mean(axis=1)
            )
            print(f"Food {side} {tip} min inward displacement {inward.min():.2f} mm")
            assert inward.min() > (8 if base == "hand" else 3)
        assert abs(height(meal, side + "H")).max() < 1

    walk_quad = sample("walk_quad")
    for side, start in (("L", 1), ("R", 12)):
        # Follow the same distal vertex, not a changing minimum or the thumb.
        fingers = walk_quad[side + "fingers"][start : start + 7]
        toe = walk_quad[side + "toes"][start : start + 7]
        finger_tip = fingers[:, fingers[0, :, 2].argmin()]
        toe_tip = toe[:, toe[0, :, 2].argmin()]
        assert np.max(abs(finger_tip[:, 2])) < 1
        slip = np.diff(finger_tip[:, 1] - toe_tip[:, 1])
        assert abs(slip).max() < 0.35
        print(f"Walk {side} max midstance relative slip {abs(slip).max():.3f} mm/frame")

    drink = sample("drink_lap")
    for side in ("L", "R"):
        # Follow the same loaded vertex through the glance and return.
        paw = drink[side + "F"]
        pad = paw[:, paw[0, :, 2].argmin()]
        drift = np.linalg.norm(np.ptp(pad[:, :2], axis=0))
        assert drift < 0.35
        assert np.max(abs(height(drink, side + "F"))) < 1
        print(f"Drinking {side} pad travel bounds {drift:.3f} mm")

    hop = sample("leap_hop")
    for side in ("L", "R"):
        hind = hop[side + "H"]
        sole = hind[0, :, 2] < 0.1
        assert sole.any()
        drift = np.linalg.norm(hind[:5, sole, :2] - hind[0, sole, :2], axis=2).max()
        assert drift < 1, drift
        front = height(hop, side + "F")
        rear = height(hop, side + "H")
        assert front[12] > 2 and abs(front[13]) < 1 and rear[13] > 5 and abs(rear[15]) < 1
        # A correct touchdown frame alone can hide a one-frame drop.
        assert rear[12] > rear[13] > rear[14] > 1
        assert np.max(np.abs(np.diff(rear[12:16]))) < 10
        print(
            f"Hop {side} crouch drift {drift:.3f} mm, landing fore F13 then hind F15, "
            f"hind clearance F12–15 {rear[12:16].round(2)} mm"
        )

    sleep = sample("sleep_curl")
    for k in ("LH", "RH", "LF", "RF"):
        error = abs(height(sleep, k)).max()
        assert error < 1
        print(f"Sleep {k} max support error {error:.2f} mm")

    run = sample("run_bound")
    lowest = np.minimum.reduce([height(run, k) for k in ("LH", "RH", "LF", "RF")])
    assert lowest.min() > -1 and np.count_nonzero(lowest > 4) >= 2
    print(f"Bound suspension {lowest.max():.2f} mm")

    crawl = sample("crawl_low_petdoor")
    climb = sample("climb_vertical")
    for k in ("LH", "RH", "LF", "RF"):
        z = height(crawl, k)
        assert z.min() > -1 and 4 < z.max() < 18
        reach = climb[k][:, :, 1].max(axis=1)
        assert 136 < reach.max() < 143 and reach.max() - reach.min() > 10
        print(f"{k} crawl lift {z.max():.2f} mm, climb reach {reach.max():.2f} mm")

    # Follow one distal claw on each side through the end of recovery.
    # At the grip plane it should already be carrying load down the trunk.
    for side, stance in (("L", 2), ("R", 17)):
        toes = climb[side + "toes"]
        tip = toes[stance, :, 1].argmax()
        depth, height_mm = toes[:, tip, 1:].T
        step_z = np.diff(height_mm)
        loaded = depth[1:] > 138.9
        assert loaded.sum() >= 10 and step_z[loaded].max() <= 0
        print(f"Climb {side} max upward reach depth {depth[1:][step_z > 5].max():.2f} mm")

    walk = sample("cg_walk")
    support = np.minimum(height(walk, "LH"), height(walk, "RH"))
    assert abs(support).max() < 1
    print(f"Caregiver walk max support error {abs(support).max():.2f} mm")
    kneel = sample("cg_kneel_idle")
    for k in ("LK", "RK"):
        z = height(kneel, k)
        assert abs(z).max() < 1
        print(f"Kneeling {k} max error {abs(z).max():.2f} mm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", type=Path, default=Path(__file__).resolve().parents[1] / "assets/generated"
    )
    check(parser.parse_args().assets.resolve())
