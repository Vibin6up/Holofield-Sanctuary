# SPDX-License-Identifier: Apache-2.0
"""Offline contact regressions for the Sanctuary hero rigs. No runtime imports."""

import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel


def sample_body(assets, model, clip):
    """Skin the hero in a temporary stage. Measurements use dominant joint groups in mm."""
    stage = Usd.Stage.CreateInMemory()
    stage.SetTimeCodesPerSecond(30)
    hero = stage.DefinePrim("/Hero")
    hero.GetReferences().AddReference(str(assets / (model + ".usdc")), "/root")
    action = stage.DefinePrim("/Action")
    action.GetReferences().AddReference(str(assets / "animations" / clip["file"]))
    (skel,) = [UsdSkel.Skeleton(p) for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton)]
    (mesh,) = [
        UsdGeom.Mesh(p)
        for p in stage.Traverse()
        if p.IsA(UsdGeom.Mesh) and p.GetName().endswith("_Body")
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
        assert 136 < reach.max() < 143 and reach.max() - reach.min() > 7
        print(f"{k} crawl lift {z.max():.2f} mm, climb reach {reach.max():.2f} mm")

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
