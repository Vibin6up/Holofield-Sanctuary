# SPDX-License-Identifier: Apache-2.0
"""Build the complete Sanctuary library in Blender and package standalone USD clips.

Run with .venv-sanctuary/bin/python scripts/export_animation_library.py.
Use --assets to point to a generated directory containing the two hero rigs.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
import sys

from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rigs.skeleton_schema import MARMOSET_BONES, CAREGIVER_BONES  # noqa: E402

RIGS = {"marmoset": ("marmoset_momo", MARMOSET_BONES), "caregiver": ("caregiver", CAREGIVER_BONES)}
EYES = {"eye_L", "eye_R"}


def skeleton(assets, species):
    base, bones = RIGS[species]
    stage = Usd.Stage.Open(str(assets / (base + ".usdc")))
    (skel,) = [UsdSkel.Skeleton(p) for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton)]
    paths = {}
    for b in bones:
        paths[b.name] = paths[b.parent] + "/" + b.name if b.parent else b.name
    joints = skel.GetJointsAttr().Get()
    assert len(joints) == len(bones) and set(joints) == set(paths.values())
    rest = UsdSkel.DecomposeTransforms(skel.GetRestTransformsAttr().Get())
    assert abs(rest[0][0][2] - bones[0].head[2]) < 1e-6, "Expected unit-scale reference rig"
    return joints, rest


def write_clip(path, clip, rig):
    joints, (offsets, bind, scale) = rig
    names = [j.split("/")[-1] for j in joints]
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1)
    st.SetFramesPerSecond(30)
    st.SetTimeCodesPerSecond(30)
    st.SetStartTimeCode(0)
    st.SetEndTimeCode(clip["frame_count"] - 1)
    anim = UsdSkel.Animation.Define(st, "/" + clip["name"])
    st.SetDefaultPrim(anim.GetPrim())
    anim.CreateJointsAttr().Set(joints)
    t, r, s = anim.CreateTranslationsAttr(), anim.CreateRotationsAttr(), anim.CreateScalesAttr()
    for frame, sample in enumerate(clip["frames"]):
        translations = Vt.Vec3fArray(offsets)
        translations[0] = Gf.Vec3f(0, 0, sample["z"])
        # USD has one joint order for the entire TRS array. Unkeyed eyes
        # retain precisely their rest transforms, never an identity overwrite.
        rotations = Vt.QuatfArray(bind)
        assert set(sample["q"]) == set(names) - EYES
        for j, name in enumerate(names):
            if name not in EYES:
                delta = Gf.Quatf(*sample["q"][name])
                rotations[j] = (bind[j] * delta).GetNormalized()
        t.Set(translations, frame)
        r.Set(rotations, frame)
        s.Set(scale, frame)
    st.GetRootLayer().Save()


def verify(path, clip, rig):
    """Check every packed sample and the one-sided angular velocity at each seam."""
    joints, (offsets, bind, scale) = rig
    st = Usd.Stage.Open(str(path))
    assert st.GetFramesPerSecond() == st.GetTimeCodesPerSecond() == 30
    count = clip["frame_count"]
    assert st.GetStartTimeCode() == 0 and st.GetEndTimeCode() == count - 1
    assert UsdGeom.GetStageUpAxis(st) == "Z" and UsdGeom.GetStageMetersPerUnit(st) == 1
    anim = UsdSkel.Animation(st.GetDefaultPrim())
    assert anim and anim.GetJointsAttr().Get() == joints
    assert not anim.GetBlendShapesAttr().HasAuthoredValueOpinion()
    assert not anim.GetBlendShapeWeightsAttr().HasAuthoredValueOpinion()
    t, r, s = anim.GetTranslationsAttr(), anim.GetRotationsAttr(), anim.GetScalesAttr()
    for attr in t, r, s:
        assert attr.GetTimeSamples() == list(range(count))
    eyes = [i for i, j in enumerate(joints) if j.split("/")[-1] in EYES]
    # Compare bind-relative angles, not raw local quaternions. Conjugate
    # hinge deltas into neutral armature axes before measuring flexion.
    specs = {b.name: b for b in RIGS[clip["species"]][1]}
    basis = {}
    limits = []
    for j, path_token in enumerate(joints):
        name = path_token.split("/")[-1]
        b = specs[name]
        basis[name] = (basis[b.parent] * bind[j] if b.parent else bind[j]).GetNormalized()
        if b.joint_type == "hinge":
            axis = basis[name].GetInverse().Transform(Gf.Vec3f(*b.axis))
            if name.startswith(("forearm_", "shin_")) or name == "jaw":
                axis = -axis
            limits.append((j, b, axis))
        elif b.joint_type == "ball":
            limits.append((j, b, None))
    previous = None
    for frame in range(count):
        loc, quats = t.Get(frame), r.Get(frame)
        assert tuple(loc[0])[:2] == (0, 0) and 0 < loc[0][2] < 1
        assert list(loc)[1:] == list(offsets)[1:] and s.Get(frame) == scale
        assert len(quats) == len(joints) and all(abs(q.GetLength() - 1) < 1e-5 for q in quats)
        assert all(quats[i] == bind[i] for i in eyes)
        for j, b, axis in limits:
            delta = (bind[j].GetInverse() * quats[j]).GetNormalized()
            if delta.GetReal() < 0:
                delta = -delta
            v = delta.GetImaginary()
            if axis is None:
                angle = math.degrees(2 * math.atan2(v.GetLength(), delta.GetReal()))
                assert angle <= max(map(abs, b.rom_deg)) + 0.001, (path, frame, b.name, angle)
            else:
                proj = Gf.Dot(v, axis)
                assert (v - axis * proj).GetLength() < 1e-5, (path, frame, b.name)
                angle = math.degrees(2 * math.atan2(proj, delta.GetReal()))
                lo, hi = b.rom_deg
                assert lo - 0.001 <= angle <= hi + 0.001, (path, frame, b.name, angle)
        if previous is not None:
            assert all(Gf.Dot(a, b) > 0 for a, b in zip(quats, previous))
        previous = quats
    if clip["loop"]:
        assert all(attr.Get(0) == attr.Get(count - 1) for attr in (t, r, s))
        assert abs(t.Get(1)[0][2] + t.Get(count - 2)[0][2] - 2 * t.Get(0)[0][2]) < 1e-6
        for prev, q, nxt in zip(r.Get(count - 2), r.Get(0), r.Get(1)):
            assert (prev.GetInverse() * q - q.GetInverse() * nxt).GetLength() < 2e-6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / "assets/generated")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "assets/cache/animation")
    parser.add_argument("--blender", type=Path, default=Path.home() / ".local/bin/blender")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    assets = args.assets.resolve()
    out = assets / "animations"
    work = args.work_dir.resolve()
    rigs = {key: skeleton(assets, key) for key in RIGS}
    if not args.verify_only:
        work.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                str(args.blender),
                "-b",
                "--factory-startup",
                "-t",
                "6",
                "--python-exit-code",
                "1",
                "-P",
                str(ROOT / "scripts/author_actions.py"),
                "--",
                str(work),
            ],
            check=True,
        )
        # Validate the whole set before replacing anything in the destination.
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as staging:
            pending = Path(staging)
            package(work, pending, rigs)
            manifest = verify_library(pending, rigs)
            for clip in manifest["clips"]:
                path = out / clip["file"]
                path.parent.mkdir(exist_ok=True)
                (pending / clip["file"]).replace(path)
            (pending / "manifest.json").replace(out / "manifest.json")
    else:
        verify_library(out, rigs)


def package(work, out, rigs):
    manifest = {"fps": 30, "clips": []}
    for clip in json.loads((work / "actions.json").read_text()):
        species = clip["species"]
        clip["file"] = species + "/" + clip["name"] + ".usdc"
        path = out / clip["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        write_clip(path, clip, rigs[species])
        del clip["frames"]
        manifest["clips"].append(clip)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify_library(out, rigs):
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["fps"] == 30
    for clip in manifest["clips"]:
        verify(out / clip["file"], clip, rigs[clip["species"]])
        print("Verified", clip["name"], clip["frame_count"])
    clips = manifest["clips"]
    assert len(clips) == len({c["file"] for c in clips}) == 18
    assert sum(c["species"] == "marmoset" for c in clips) == 14
    assert sum(c["frame_count"] for c in clips) == 838
    assert sum(c["loop"] for c in clips) == 14
    return manifest


if __name__ == "__main__":
    main()
