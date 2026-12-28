# SPDX-License-Identifier: Apache-2.0
"""Run in Sanctuary Python after both exports. Validate actual buffer data."""

from pathlib import Path
import json
import struct
import numpy as np
from pxr import Usd, UsdSkel, UsdGeom
from PIL import Image

NAMES = ["expr_" + s for s in ("happy", "sad", "scared", "mad", "loving")]
HIDDEN = {"head_mesh", "eye_L_mesh", "eye_R_mesh"}
ROOT = Path(__file__).resolve().parents[1] / "assets/generated"


def weights(w):
    assert w.shape[1] <= 4 and np.isfinite(w).all() and np.min(w) >= 0
    assert np.allclose(w.sum(axis=1), 1, atol=2e-6)


def check(path, human):
    data = path.with_suffix(".glb").read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + size])

    def array(idx):
        acc = doc["accessors"][idx]
        types = {5126: "<f4", 5123: "<u2", 5121: "u1", 5125: "<u4"}
        dtype = np.dtype(types[acc["componentType"]])
        columns = {"VEC4": 4, "VEC3": 3, "VEC2": 2, "SCALAR": 1}[acc["type"]]

        def read(src, n, dt, cols):
            view = doc["bufferViews"][src["bufferView"]]
            offset = 28 + size + view.get("byteOffset", 0) + src.get("byteOffset", 0)
            return np.ndarray(
                (n, cols),
                dt,
                buffer=data,
                offset=offset,
                strides=(view.get("byteStride", cols * dt.itemsize), dt.itemsize),
            )

        base = (
            read(acc, acc["count"], dtype, columns)
            if "bufferView" in acc
            else np.zeros((acc["count"], columns), dtype)
        )
        if "sparse" in acc:
            sparse = acc["sparse"]
            ids = sparse["indices"]
            indices = read(ids, sparse["count"], np.dtype(types[ids["componentType"]]), 1).ravel()
            base = base.copy()
            base[indices] = read(sparse["values"], sparse["count"], dtype, columns)
        return base

    bones = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]
    if human:
        for suffix in ("ponytail01", "eyebrow001"):
            m = next(m for m in doc["materials"] if m["name"] == "caregiver_" + suffix)
            assert m.get("alphaMode") == "BLEND" and m.get("doubleSided")
    counts = {}
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        name = node["name"]
        assert node.get("extras", {}).get("firstPersonHidden", False) == (human and name in HIDDEN)
        assert node["skin"] == 0
        mesh = doc["meshes"][node["mesh"]]
        counts[name] = 0
        moving = set()
        for p in mesh["primitives"]:
            a = p["attributes"]
            counts[name] += len(array(p["indices"])) // 3
            w = array(a["WEIGHTS_0"])
            weights(w)
            joints = array(a["JOINTS_0"])
            assert joints.max() < len(bones) and "JOINTS_1" not in a
            if name.startswith("eye_"):
                assert np.all(joints[w > 0] == bones.index(name[:5]))
                uv = array(a["TEXCOORD_0"])
                pos = array(a["POSITION"])
                # Blender forward becomes glTF -Z.
                assert np.linalg.norm(uv[pos[:, 2].argmin()] - 0.5) < 1.0e-4
            if name == "head_mesh":
                assert mesh["extras"]["targetNames"] == NAMES
                assert not any(mesh["weights"])
                assert len(p["targets"]) == 5
                for label, target in zip(NAMES, p["targets"]):
                    delta = array(target["POSITION"])
                    assert np.isfinite(delta).all()
                    if np.any(delta):
                        moving.add(label)
        if name == "head_mesh":
            assert moving == set(NAMES)
    total = sum(counts.values())
    assert 12000 <= total <= 25000 if human else 8000 <= total <= 15000
    stage = Usd.Stage.Open(str(path.with_suffix(".usdc")))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    if human:
        for suffix in ("ponytail01", "eyebrow001"):
            shader = stage.GetPrimAtPath("/root/_materials/caregiver_" + suffix + "/Principled_BSDF")
            assert shader.GetAttribute("inputs:opacity").GetConnections()
    names = set()
    tex = set()
    skel = next(UsdSkel.Skeleton(p) for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton))
    joints = [x.split("/")[-1] for x in skel.GetJointsAttr().Get()]
    assert set(bones) == set(joints)
    for p in stage.Traverse():
        file = p.GetAttribute("inputs:file").Get()
        if file:
            assert file.resolvedPath and not Path(file.path).is_absolute()
            tex.add(file.resolvedPath)
        if not p.IsA(UsdGeom.Mesh):
            continue
        name = p.GetParent().GetName()
        names.add(name)
        assert bool(p.GetParent().GetAttribute("userProperties:firstPersonHidden").Get()) == (
            human and name in HIDDEN
        )
        assert len(p.GetAttribute("faceVertexCounts").Get()) == counts[name]
        b = UsdSkel.BindingAPI(p)
        assert b.GetSkeletonRel().GetTargets() == [skel.GetPath()]
        n = len(p.GetAttribute("points").Get())
        w = np.asarray(b.GetJointWeightsPrimvar().Get()).reshape(n, -1)
        weights(w)
        ids = np.asarray(b.GetJointIndicesPrimvar().Get()).reshape(w.shape)
        assert ids.min() >= 0 and ids.max() < len(joints)
        if name.startswith("eye_"):
            assert np.all(ids[w > 0] == joints.index(name[:5]))
        if name == "head_mesh":
            assert list(b.GetBlendShapesAttr().Get()) == NAMES
            paths = b.GetBlendShapeTargetsRel().GetTargets()
            assert len(paths) == 5
            for label, target in zip(NAMES, paths):
                shape = UsdSkel.BlendShape.Get(stage, target)
                delta = np.asarray(shape.GetOffsetsAttr().Get())
                assert target.name == label and np.any(delta) and np.isfinite(delta).all()
    assert names == set(counts) and HIDDEN <= names and tex
    sizes = {}
    for fp in tex:
        with Image.open(fp) as im:
            sizes[im.width] = sizes.get(im.width, 0) + 1
    print(
        path.name,
        counts,
        total,
        "triangles, texture counts by width",
        sorted(sizes.items()),
        "5 expressions in both formats",
    )


if __name__ == "__main__":
    for name in ["marmoset_momo", "marmoset_pip", "marmoset_kiki", "marmoset_luna", "caregiver"]:
        check(ROOT / name, name == "caregiver")
