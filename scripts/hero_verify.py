# SPDX-License-Identifier: Apache-2.0
"""Run in Sanctuary Python after both exports. Validate actual buffer data."""

from pathlib import Path
import json
import io
import struct
import numpy as np
from pxr import Usd, UsdSkel, UsdGeom
from PIL import Image

NAMES = ["expr_" + s for s in ("happy", "sad", "scared", "mad", "loving")]
GRIPS = [f"grip_{side}_{step}" for side in ("L", "R") for step in (25, 50, 75, 100)]
HIDDEN = {"head_mesh", "eye_L_mesh", "eye_R_mesh"}
ROOT = Path(__file__).resolve().parents[1] / "assets/generated"


def weights(w):
    assert w.shape[1] <= 4 and np.isfinite(w).all() and np.min(w) >= 0
    assert np.allclose(w.sum(axis=1), 1, atol=2e-6)


def check_morph(points, faces, offsets):
    """Recheck the decoded positions, including sparse targets and intermediate weights."""

    def normals(vertices):
        a, b, c = vertices[faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    points = points.astype(float)
    rest = normals(points)
    for strength in (0.25, 0.5, 0.75, 1):
        moved = normals(points + strength * offsets)
        assert np.all((rest * moved).sum(axis=1) > 0), ("fold risk", strength)


def check_grip(points, faces, offsets, label):
    moved = np.any(offsets != 0, axis=1)
    assert np.isfinite(offsets).all()
    if moved.any():
        side = -1 if "_L_" in label else 1
        assert np.all(points[moved, 0] * side > 0.20)
        edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]))
        a, b = edges.T
        rest = np.linalg.norm(points[a] - points[b], axis=1)
        new = points + offsets
        ratio = np.linalg.norm(new[a] - new[b], axis=1) / rest
        assert ratio.max() < 1.65 and ratio.min() > 0.48, (label, ratio.min(), ratio.max())


def check_soles(points):
    """Check both heels and forefeet in Z-up bind space, including claw clearance."""
    x, y, z = points.T
    assert z.min() >= -1e-6
    for side in (-1, 1):
        for low, high in ((-0.02, 0.005), (0.005, 0.039)):
            region = (side * x > 0) & (y >= low) & (y < high)
            assert abs(z[region].min()) < 1e-6, (side, low, z[region].min())


def check_mask_clearance(mesh, points, faces, scale, expression):
    """Probe the skin around each eye, excluding the intentional inner lid overlap."""
    (mask,) = [UsdGeom.Subset(q) for q in mesh.GetChildren() if q.GetName().endswith("_mask")]
    triangles = points[faces[np.asarray(mask.GetIndicesAttr().Get())]] * (1000 / scale)
    # Include triangle interiors and edge midpoints. A vertex-only check
    # misses the edge crossing the globe on the angry brow.
    grid = np.array([(i, j, 8 - i - j) for i in range(9) for j in range(9 - i)]) / 8
    samples = (grid @ triangles).reshape(-1, 3)
    samples[:, 0] = abs(samples[:, 0])
    distance = np.linalg.norm(samples - (18, 68, 376), axis=1).min()
    assert distance >= 9.5, (mesh.GetPath(), expression, distance)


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
    # Blender 4.2 can export white unit sheen despite a tiny BSDF weight.
    # That washes out dark coats and indigo panels on a GLB round trip.
    cards = ("ponytail01", "eyebrow001") if human else ("fans", "guard", "ruff", "whisker")
    materials = {m["name"].rsplit("_", 1)[-1]: m for m in doc["materials"]}
    for material in materials.values():
        assert "KHR_materials_sheen" not in material.get("extensions", {})
    for suffix in cards:
        m = materials[suffix]
        assert m.get("alphaMode") == "BLEND" and m.get("doubleSided")
    if human:
        assert "nail" in materials
    else:
        assert {"fans", "nose", "skin", "muzzle"} <= materials.keys()
        for material in doc["materials"]:
            suffix = material["name"].split("_")[-1]
            if suffix not in ("nose", "skin", "muzzle"):
                continue
            pbr = material["pbrMetallicRoughness"]
            texture = doc["textures"][pbr["metallicRoughnessTexture"]["index"]]
            view = doc["bufferViews"][doc["images"][texture["source"]]["bufferView"]]
            start = 28 + size + view.get("byteOffset", 0)
            with Image.open(io.BytesIO(data[start : start + view["byteLength"]])) as im:
                mean = np.asarray(im)[:, :, 1].mean() / 255 * pbr.get("roughnessFactor", 1)
            assert abs(mean - {"nose": 0.4, "muzzle": 0.51, "skin": 0.61}[suffix]) < 0.006, (
                suffix,
                mean,
            )
    active = set()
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
        targets = NAMES if name == "head_mesh" else GRIPS if name == "Caregiver_Body" else []
        for p in mesh["primitives"]:
            a = p["attributes"]
            counts[name] += len(array(p["indices"])) // 3
            w = array(a["WEIGHTS_0"])
            weights(w)
            joints = array(a["JOINTS_0"])
            assert joints.max() < len(bones) and "JOINTS_1" not in a
            active.update(bones[i] for i in np.unique(joints[w > 0]))
            if name.startswith("eye_"):
                assert np.all(joints[w > 0] == bones.index(name[:5]))
                uv = array(a["TEXCOORD_0"])
                pos = array(a["POSITION"])
                # Blender forward becomes glTF -Z.
                assert np.linalg.norm(uv[pos[:, 2].argmin()] - 0.5) < 1.0e-4
            if targets:
                assert mesh["extras"]["targetNames"] == targets
                assert not any(mesh["weights"])
                assert len(p["targets"]) == len(targets)
                for label, target in zip(targets, p["targets"]):
                    delta = array(target["POSITION"])
                    assert np.isfinite(delta).all()
                    xyz, faces = array(a["POSITION"]), array(p["indices"]).reshape(-1, 3)
                    if targets == GRIPS:
                        check_grip(xyz, faces, delta, label)
                    else:
                        check_morph(xyz, faces, delta)
                    if np.any(delta):
                        moving.add(label)
        if name.startswith("Marmoset_"):
            glb = np.vstack([array(p["attributes"]["POSITION"]) for p in mesh["primitives"]])
            check_soles(glb[:, [0, 2, 1]] * [1, -1, 1])
        if targets:
            assert moving == set(targets)
    assert active == set(bones), set(bones) - active
    active.clear()
    total = sum(counts.values())
    assert 12000 <= total <= 25000 if human else 8000 <= total <= 15000
    stage = Usd.Stage.Open(str(path.with_suffix(".usdc")))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    for suffix in cards:
        shader = stage.GetPrimAtPath(
            "/root/_materials/" + materials[suffix]["name"] + "/Principled_BSDF"
        )
        assert shader.GetAttribute("inputs:opacity").GetConnections()
    names = set()
    tex = set()
    skel = next(UsdSkel.Skeleton(p) for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton))
    joints = [x.split("/")[-1] for x in skel.GetJointsAttr().Get()]
    assert set(bones) == set(joints)
    # Skin is in scaled bind coordinates. Recover scale from the pupil spacing.
    bind_xforms = skel.GetBindTransformsAttr().Get()
    eye_span = (
        bind_xforms[joints.index("eye_L")].ExtractTranslation()
        - bind_xforms[joints.index("eye_R")].ExtractTranslation()
    ).GetLength()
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
        if name.startswith("Marmoset_"):
            check_soles(np.asarray(p.GetAttribute("points").Get()))
        n = len(p.GetAttribute("points").Get())
        w = np.asarray(b.GetJointWeightsPrimvar().Get()).reshape(n, -1)
        weights(w)
        ids = np.asarray(b.GetJointIndicesPrimvar().Get()).reshape(w.shape)
        active.update(joints[i] for i in np.unique(ids[w > 0]))
        assert ids.min() >= 0 and ids.max() < len(joints)
        if name.startswith("eye_"):
            assert np.all(ids[w > 0] == joints.index(name[:5]))
            if not human:
                # Check the actual globe and the projection on all visible
                # corneal samples. The pupil must stay centered on +Y.
                center = bind_xforms[joints.index(name[:5])].ExtractTranslation()
                radius = 0.0095 * eye_span / 0.036
                unit = (np.asarray(p.GetAttribute("points").Get()) - center) / radius
                assert np.allclose(np.linalg.norm(unit, axis=1), 1, atol=1e-5)
                corners = unit[np.asarray(p.GetAttribute("faceVertexIndices").Get())]
                st = UsdGeom.PrimvarsAPI(p).GetPrimvar("st")
                assert st.GetInterpolation() == UsdGeom.Tokens.faceVarying
                uv = np.asarray(st.ComputeFlattened())
                front = corners[:, 1] > 0.45
                assert front.any() and corners[:, 1].max() > 0.99999
                assert np.allclose(uv[front], (1 + corners[front][:, [0, 2]]) / 2, atol=1e-5)
        targets = NAMES if name == "head_mesh" else GRIPS if name == "Caregiver_Body" else []
        if targets:
            assert list(b.GetBlendShapesAttr().Get()) == targets
            paths = b.GetBlendShapeTargetsRel().GetTargets()
            assert len(paths) == len(targets)
            for label, target in zip(targets, paths):
                shape = UsdSkel.BlendShape.Get(stage, target)
                delta = np.asarray(shape.GetOffsetsAttr().Get())
                assert target.name == label and np.any(delta) and np.isfinite(delta).all()
                points = np.asarray(p.GetAttribute("points").Get())
                faces = np.asarray(p.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
                indices = shape.GetPointIndicesAttr().Get()
                full = np.zeros_like(points)
                full[slice(None) if indices is None else np.asarray(indices)] = delta
                if targets == GRIPS:
                    check_grip(points, faces, full, label)
                else:
                    check_morph(points, faces, full)
                    if not human:
                        if label == targets[0]:
                            check_mask_clearance(p, points, faces, eye_span / 0.036, "Basis")
                        check_mask_clearance(p, points + full, faces, eye_span / 0.036, label)
    assert active == set(joints), set(joints) - active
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
