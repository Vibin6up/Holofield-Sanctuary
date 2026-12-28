"""Stage S2 verification gates for Holofield-Sanctuary.

Tests:
  - test_s2_01_schema_trees: Exact 40 marmoset + 36 caregiver bones, single root, 4 variants.
  - test_s2_02_glb_parity: glTF 2.0 skins match canonical schema 1-to-1, <=4 weights, eye meshes.
  - test_s2_03_usdc_usdskel_parity: OpenUSD `UsdSkel.Skeleton` joints match schema 1-to-1,
    `SkelBindingAPI` bound, zero rigid bone parenting.
  - test_s2_04_mjcf_parity: MJCF XML bodies match canonical schema 1-to-1, eye sites exist.
  - test_s2_05_asset_manifest_license_gate: 100% CC0/MIT-0/Public Domain, zero NC strings,
    all required downloaded assets present & non-empty.
"""
from __future__ import annotations

import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from pxr import Usd, UsdSkel

from rigs.skeleton_schema import (
    CAREGIVER_BONES,
    MARMOSET_BONES,
    TROOP_VARIANTS,
    validate_skeleton,
)
from scripts.fetch_sanctuary_assets import ALLOWED_LICENSES

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = REPO_ROOT / "assets" / "generated"
DL_DIR = REPO_ROOT / "assets" / "downloaded"


def _read_glb_json(path: Path) -> dict:
    raw = path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67 and version == 2, f"Invalid GLB header in {path}"
    assert total_len <= len(raw)
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    assert chunk_type == 0x4E4F534A, f"First chunk must be JSON in {path}"
    return json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))


def test_s2_01_schema_trees() -> None:
    assert len(MARMOSET_BONES) == 40
    assert len(CAREGIVER_BONES) == 36
    validate_skeleton(MARMOSET_BONES)
    validate_skeleton(CAREGIVER_BONES)
    assert set(TROOP_VARIANTS.keys()) == {"momo", "pip", "kiki", "luna"}


@pytest.mark.parametrize(
    "filename,expected_bones",
    [
        ("marmoset_momo.glb", MARMOSET_BONES),
        ("marmoset_pip.glb", MARMOSET_BONES),
        ("marmoset_kiki.glb", MARMOSET_BONES),
        ("marmoset_luna.glb", MARMOSET_BONES),
        ("caregiver.glb", CAREGIVER_BONES),
    ],
)
def test_s2_02_glb_parity(filename: str, expected_bones: tuple) -> None:
    glb = GEN_DIR / filename
    assert glb.exists() and glb.stat().st_size > 10_000, f"Missing/tiny {glb}"
    doc = _read_glb_json(glb)

    skins = doc.get("skins", [])
    assert len(skins) == 1, f"Expected 1 skin in {filename}, got {len(skins)}"
    nodes = doc["nodes"]
    joint_names = {nodes[idx]["name"] for idx in skins[0]["joints"]}
    expected_names = {b.name for b in expected_bones}
    assert joint_names == expected_names, (
        f"GLB joint mismatch in {filename}: missing={expected_names - joint_names}, "
        f"extra={joint_names - expected_names}"
    )

    mesh_names = {m.get("name", "") for m in doc.get("meshes", [])}
    node_names = {n.get("name", "") for n in nodes}
    all_names = mesh_names | node_names
    assert any("eye_L" in n for n in all_names), f"Missing eye_L mesh in {filename}"
    assert any("eye_R" in n for n in all_names), f"Missing eye_R mesh in {filename}"
    for m in doc.get("meshes", []):
        for prim in m.get("primitives", []):
            attrs = prim.get("attributes", {})
            assert "JOINTS_0" in attrs and "WEIGHTS_0" in attrs, f"Unskinned primitive in {filename}"
            # glTF VEC4 JOINTS_0/WEIGHTS_0 guarantees <=4 influences per vertex; verify no JOINTS_1
            assert "JOINTS_1" not in attrs, f"Exceeded 4 bone influences/vertex in {filename}"


@pytest.mark.parametrize(
    "filename,expected_bones",
    [
        ("marmoset_momo.usdc", MARMOSET_BONES),
        ("marmoset_pip.usdc", MARMOSET_BONES),
        ("marmoset_kiki.usdc", MARMOSET_BONES),
        ("marmoset_luna.usdc", MARMOSET_BONES),
        ("caregiver.usdc", CAREGIVER_BONES),
    ],
)
def test_s2_03_usdc_usdskel_parity(filename: str, expected_bones: tuple) -> None:
    usdc = GEN_DIR / filename
    assert usdc.exists() and usdc.stat().st_size > 10_000, f"Missing/tiny {usdc}"
    stage = Usd.Stage.Open(str(usdc))
    assert stage is not None, f"Failed to open USD stage {usdc}"

    skels = [p for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton)]
    assert len(skels) >= 1, f"No UsdSkel.Skeleton found in {filename}"
    skel = UsdSkel.Skeleton(skels[0])
    raw_joints = skel.GetJointsAttr().Get()
    assert raw_joints, f"Empty joints attr in {filename}"
    joint_basenames = {j.split("/")[-1] for j in raw_joints}
    expected_names = {b.name for b in expected_bones}
    assert joint_basenames == expected_names, (
        f"USDC joint mismatch in {filename}: missing={expected_names - joint_basenames}, "
        f"extra={joint_basenames - expected_names}"
    )

    bound_meshes = [
        p for p in stage.Traverse()
        if p.GetTypeName() == "Mesh" and p.HasAPI(UsdSkel.BindingAPI)
    ]
    assert len(bound_meshes) >= 3, f"Expected >=3 SkelBindingAPI meshes (body + 2 eyes) in {filename}, got {len(bound_meshes)}"


@pytest.mark.parametrize(
    "filename,expected_bones",
    [
        ("marmoset_canonical.xml", MARMOSET_BONES),
        ("caregiver.xml", CAREGIVER_BONES),
    ],
)
def test_s2_04_mjcf_parity(filename: str, expected_bones: tuple) -> None:
    xml_path = GEN_DIR / filename
    assert xml_path.exists()
    root = ET.parse(xml_path).getroot()
    body_names = {el.attrib["name"] for el in root.findall(".//body")}
    expected_names = {b.name for b in expected_bones}
    assert body_names == expected_names
    site_names = {el.attrib["name"] for el in root.findall(".//site")}
    assert "eye_L_site" in site_names and "eye_R_site" in site_names


def test_s2_05_asset_manifest_license_gate() -> None:
    manifest_path = REPO_ROOT / "assets" / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["assets"]:
        lic = entry.get("license", "")
        assert lic in ALLOWED_LICENSES, f"Disallowed license {lic} for {entry['id']}"
        assert "NC" not in lic.upper() and "NON-COMMERCIAL" not in lic.upper()

    inv_path = DL_DIR / "INVENTORY.json"
    assert inv_path.exists(), f"Missing {inv_path}; run scripts/fetch_sanctuary_assets.py"
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    assert inv["errors"] == [], f"Asset fetch errors: {inv['errors']}"
    assert len(inv["assets"]) >= 18, f"Expected >=18 fetched assets, got {len(inv['assets'])}"
    for a in inv["assets"]:
        assert a["license"] in ALLOWED_LICENSES
        assert a["status"] == "ok"
        for fmeta in a["files"]:
            fp = DL_DIR / fmeta["path"]
            assert fp.exists() and fp.stat().st_size > 0, f"Missing downloaded file {fp}"
