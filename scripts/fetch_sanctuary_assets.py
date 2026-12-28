#!/usr/bin/env python3
"""Curated CC0 / MIT-0 / Public Domain asset fetcher for Holofield-Sanctuary.

Enforces a hard license allowlist, checks zip extraction against zip-slip,
computes SHA-256 digests, and writes `assets/downloaded/INVENTORY.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import requests
import yaml

ALLOWED_LICENSES = frozenset({"CC0", "MIT-0", "Public Domain"})
USER_AGENT = "Holofield-Sanctuary/0.1 (Apache-2.0 asset fetcher)"
REPO_ROOT = Path(__file__).resolve().parent.parent
RES_ORDER = {"1k": 1, "2k": 2, "4k": 4, "8k": 8}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clamp_res(requested: str, max_res: str) -> str:
    req = requested.lower()
    cap = max_res.lower()
    if RES_ORDER.get(req, 2) <= RES_ORDER.get(cap, 2):
        return req
    return cap


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[str]:
    extracted: list[str] = []
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_resolved / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved) + "/") and target != dest_resolved:
                raise ValueError(f"Zip-slip path blocked: {member.filename}")
        zf.extractall(dest_resolved)
        extracted = [m.filename for m in zf.infolist() if not m.is_dir()]
    return extracted


def download_file(session: requests.Session, url: str, dest: Path) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size, sha256_file(dest)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    total = 0
    with session.get(url, stream=True, timeout=90) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 18):
                if chunk:
                    f.write(chunk)
                    h.update(chunk)
                    total += len(chunk)
    tmp.replace(dest)
    return total, h.hexdigest()


def resolve_polyhaven(
    session: requests.Session, entry: dict[str, Any], target_res: str
) -> list[tuple[str, str]]:
    """Return list of (url, relative_filename) pairs from api.polyhaven.com/files/<id>."""
    aid = entry["id"]
    atype = entry["asset_type"]
    resp = session.get(f"https://api.polyhaven.com/files/{aid}", timeout=30)
    resp.raise_for_status()
    data = resp.json()

    if atype == "hdri":
        hdri = data.get("hdri", {})
        for res in (target_res, "2k", "1k"):
            if res in hdri:
                for fmt in ("hdr", "exr"):
                    if fmt in hdri[res]:
                        url = hdri[res][fmt]["url"]
                        return [(url, Path(url).name)]
        raise KeyError(f"No HDRI format found for {aid} at {target_res}")

    if atype == "model":
        gltf = data.get("gltf", {})
        for res in (target_res, "1k", "2k"):
            if res in gltf and "gltf" in gltf[res]:
                node = gltf[res]["gltf"]
                out = [(node["url"], Path(node["url"]).name)]
                for rel_name, inc in node.get("include", {}).items():
                    out.append((inc["url"], rel_name))
                return out
        raise KeyError(f"No glTF model found for {aid} at {target_res}")

    if atype == "texture":
        wanted_maps = ("Diffuse", "nor_gl", "Rough", "AO", "Displacement")
        out: list[tuple[str, str]] = []
        for map_key in wanted_maps:
            node = data.get(map_key)
            if not isinstance(node, dict):
                continue
            for res in (target_res, "2k", "1k"):
                if res in node:
                    for fmt in ("jpg", "png"):
                        if fmt in node[res]:
                            url = node[res][fmt]["url"]
                            out.append((url, Path(url).name))
                            break
                    break
        if not out:
            raise KeyError(f"No PBR texture maps found for {aid} at {target_res}")
        return out

    raise ValueError(f"Unsupported Poly Haven asset_type: {atype}")


def resolve_ambientcg(
    session: requests.Session, entry: dict[str, Any], target_res: str
) -> tuple[str, str]:
    aid = entry["id"]
    url = f"https://ambientcg.com/api/v2/full_json?id={aid}&include=downloadData"
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    found = data.get("foundAssets", [])
    if not found:
        raise KeyError(f"ambientCG asset not found: {aid}")
    downloads = (
        found[0]
        .get("downloadFolders", {})
        .get("default", {})
        .get("downloadFiletypeCategories", {})
        .get("zip", {})
        .get("downloads", [])
    )
    preferred = [f"{target_res.upper()}-JPG", "2K-JPG", "1K-JPG"]
    for attr in preferred:
        for item in downloads:
            if item.get("attribute") == attr:
                dl_url = item["fullDownloadPath"]
                return dl_url, item.get("fileName") or f"{aid}_{attr}.zip"
    raise KeyError(f"No JPG zip found for ambientCG {aid} at {target_res}")


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    if not isinstance(manifest, dict) or "assets" not in manifest:
        raise ValueError(f"Invalid manifest: {path}")
    for entry in manifest["assets"]:
        lic = entry.get("license", "")
        if lic not in ALLOWED_LICENSES:
            raise ValueError(
                f"Disallowed license {lic!r} for asset {entry.get('id')!r}; "
                f"allowed={sorted(ALLOWED_LICENSES)}"
            )
    return manifest


def estimate_vram_mb(disk_bytes_by_cat: dict[str, int]) -> float:
    """Rough GPU VRAM estimate assuming BC7 (~1:4 vs RGB PNG/JPG) for albedo/rough/normal."""
    tex_bytes = disk_bytes_by_cat.get("textures", 0) + disk_bytes_by_cat.get("materials", 0)
    hdr_bytes = disk_bytes_by_cat.get("hdris", 0) + disk_bytes_by_cat.get("celestial", 0)
    mod_bytes = disk_bytes_by_cat.get("models", 0)
    return round((tex_bytes * 1.5 + hdr_bytes * 1.2 + mod_bytes * 1.8) / (1024 * 1024), 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch curated Holofield-Sanctuary assets.")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "assets" / "manifest.yaml")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "assets" / "downloaded")
    parser.add_argument("--max-res", choices=("1k", "2k", "4k"), default="2k")
    parser.add_argument("--only", default="", help="Comma-separated categories to fetch.")
    parser.add_argument("--include-optional", action="store_true", help="Also fetch optional packs.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    only_cats = {c.strip() for c in args.only.split(",") if c.strip()}
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    inventory: dict[str, Any] = {
        "schema_version": manifest.get("schema_version", 1),
        "allowed_licenses": sorted(ALLOWED_LICENSES),
        "max_res": args.max_res,
        "assets": [],
        "errors": [],
    }
    disk_by_cat: dict[str, int] = {}

    for entry in manifest["assets"]:
        cat = entry["category"]
        if only_cats and cat not in only_cats:
            continue
        if entry.get("optional", False) and not args.include_optional:
            continue
        aid = entry["id"]
        provider = entry["provider"]
        lic = entry["license"]
        target_res = clamp_res(entry.get("default_res", "2k"), args.max_res)
        target_res = clamp_res(target_res, entry.get("max_res", "4k"))
        asset_dir = args.out_dir / cat / aid

        print(f"[{cat}] {aid} ({provider}, {lic}, {target_res})")
        if args.dry_run:
            inventory["assets"].append(
                {
                    "id": aid,
                    "category": cat,
                    "provider": provider,
                    "license": lic,
                    "resolution": target_res,
                    "status": "dry_run",
                    "files": [],
                }
            )
            continue

        try:
            files_meta: list[dict[str, Any]] = []
            if provider == "polyhaven":
                pairs = resolve_polyhaven(session, entry, target_res)
                for url, rel in pairs:
                    dest = asset_dir / rel
                    sz, digest = download_file(session, url, dest)
                    files_meta.append(
                        {"path": str(dest.relative_to(args.out_dir)), "bytes": sz, "sha256": digest}
                    )
            elif provider == "ambientcg":
                dl_url, zip_name = resolve_ambientcg(session, entry, target_res)
                zip_dest = asset_dir / zip_name
                sz, digest = download_file(session, dl_url, zip_dest)
                extracted = safe_extract_zip(zip_dest, asset_dir)
                files_meta.append(
                    {
                        "path": str(zip_dest.relative_to(args.out_dir)),
                        "bytes": sz,
                        "sha256": digest,
                        "extracted_count": len(extracted),
                    }
                )
            elif provider == "direct_url":
                dest = asset_dir / entry["filename"]
                sz, digest = download_file(session, entry["url"], dest)
                extra: dict[str, Any] = {}
                if entry.get("asset_type") == "archive_zip":
                    extracted = safe_extract_zip(dest, asset_dir)
                    extra["extracted_count"] = len(extracted)
                files_meta.append(
                    {
                        "path": str(dest.relative_to(args.out_dir)),
                        "bytes": sz,
                        "sha256": digest,
                        **extra,
                    }
                )
            else:
                raise ValueError(f"Unsupported provider: {provider}")

            total_bytes = sum(f["bytes"] for f in files_meta)
            disk_by_cat[cat] = disk_by_cat.get(cat, 0) + total_bytes
            inventory["assets"].append(
                {
                    "id": aid,
                    "category": cat,
                    "provider": provider,
                    "license": lic,
                    "role": entry.get("role", ""),
                    "resolution": target_res,
                    "source_url": entry.get("source_url", ""),
                    "total_bytes": total_bytes,
                    "files": files_meta,
                    "status": "ok",
                }
            )
            print(f"  -> OK ({total_bytes / 1e6:.2f} MB, {len(files_meta)} file(s))")
        except Exception as exc:
            err = {"id": aid, "category": cat, "error": str(exc)}
            inventory["errors"].append(err)
            print(f"  -> ERROR: {exc}", file=sys.stderr)

    total_disk = sum(disk_by_cat.values())
    inventory["total_disk_bytes"] = total_disk
    inventory["total_disk_mb"] = round(total_disk / (1024 * 1024), 2)
    inventory["disk_mb_by_category"] = {k: round(v / (1024 * 1024), 2) for k, v in disk_by_cat.items()}
    inventory["est_vram_mb"] = estimate_vram_mb(disk_by_cat)

    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        inv_path = args.out_dir / "INVENTORY.json"
        inv_path.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
        print(
            f"\nWrote {inv_path}: {len(inventory['assets'])} assets, "
            f"{inventory['total_disk_mb']} MB disk, ~{inventory['est_vram_mb']} MB est VRAM, "
            f"{len(inventory['errors'])} error(s)."
        )
    return 1 if inventory["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
