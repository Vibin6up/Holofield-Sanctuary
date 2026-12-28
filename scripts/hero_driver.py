# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from tempfile import TemporaryDirectory
from rigs.skeleton_schema import MARMOSET_BONES, CAREGIVER_BONES, TROOP_VARIANTS, export_mjcf_xml
from scripts.build_marmoset_rig import clear_scene, build_armature, export_glb, export_usdc
from scripts.hero_surface import Paint
from scripts.hero_studio import studio


def run(args, human):
    if human:
        from scripts import hero_human as builder
    else:
        from scripts import hero_monkey as builder
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    bones = CAREGIVER_BONES if human else MARMOSET_BONES
    variants = [None] if human else [TROOP_VARIANTS[x.strip().lower()] for x in args.variants.split(",")]
    with TemporaryDirectory(dir=out) as tmp:

        def make(v):
            arm = build_armature(
                bones, "CaregiverArmature" if human else "MarmosetArmature", 1 if human else v.scale
            )
            paint = Paint(Path(tmp), "caregiver" if human else v.name)
            builder.build(arm, v, paint)
            return arm

        for v in variants:
            clear_scene()
            arm = make(v)
            name = "caregiver" if human else "marmoset_" + v.name
            count = sum(len(o.data.polygons) for o in arm.children)
            print(name, count, flush=True)
            assert 12000 <= count <= 25000 if human else 8000 <= count <= 15000, count
            export_glb(out / (name + ".glb"))
            export_usdc(out / (name + ".usdc"))
        name = "caregiver" if human else "marmoset_canonical"
        export_mjcf_xml(bones, out / (name + ".xml"), name)
        if not args.skip_preview:
            if len(variants) > 1:
                clear_scene()
                arms = [make(v) for v in variants]
            else:
                arms = [arm]
            studio(out, arms, human)
    return 0
