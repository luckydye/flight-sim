"""Builds the Cessna 172's model into assets/cessna-172.

    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
        --python tools/build_cessna172.py [-- <module> ...]

With modules named, only their parts are built; the rest stay as they are.
See tools/cessna172 for the model itself, and tools/preview_cessna172.py for
pictures of it.
"""
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "cessna-172"
MANIFEST = OUT / "aircraft.json"
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location("cheet_export", ROOT.parent / "cheet" / "tools" / "blender" / "cheet_export.py")
cheet_export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cheet_export)

from cessna172 import MODULES, materials  # noqa: E402
from cessna172.part import Part  # noqa: E402

LIBRARY = "textures"


def export(part):
    part.finish()
    bpy.context.view_layer.update()
    path = OUT / f"{part.name}.cheetmesh"
    vertices, triangles = cheet_export.export_mesh(str(path), part.objects, bpy.context.evaluated_depsgraph_get())
    print(f"[export] {part.name}: {vertices} vertices, {triangles} triangles, {path.stat().st_size / 1e6:.1f} MB")
    for obj in part.objects:
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def export_library():
    """The shared grains, on a triangle each, for every other part to name."""
    part = Part(LIBRARY)
    for i, mat in enumerate(materials.MADE.values()):
        part.add_mesh(mat.name, [(i, 0, 0), (i + 1, 0, 0), (i, 1, 0)], [(0, 1, 2)], mat)
    export(part)
    for image in materials.IMAGES:
        image["cheet_library"] = LIBRARY


def main():
    named = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    assert set(named) <= set(MODULES), f"the modules are {MODULES}"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    materials.init()
    export_library()
    manifest = json.loads(MANIFEST.read_text()) if named else {}
    for name in named or MODULES:
        for role, build in importlib.import_module(f"cessna172.{name}").parts().items():
            part = build()
            manifest[role] = {"mesh": part.name, "pivot": [round(v, 6) for v in part.pivot]}
            if part.axis is not None:
                manifest[role]["axis"] = [round(v, 6) for v in part.axis]
            export(part)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


main()
