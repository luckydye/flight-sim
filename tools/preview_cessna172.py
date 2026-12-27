"""Pictures of the Cessna 172's model, straight from Blender: nothing is
exported, and the game is not run.

    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
        --python tools/preview_cessna172.py -- --out <dir> --modules panel,controls \
        --shot seat --shot panel --shot=0.1,0,0.1:0,-0.2,-0.58:40

A shot is one of SHOTS or <eye>:<target>:<horizontal field of view, degrees>,
in cockpit metres; give one that starts with a minus as --shot=-1,0,0:... Written to <dir>/<n>-<shot>.png. `--sun x,y,z` turns the sun
(toward it), `--size w,h` sizes the picture, `--samples n` cleans it up.
"""
import argparse
import importlib
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cessna172 import MODULES, frame, materials  # noqa: E402

SHOTS = {
    # From the pilot's seat, as wide as the game's view.
    "seat": ((0, 0, 0), (0, -0.12, -1), 100),
    "seat-down": ((0, 0, 0), (0.1, -0.75, -1), 100),
    "seat-left": ((0, 0, 0), (-1, -0.25, -0.35), 100),
    "seat-right": ((0, 0, 0), (1, -0.25, -0.3), 100),
    "seat-back": ((0, 0, 0), (0.6, -0.3, 1), 100),
    "seat-up": ((0, 0, 0), (0.2, 0.7, -0.6), 100),
    # Closer than a pilot leans.
    "panel": ((0.23, -0.2, 0.05), (0.23, -0.33, -0.58), 85),
    "sixpack": ((0.0, -0.18, -0.22), (0.0, -0.28, -0.58), 60),
    "stack": ((0.32, -0.2, -0.2), (0.32, -0.29, -0.58), 50),
    # Outside.
    "front-left": ((-5.2, 0.5, -6.2), (0.23, -0.3, 0.4), 50),
    "left": ((-9.5, -0.2, 1.6), (0.23, -0.1, 1.6), 50),
    "rear-right": ((6.0, 1.4, 8.6), (0.23, -0.1, 1.2), 50),
    "top": ((0.23, 12.0, 1.4), (0.23, 0, 1.39), 55),
    "below": ((-3.4, -1.2, -3.4), (0.23, -0.2, 0.6), 65),
    "nose": ((-1.7, -0.1, -3.9), (0.23, -0.45, -1.4), 45),
}


def to_blender(p):
    return Vector((p[0], -p[2], p[1]))


def light(sun):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("sky")
    scene.world = world
    world.use_nodes = True
    back = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    back.inputs["Color"].default_value = (0.52, 0.68, 1.0, 1.0)
    back.inputs["Strength"].default_value = 0.9
    lamp = bpy.data.lights.new("sun", "SUN")
    lamp.energy, lamp.angle, lamp.color = 4.5, 0.009, (1.0, 0.93, 0.82)
    ob = bpy.data.objects.new("sun", lamp)
    ob.rotation_euler = to_blender(sun).to_track_quat("Z", "Y").to_euler()
    scene.collection.objects.link(ob)
    mesh = bpy.data.meshes.new("ground")
    y = frame.GROUND_Y
    mesh.from_pydata([to_blender(p) for p in ((-400, y, 400), (400, y, 400), (400, y, -400), (-400, y, -400))], [], [(0, 1, 2, 3)])
    mat = bpy.data.materials.new("ground")
    mat.use_nodes = True
    next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.13, 0.13, 0.12, 1)
    mesh.materials.append(mat)
    scene.collection.objects.link(bpy.data.objects.new("ground", mesh))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--modules", default=",".join(MODULES))
    parser.add_argument("--shot", action="append", required=True)
    parser.add_argument("--sun", default="0.45,0.36,0.80")
    parser.add_argument("--size", default="1600,900")
    parser.add_argument("--samples", type=int, default=48)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])

    def numbers(text):
        return tuple(float(v) for v in text.split(","))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    materials.init()
    light(numbers(args.sun))
    for name in args.modules.split(","):
        for build in importlib.import_module(f"cessna172.{name}").parts().values():
            part = build()
            part.finish()
            for obj in part.objects:
                obj.location = to_blender(part.pivot)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    metal = bpy.context.preferences.addons["cycles"].preferences
    metal.compute_device_type = "METAL"
    metal.get_devices()
    for device in metal.devices:
        device.use = device.type == "METAL"
    scene.cycles.device = "GPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.35
    scene.render.resolution_x, scene.render.resolution_y = (int(v) for v in numbers(args.size))
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.clip_start = 0.02
    camera.data.clip_end = 1000
    scene.collection.objects.link(camera)
    scene.camera = camera
    args.out.mkdir(parents=True, exist_ok=True)
    for i, shot in enumerate(args.shot):
        if shot in SHOTS:
            eye, target, fov = SHOTS[shot]
        else:
            eye, target, fov = (numbers(v) for v in shot.split(":"))
            fov = fov[0]
        ahead = to_blender(target) - to_blender(eye)
        camera.location = to_blender(eye)
        camera.rotation_euler = ahead.to_track_quat("-Z", "Y").to_euler()
        camera.data.angle = math.radians(fov)
        path = args.out / f"{i}-{shot if shot in SHOTS else 'custom'}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        print(f"[preview] {path}")


main()
