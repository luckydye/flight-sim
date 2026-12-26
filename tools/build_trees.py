"""Alpine trees for the flight sim, and their octahedral impostors.

Run with Blender 4.5:

    blender --background --factory-startup --python tools/build_trees.py

Writes assets/trees/:
  - <species>.cheetmesh: the tree up close, a tapered trunk (and limbs) under
    cut-out cards of needle or leaf sprays that sway in the wind and let the
    sun through, 20 m tall; the game scales it.
  - <species>-impostor.cheetmesh: one quad carrying two atlases of
    FRAMES x FRAMES views of the tree over the upper hemisphere, laid out
    hemi-octahedrally (see cheet's impostor.wgsl): colour and cut-out in the
    base-colour texture, the surface's direction (engine frame, 0.5 + 0.5 n)
    and its depth toward the viewer (1 nearest) in the second, and in a
    third how much sky each texel sees, ray-traced by Cycles, which also
    darkens the colour inside the crown.
  - trees.json: per species the impostor's centre and radius.

Every texture is painted here: nothing is downloaded.

Blender is Z-up; cheet_export's BASIS turns that into the engine's Y-up, and
the impostor's directions are converted the same way, (x, y, z) -> (x, z, -y).
"""
import bpy
import gzip
import importlib.util
import json
import math
import os
import random
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "trees"
CHEET_EXPORT_PATH = Path("/Users/tihav/source/cheet/tools/blender/cheet_export.py")
spec = importlib.util.spec_from_file_location("cheet_export", CHEET_EXPORT_PATH)
cheet_export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cheet_export)

HEIGHT = 20.0          # Every model's height, metres.
CARD_TEXTURE = 512     # Texels along a spray card's texture.
BARK_TEXTURE = 256
FRAMES = 12            # Impostor views along each side of the atlas.
CELL = 256             # Texels along each view.
SUPERSAMPLE = 2        # Each view is rendered this much finer, then averaged.
OCCLUSION_SAMPLES = 16 # Cycles samples a texel of the occlusion bake.
CROWN_LIGHT = 0.62     # The share of its light a crown keeps from its own shadows:
CROWN_SHADOW = 0.6     # how much of the occlusion darkens its sunlight,
SKY_SHADOW = 0.4       # and how much its sky light: the real crown's keeps most.
GAP_SHADOW = 0.75      # How dark the gaps between its branches are at most,
GAP_DEPTH = 1.2        # which lie this much behind what is around them, metres,
GAP_REACH = 0.8        # around being this far to each side.
SPRAY_LEAN = 0.9       # How much a spray is turned its own way, not the crown's.
FOREST_SHADE = 0.62    # How much darker a tree is at its foot, among others, than
FOREST_TOP = 0.8       # from this share of its height up.
LEAF_ROUGHNESS = 0.9   # The impostor's too: glossier, the near trees turn sky blue.

# ---------------------------------------------------------------------------
# Painting
# ---------------------------------------------------------------------------


def srgb_to_linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, np.float32), 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def stamp(rgba, points, colors, radius):
    """Paints discs of `radius` texels at points (N x 2, texel x and y from
    the top) in colors (N x 3, sRGB 0..1), opaque."""
    size = rgba.shape[0]
    r = int(math.ceil(radius))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > radius * radius + 0.25:
                continue
            x = np.clip(np.round(points[:, 0]).astype(int) + dx, 0, size - 1)
            y = np.clip(np.round(points[:, 1]).astype(int) + dy, 0, size - 1)
            rgba[y, x, :3] = colors
            rgba[y, x, 3] = 1.0


def strokes(rgba, starts, ends, colors, radius, spacing=0.6):
    """Lines from starts to ends (N x 2), each in its colour."""
    length = np.linalg.norm(ends - starts, axis=1)
    count = max(2, int(length.max() / spacing) + 1)
    t = np.linspace(0.0, 1.0, count)
    points = starts[:, None, :] + (ends - starts)[:, None, :] * t[None, :, None]
    stamp(rgba, points.reshape(-1, 2), np.repeat(colors, count, axis=0), radius)


def bleed(rgba):
    """Gives the cut-out's empty texels the mean colour of the painted ones,
    so filtering and mips do not darken the edges."""
    covered = rgba[..., 3] > 0.5
    if covered.any():
        rgba[~covered, :3] = rgba[covered, :3].mean(0)
    return rgba


def paint_spray(rng, needle_colors, twig, needle_length, density, angle, tufts=False):
    """A spray: a twig along the card from its base (v = 1, bottom row) to
    its tip (v = 0, top row) with side twigs, every twig bristling with
    needles pointing toward its tip. Returns RGBA, sRGB 0..1, rows top-down."""
    s = CARD_TEXTURE
    rgba = np.zeros((s, s, 4), np.float32)
    twigs = [(np.array([s * 0.5, s * 0.98]), np.array([s * 0.5 + rng.uniform(-12, 12), s * 0.04]))]
    for k in range(8):
        along = 0.03 + 0.115 * k
        start = twigs[0][0] + (twigs[0][1] - twigs[0][0]) * along
        side = -1 if k % 2 else 1
        reach = s * (0.5 - 0.048 * k)
        end = start + np.array([side * reach * 0.75, -reach * 0.65])
        twigs.append((start, np.clip(end, 8, s - 8)))
    needles_from, needles_to, colors = [], [], []
    for start, end in twigs:
        direction = (end - start) / max(np.linalg.norm(end - start), 1e-6)
        normal = np.array([-direction[1], direction[0]])
        count = int(np.linalg.norm(end - start) * density)
        for i in range(count):
            t = rng.random()
            if tufts and t < 0.55:
                continue
            base = start + (end - start) * t
            length = needle_length * (0.55 + 0.45 * (1 - t)) * rng.uniform(0.7, 1.1)
            spread = math.radians(angle * rng.uniform(0.6, 1.2))
            side = 1 if rng.random() < 0.5 else -1
            d = direction * math.cos(spread) + normal * side * math.sin(spread)
            needles_from.append(base)
            needles_to.append(base + d * length)
            c = np.array(needle_colors[rng.randrange(len(needle_colors))]) * rng.uniform(0.75, 1.15)
            # Darker toward the trunk, and this year's shoots light at the tips.
            c = c * (0.6 + 0.55 * (1 - base[1] / s)) + np.array([0.09, 0.12, 0.02]) * max(t - 0.7, 0) / 0.3
            colors.append(np.clip(c, 0, 1))
    strokes(rgba, np.array(needles_from), np.array(needles_to), np.array(colors), 1.3)
    for start, end in twigs:
        strokes(rgba, start[None], end[None], np.array([twig]), 2.2)
    return bleed(rgba)


def paint_leaves(rng, leaf_colors, twig):
    """A beech spray: a twig and alternate oval leaves along it."""
    s = CARD_TEXTURE
    rgba = np.zeros((s, s, 4), np.float32)
    y, x = np.mgrid[0:s, 0:s].astype(np.float32)
    stems = [(np.array([s * 0.5, s * 0.98]), np.array([s * 0.5, s * 0.08]))]
    for k in range(4):
        start = stems[0][0] + (stems[0][1] - stems[0][0]) * (0.2 + 0.18 * k)
        side = -1 if k % 2 else 1
        stems.append((start, start + np.array([side * s * 0.32, -s * 0.28])))
    for start, end in stems:
        count = int(np.linalg.norm(end - start) / 34)
        direction = (end - start) / np.linalg.norm(end - start)
        normal = np.array([-direction[1], direction[0]])
        for i in range(count):
            t = (i + 0.5) / count
            side = 1 if i % 2 else -1
            centre = start + (end - start) * t + normal * side * 26 + direction * 10
            axis = direction * 0.6 + normal * side * 0.8
            axis /= np.linalg.norm(axis)
            u = (x - centre[0]) * axis[0] + (y - centre[1]) * axis[1]
            v = -(x - centre[0]) * axis[1] + (y - centre[1]) * axis[0]
            inside = (u / 30.0) ** 2 + (v / 17.0) ** 2 < 1.0
            c = np.array(leaf_colors[rng.randrange(len(leaf_colors))]) * rng.uniform(0.8, 1.12)
            # A midrib, a little lighter.
            rib = inside & (np.abs(v) < 1.2)
            rgba[inside, :3] = np.clip(c, 0, 1)
            rgba[rib, :3] = np.clip(c * 1.25, 0, 1)
            rgba[inside, 3] = 1.0
        strokes(rgba, start[None], end[None], np.array([twig]), 2.0)
    return bleed(rgba)


def paint_bark(rng, color, ridges):
    s = BARK_TEXTURE
    rgba = np.ones((s, s, 4), np.float32)
    x = np.arange(s, dtype=np.float32)
    streak = np.zeros(s, np.float32)
    for k in range(1, 6):
        streak += np.sin(x / s * math.tau * k * ridges / 2 + rng.uniform(0, math.tau)) / k
    noise = np.array([[rng.random() for _ in range(s // 8)] for _ in range(s // 8)], np.float32)
    noise = np.kron(noise, np.ones((8, 8), np.float32))
    shade = 0.78 + 0.12 * streak[None, :] / 2 + 0.14 * (noise - 0.5)
    rgba[..., :3] = np.clip(np.array(color)[None, None, :] * shade[..., None], 0, 1)
    return rgba


def image(name, rgba, colorspace="sRGB"):
    """A Blender image from RGBA rows top-down, values as stored (sRGB for
    colour)."""
    h, w = rgba.shape[:2]
    old = bpy.data.images.get(name)
    if old:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.ascontiguousarray(rgba[::-1]).ravel())
    img.pack()
    return img


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------


def material(name, img, foliage, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if foliage:
        links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = roughness
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    # Each card is two faces back to back, so the back needs no flipping.
    mat.use_backface_culling = True
    if foliage:
        mat["cheet_wind_amplitude"] = 0.09
        mat["cheet_transmission_strength"] = 0.25
        mat["cheet_transmission"] = [0.55, 0.65, 0.25]
        mat["cheet_cuticle"] = 0.25
        mat["cheet_cuticle_roughness"] = 0.35
    return mat


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def shade_at(z):
    """The light left at height z of a tree that stands among others."""
    up = min(max(z / (HEIGHT * FOREST_TOP), 0.0), 1.0)
    return 1 - FOREST_SHADE * (1 - up * up * (3 - 2 * up))


class Parts:
    """Faces by object: positions, UVs and per-corner normals."""

    def __init__(self):
        self.verts, self.faces, self.uvs, self.normals = [], [], [], []

    def quad(self, corners, uvs, normals):
        base = len(self.verts)
        self.verts.extend(corners)
        self.faces.append((base, base + 1, base + 2, base + 3))
        self.uvs.append(uvs)
        self.normals.append(normals)

    def build(self, name, mat):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([tuple(v) for v in self.verts], [], self.faces)
        layer = mesh.uv_layers.new(name="UVMap")
        for face, uvs in zip(mesh.polygons, self.uvs):
            for loop, uv in zip(face.loop_indices, uvs):
                layer.data[loop].uv = uv
        corner = [tuple(n) for ns in self.normals for n in ns]
        mesh.normals_split_custom_set(corner)
        shades = mesh.color_attributes.new("shade", "FLOAT_COLOR", "CORNER")
        for loop in mesh.loops:
            shades.data[loop.index].color = (*[shade_at(mesh.vertices[loop.vertex_index].co.z)] * 3, 1)
        mesh.color_attributes.active_color = shades
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj


def unit(v):
    v = np.asarray(v, np.float64)
    return v / max(np.linalg.norm(v), 1e-9)


def limb(parts, a, b, r0, r1, sides=7, repeat=2.0):
    """A tapered cylinder from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = unit(b - a)
    side = unit(np.cross(axis, [0, 0, 1]) if abs(axis[2]) < 0.99 else np.cross(axis, [1, 0, 0]))
    other = np.cross(axis, side)
    v1 = np.linalg.norm(b - a) / repeat
    for i in range(sides):
        a0, a1 = math.tau * i / sides, math.tau * (i + 1) / sides
        d0 = side * math.cos(a0) + other * math.sin(a0)
        d1 = side * math.cos(a1) + other * math.sin(a1)
        u0, u1 = i / sides * 2, (i + 1) / sides * 2
        parts.quad([a + d0 * r0, a + d1 * r0, b + d1 * r1, b + d0 * r1],
                   [(u0, 0), (u1, 0), (u1, v1), (u0, v1)], [d0, d1, d1, d0])


def card(parts, base, along, across, length, width, normal_of):
    """A spray card from base along `along` for `length`, `width` wide
    across `across`, both faces, its tip at v = 0 where the wind moves it
    most. normal_of(point) gives the shading normal: round over the crown,
    so the crown shades as a volume, and turned toward the card's own by
    SPRAY_LEAN, so its branches show."""
    along, across = unit(along), unit(across)
    h = across * width * 0.5
    tip = base + along * length
    corners = [base - h, base + h, tip + h, tip - h]
    uvs = [(0, 1), (1, 1), (1, 0), (0, 0)]
    face = np.cross(corners[1] - corners[0], corners[3] - corners[0])
    lean = unit(face) * SPRAY_LEAN * (1 if np.dot(face, normal_of(base)) > 0 else -1)
    normals = [unit(normal_of(c) + lean) for c in corners]
    # Front face counter-clockwise toward the shading normal, then the back.
    if np.dot(face, normals[0]) < 0:
        corners, uvs, normals = corners[::-1], uvs[::-1], normals[::-1]
    parts.quad(corners, uvs, normals)
    parts.quad(corners[::-1], uvs[::-1], normals[::-1])


def crown_normal(centre_z, lift):
    """Out from the trunk at the point's height, raised a little."""
    def normal(p):
        out = np.array([p[0], p[1], 0.0])
        if np.linalg.norm(out) < 1e-3:
            out = np.array([0.0, 0.0, 1.0])
        return unit(unit(out) + np.array([0, 0, lift + 0.3 * (p[2] - centre_z) / HEIGHT]))
    return normal


def conifer(rng, bark, foliage, first, spacing, branches, reach, droop, cards, tuft):
    """A spire: whorls of branches from `first` up, each reaching
    reach * (share of the crown above it), drooping `droop` radians,
    carrying `cards` spray cards."""
    limb(bark, [0, 0, -0.3], [0, 0, HEIGHT * 0.97], HEIGHT * 0.018, HEIGHT * 0.002)
    normal = crown_normal(HEIGHT * 0.45, lift=0.7)
    h = first
    while h < HEIGHT - 0.4:
        share = (HEIGHT - h) / (HEIGHT - first)
        turn = rng.uniform(0, math.tau)
        for k in range(branches):
            azimuth = turn + math.tau * k / branches + rng.uniform(-0.25, 0.25)
            length = (reach * share ** 0.8 + 0.35) * rng.uniform(0.62, 1.12)
            tilt = -droop * (1 - share) + rng.uniform(-0.12, 0.12) + 0.15 * share
            along = np.array([math.cos(azimuth) * math.cos(tilt), math.sin(azimuth) * math.cos(tilt), math.sin(tilt)])
            flat = np.array([-math.sin(azimuth), math.cos(azimuth), 0.0])
            base = np.array([0.0, 0.0, h]) + along * HEIGHT * 0.01
            for c in range(cards):
                roll = (c - (cards - 1) / 2) * 0.9 + rng.uniform(-0.2, 0.2)
                across = flat * math.cos(roll) + np.cross(along, flat) * math.sin(roll)
                start = base + along * length * (0.0 if not tuft else 0.35)
                card(foliage, start, along, across, length * (1.0 if not tuft else 0.7), 0.62 * length + 0.4, normal)
        h += spacing * rng.uniform(0.85, 1.15)
    # The leader.
    top = np.array([0, 0, HEIGHT - 1.4])
    for c in range(2):
        across = np.array([math.cos(c * 1.57), math.sin(c * 1.57), 0])
        card(foliage, top, [0, 0, 1], across, 1.5, 0.7, normal)


def pine(rng, bark, foliage):
    """A Scots pine: a long bare trunk, a flat-topped crown of upswept limbs
    ending in tufts."""
    limb(bark, [0, 0, -0.3], [0, 0, HEIGHT * 0.9], HEIGHT * 0.02, HEIGHT * 0.006)
    normal = crown_normal(HEIGHT * 0.8, lift=0.5)
    for k in range(34):
        h = HEIGHT * rng.uniform(0.45, 0.93)
        azimuth = rng.uniform(0, math.tau)
        share = min(1.0, 1 - (h - HEIGHT * 0.6) / (HEIGHT * 0.33))
        length = HEIGHT * (0.05 + 0.12 * share) * rng.uniform(0.8, 1.15)
        tilt = rng.uniform(0.25, 0.6)
        along = np.array([math.cos(azimuth) * math.cos(tilt), math.sin(azimuth) * math.cos(tilt), math.sin(tilt)])
        start = np.array([0, 0, h])
        end = start + along * length
        limb(bark, start, end, HEIGHT * 0.006, HEIGHT * 0.002, sides=5)
        for t in range(11):
            twist = rng.uniform(0, math.tau)
            out = unit(along + np.array([math.cos(twist), math.sin(twist), rng.uniform(0.2, 0.6)]) * 0.6)
            flat = unit(np.cross(out, [0, 0, 1]))
            for c in range(2):
                across = flat * math.cos(c * 1.4) + np.cross(out, flat) * math.sin(c * 1.4)
                card(foliage, end - along * length * 0.07 * t, out, across, 1.1, 1.1, normal)


def beech(rng, bark, foliage):
    """A beech: a stout trunk forking into limbs under a rounded crown of
    leaf sprays."""
    fork = HEIGHT * 0.35
    limb(bark, [0, 0, -0.3], [0, 0, fork], HEIGHT * 0.025, HEIGHT * 0.018)
    centre = np.array([0, 0, HEIGHT * 0.62])
    radii = np.array([HEIGHT * 0.3, HEIGHT * 0.3, HEIGHT * 0.36])
    for k in range(5):
        azimuth = math.tau * k / 5 + rng.uniform(-0.3, 0.3)
        end = centre + np.array([math.cos(azimuth) * radii[0] * 0.5, math.sin(azimuth) * radii[1] * 0.5, rng.uniform(0, radii[2] * 0.5)])
        limb(bark, [0, 0, fork], end, HEIGHT * 0.012, HEIGHT * 0.004, sides=6)

    # Leaves in bunches over the crown, each lit as a ball of its own.
    for k in range(18):
        # Evenly over a sphere, its underside left out.
        z = 1 - 1.55 * (k + 0.5) / 18
        round_ = k * math.pi * (3 - math.sqrt(5)) + rng.uniform(-0.3, 0.3)
        d = np.array([math.sqrt(1 - z * z) * math.cos(round_), math.sqrt(1 - z * z) * math.sin(round_), z])
        bunch = centre + d * radii * rng.uniform(0.62, 0.8)
        size = rng.uniform(2.0, 3.1)

        def normal(p):
            return unit(unit(np.asarray(p) - bunch) + 0.7 * d + np.array([0, 0, 0.3]))

        for _ in range(20):
            out = unit(np.array([rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)]) + 0.6 * d)
            p = bunch + out * size * rng.uniform(0.45, 0.95)
            along = unit(out + np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 0.1]))
            flat = unit(np.cross(along, [0, 0, 1]) if abs(along[2]) < 0.95 else np.cross(along, [1, 0, 0]))
            roll = rng.uniform(-0.8, 0.8)
            across = flat * math.cos(roll) + np.cross(along, flat) * math.sin(roll)
            card(foliage, p - along * 1.0, along, across, 2.4, 2.3, normal)


def srgb(c):
    return [x / 255 for x in c]


SPECIES = {
    # Norway spruce: dark, dense, drooping tiers to the ground's reach.
    "spruce": dict(
        build=lambda rng, b, f: conifer(rng, b, f, first=2.2, spacing=0.5, branches=7, reach=HEIGHT * 0.19, droop=0.35, cards=3, tuft=False),
        needles=[srgb((44, 84, 44)), srgb((56, 98, 48)), srgb((34, 70, 40))], twig=srgb((58, 60, 38)),
        spray=dict(needle_length=26, density=0.9, angle=55), bark=srgb((92, 70, 58)), ridges=9),
    # European larch: soft light green tufts on sparser, drooping tiers.
    "larch": dict(
        build=lambda rng, b, f: conifer(rng, b, f, first=3.0, spacing=0.6, branches=6, reach=HEIGHT * 0.17, droop=0.5, cards=3, tuft=False),
        needles=[srgb((78, 116, 52)), srgb((90, 130, 58)), srgb((64, 102, 46))], twig=srgb((84, 84, 54)),
        spray=dict(needle_length=24, density=0.8, angle=65), bark=srgb((110, 84, 70)), ridges=12),
    # Scots pine: blue-green tufts high on an orange-brown trunk.
    "pine": dict(
        build=pine,
        needles=[srgb((50, 86, 56)), srgb((62, 100, 62)), srgb((40, 74, 50))], twig=srgb((72, 72, 50)),
        spray=dict(needle_length=44, density=0.7, angle=40), bark=srgb((122, 90, 70)), ridges=7),
    # Beech: the valley floor's broadleaf.
    "beech": dict(
        build=beech, leaves=[srgb((66, 100, 42)), srgb((80, 114, 48)), srgb((54, 86, 38))], twig=srgb((90, 80, 70)),
        bark=srgb((140, 136, 128)), ridges=3),
}


# ---------------------------------------------------------------------------
# Impostor baking
# ---------------------------------------------------------------------------


def hemi_octahedral(u, v):
    """The direction (Blender frame, Z up) at atlas point (u, v) in [0, 1]:
    o in [-1, 1]^2, x = (o.x + o.y) / 2 and y = (o.x - o.y) / 2 in the engine
    frame (x right, z toward the viewer), up the rest."""
    ox, oy = u * 2 - 1, v * 2 - 1
    ex, ez = (ox + oy) * 0.5, (ox - oy) * 0.5
    ey = 1 - abs(ex) - abs(ez)
    e = unit([ex, ey, ez])
    return np.array([e[0], -e[2], e[1]])  # engine (x, y, z) -> Blender (x, -z, y)


def frame_basis(f):
    """The view's right and up, engine frame, as impostor.wgsl takes them:
    right = normalize(cross(Y, f)), or X straight down; up = cross(f, right)."""
    right = np.cross([0, 1, 0], f)
    right = unit(right) if np.linalg.norm(right) > 1e-4 else np.array([1.0, 0, 0])
    return right, np.cross(f, right)


def bake_material(source, mode, distance, radius):
    """Emission-only twin of `source`: colour, normal or depth."""
    mat = bpy.data.materials.new(f"{source.name}-{mode}")
    mat.use_nodes = True
    mat.use_backface_culling = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = [n for n in source.node_tree.nodes if n.type == "TEX_IMAGE"][0].image
    emission = nodes.new("ShaderNodeEmission")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    cut = nodes.new("ShaderNodeMath")
    cut.operation = "GREATER_THAN"
    cut.inputs[1].default_value = 0.5
    links.new(tex.outputs["Alpha"], cut.inputs[0])
    links.new(cut.outputs[0], mix.inputs[0])
    links.new(transparent.outputs[0], mix.inputs[1])
    links.new(emission.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    if mode == "color":
        shades = nodes.new("ShaderNodeVertexColor")
        shades.layer_name = "shade"
        shaded = nodes.new("ShaderNodeVectorMath")
        shaded.operation = "MULTIPLY"
        links.new(tex.outputs["Color"], shaded.inputs[0])
        links.new(shades.outputs["Color"], shaded.inputs[1])
        links.new(shaded.outputs[0], emission.inputs["Color"])
    elif mode == "occlusion":
        # White, lit only by a white sky: what reaches the film is how much
        # of the sky the surface sees about its (crown) normal, the cards'
        # cut-outs letting it through.
        diffuse = nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs["Color"].default_value = (1, 1, 1, 1)
        links.new(diffuse.outputs[0], mix.inputs[2])
    elif mode == "normal":
        geometry = nodes.new("ShaderNodeNewGeometry")
        scale = nodes.new("ShaderNodeVectorMath")
        scale.operation = "MULTIPLY_ADD"
        scale.inputs[1].default_value = (0.5, 0.5, 0.5)
        scale.inputs[2].default_value = (0.5, 0.5, 0.5)
        links.new(geometry.outputs["Normal"], scale.inputs[0])
        links.new(scale.outputs[0], emission.inputs["Color"])
    else:
        camera = nodes.new("ShaderNodeCameraData")
        ramp = nodes.new("ShaderNodeMapRange")
        ramp.inputs["From Min"].default_value = distance - radius
        ramp.inputs["From Max"].default_value = distance + radius
        ramp.inputs["To Min"].default_value = 1.0
        ramp.inputs["To Max"].default_value = 0.0
        links.new(camera.outputs["View Z Depth"], ramp.inputs["Value"])
        links.new(ramp.outputs["Result"], emission.inputs["Color"])
    return mat


def use_gpu():
    """Cycles on the first GPU backend this machine has, else the CPU."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            bpy.context.scene.cycles.device = "GPU"
            print(f"[cycles] {backend}: {', '.join(d.name for d in gpus)}", flush=True)
            return
    print("[cycles] CPU", flush=True)


def single_sided(obj):
    """A copy of a foliage object with each card's back face (every second
    face, as card() adds them) taken away, its custom normals kept."""
    mesh = obj.data.copy()
    keep = [i for i in range(len(mesh.polygons)) if i % 2 == 0]
    normals = [tuple(mesh.corner_normals[loop].vector) for i in keep for loop in mesh.polygons[i].loop_indices]
    verts = [v.co.copy() for v in mesh.vertices]
    faces = [tuple(mesh.polygons[i].vertices) for i in keep]
    uvs = [tuple(mesh.uv_layers[0].data[loop].uv) for i in keep for loop in mesh.polygons[i].loop_indices]
    single = bpy.data.meshes.new(f"{obj.name}-single")
    single.from_pydata([tuple(v) for v in verts], [], faces)
    layer = single.uv_layers.new(name="UVMap")
    for k, uv in enumerate(uvs):
        layer.data[k].uv = uv
    single.normals_split_custom_set(normals)
    single.materials.append(obj.material_slots[0].material)
    bpy.data.meshes.remove(mesh)
    copy = bpy.data.objects.new(single.name, single)
    copy.matrix_world = obj.matrix_world
    bpy.context.scene.collection.objects.link(copy)
    return copy


def filled(cell):
    """`cell` with what no surface covers taking on the values nearest it, so
    that its smaller copies keep the crown's edge as it is."""
    levels = [np.concatenate([cell[..., :3] * cell[..., 3:], cell[..., 3:]], -1)]
    while levels[-1].shape[0] > 1:
        n = levels[-1].shape[0] // 2
        levels.append(levels[-1].reshape(n, 2, n, 2, 4).mean((1, 3)))
    values = levels[-1][..., :3] / np.maximum(levels[-1][..., 3:], 1e-6)
    for level in reversed(levels[:-1]):
        wide = values.repeat(2, 0).repeat(2, 1)
        own = level[..., :3] / np.maximum(level[..., 3:], 1e-6)
        values = np.where(level[..., 3:] > 0.01, own, wide)
    return np.concatenate([values, cell[..., 3:]], -1)


def gaps(cell, radius):
    """How far each texel of a view's depths lies in a gap, 0 to 1."""
    reach = round(GAP_REACH / (2 * radius) * CELL)
    total = np.pad(np.stack([cell[..., 0] * cell[..., 3], cell[..., 3]], -1), ((reach + 1, reach), (reach + 1, reach), (0, 0))).cumsum(0).cumsum(1)
    side = 2 * reach + 1
    sums = total[side:, side:] - total[:-side, side:] - total[side:, :-side] + total[:-side, :-side]
    around = sums[..., 0] / np.maximum(sums[..., 1], 1e-6)
    return np.clip((around - cell[..., 0]) * 2 * radius / GAP_DEPTH, 0, 1)


def bake(objects, centre, radius, name):
    scene = bpy.context.scene
    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    scene.eevee.taa_render_samples = 1
    scene.render.film_transparent = True
    size = CELL * SUPERSAMPLE
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    camera_data = bpy.data.cameras.new("impostor")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 2 * radius
    distance = radius * 3
    camera_data.clip_start = distance - radius * 1.2
    camera_data.clip_end = distance + radius * 1.2
    camera = bpy.data.objects.new("impostor", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    originals = [[slot.material for slot in o.material_slots] for o in objects]
    atlases = {}
    path = OUT / "bake.png"
    eevee = scene.render.engine
    world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (1, 1, 1, 1)
    background.inputs["Strength"].default_value = 1.0
    scene.world = world
    scene.cycles.samples = OCCLUSION_SAMPLES
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.transparent_max_bounces = 128
    # The scene stays built between the views, and the GPU traces if it can.
    scene.render.use_persistent_data = True
    use_gpu()
    # A card is two faces in one place, one per side, both with the crown's
    # normal: a sky ray from the face turned away from that normal goes
    # straight into its twin. The occlusion pass sees one face per card.
    twins = {o.name: single_sided(o) for o in objects if o.name.endswith("-foliage")}
    for mode in ("color", "normal", "depth", "occlusion"):
        scene.render.engine = "CYCLES" if mode == "occlusion" else eevee
        # Occlusion has no fine detail: it renders at the atlas's own size.
        k = 1 if mode == "occlusion" else SUPERSAMPLE
        size = CELL * k
        scene.render.resolution_x = scene.render.resolution_y = size
        scene.view_settings.view_transform = "Standard" if mode == "color" else "Raw"
        for o in objects:
            single = twins.get(o.name)
            if single:
                o.hide_render = mode == "occlusion"
                single.hide_render = mode != "occlusion"
        for o, mats in zip(objects, originals):
            for slot, m in zip(o.material_slots, mats):
                slot.material = bake_material(m, mode, distance, radius)
            if o.name in twins:
                twins[o.name].material_slots[0].material = o.material_slots[0].material
        atlas = np.zeros((FRAMES * CELL, FRAMES * CELL, 4), np.float32)
        for j in range(FRAMES):
            for i in range(FRAMES):
                f_blender = hemi_octahedral((i + 0.5) / FRAMES, (j + 0.5) / FRAMES)
                f = np.array([f_blender[0], f_blender[2], -f_blender[1]])
                right, up = frame_basis(f)
                up_blender = np.array([up[0], -up[2], up[1]])
                right_blender = np.array([right[0], -right[2], right[1]])
                camera.location = tuple(np.asarray(centre) + f_blender * distance)
                # The camera looks down its -Z, with +Y up and +X right.
                rotation = np.column_stack([right_blender, up_blender, f_blender])
                from mathutils import Matrix
                camera.matrix_world = Matrix.Translation(camera.location) @ Matrix(rotation.tolist()).to_4x4()
                scene.render.filepath = str(path)
                bpy.ops.render.render(write_still=True)
                img = bpy.data.images.load(str(path))
                px = np.empty(size * size * 4, np.float32)
                img.pixels.foreach_get(px)
                bpy.data.images.remove(img)
                px = px.reshape(size, size, 4)[::-1]  # rows top-down
                a = px[..., 3:4]
                # Averaged down, the colour weighted by coverage.
                cov = a.reshape(CELL, k, CELL, k, 1).mean((1, 3))
                rgb = (px[..., :3] * a).reshape(CELL, k, CELL, k, 3).mean((1, 3)) / np.maximum(cov, 1e-6)
                cell = np.concatenate([rgb, cov], -1)
                if mode == "normal":
                    # Blender world -> engine -> the view's own frame (right,
                    # up, toward the viewer): the tangent space the impostor's
                    # quad shades in.
                    n = cell[..., :3] * 2 - 1
                    n = np.stack([n[..., 0], n[..., 2], -n[..., 1]], -1)
                    n = np.stack([n @ right, n @ up, n @ f], -1)
                    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
                    cell[..., :3] = n * 0.5 + 0.5
                if mode == "depth":
                    cell[..., :3] = gaps(cell, radius)[..., None]
                cell = filled(cell)
                # Rows from the top: v runs down the atlas as j does.
                atlas[j * CELL:(j + 1) * CELL, i * CELL:(i + 1) * CELL] = cell
        atlases[mode] = atlas
        print(f"[bake] {name} {mode}", flush=True)
    for o, mats in zip(objects, originals):
        for slot, m in zip(o.material_slots, mats):
            slot.material = m
    path.unlink(missing_ok=True)
    bpy.data.objects.remove(camera)
    for o in objects:
        o.hide_render = False
    for single in twins.values():
        bpy.data.objects.remove(single)
    bpy.data.worlds.remove(world)
    scene.render.engine = eevee
    occlusion = np.clip(atlases["occlusion"][..., 0], 0, 1)
    # The occlusion map, as glTF packs it: occlusion in red, roughness and
    # metalness left to the material's factors. It dims the sky's light.
    packed = np.stack([1 - SKY_SHADOW * (1 - occlusion), np.ones_like(occlusion), np.zeros_like(occlusion), np.ones_like(occlusion)], -1)
    # The share of the sun's light its own shadows leave inside the crown, which
    # the impostor's flat quad cannot cast: in the normals' alpha.
    color = atlases["color"]
    shade = ((1 - CROWN_SHADOW) + CROWN_SHADOW * occlusion[..., None]) * (1 - GAP_SHADOW * atlases["depth"][..., :1])
    shade *= CROWN_LIGHT * color[..., 3:].sum() / (shade * color[..., 3:]).sum()
    second = np.concatenate([atlases["normal"][..., :3], shade], -1)
    return color, second, packed


def write_impostor(path, color, second, packed):
    """One quad whose material carries the atlases: base colour, the normals
    and the sun's share in the normal slot, and the sky occlusion in the metal-rough slot's red.
    Little light comes through: a leaf's is not what a whole crown lets by."""
    to8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    positions = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
    octa = np.zeros((4, 2), np.int16)
    octa[:, 1] = 32767
    tangent = np.zeros((4, 2), np.int16)
    tangent[:, 0] = 32767
    sign = np.ones(4, np.int8)
    color_attr = np.full((4, 4), 255, np.uint8)
    color_attr[:, 3] = 0  # The material index.
    indices = np.array([0, 1, 2, 0, 2, 3], np.uint16)
    pixels = [to8(color).tobytes(), to8(second).tobytes(), to8(packed).tobytes()]
    side = color.shape[0]
    textures = []
    offset = 0
    for kind, data in zip(("color", "normal", "occlusion"), pixels):
        textures.append(dict(width=side, height=side, name=f"{path.stem}-{kind}", offset=offset, length=len(data)))
        offset += len(data)
    material = dict(
        baseColor=[1, 1, 1, 1], roughness=LEAF_ROUGHNESS, metallic=0, normalScale=1, emissive=[0, 0, 0],
        alphaCutoff=0.5, baseColorTexture=0, normalTexture=1, metallicRoughnessTexture=2,
        emissiveTexture=-1, transmissionTexture=-1, transmission=[0.55, 0.65, 0.25], transmissionStrength=0.06,
        windAmplitude=0, cuticle=0, cuticleRoughness=0.35, water=False, overlay=False, doubleSided=True,
        impostor=FRAMES)
    meta = json.dumps(dict(materials=[material], textures=textures), separators=(",", ":")).encode()
    payload = b"".join(pixels)
    bounds = [-1, -1, 0, 1, 1, 0]
    header = struct.pack("<8s6I6f2I", b"CHEETMSH", 3, 2, 4, 6, 0, 0, *bounds, len(meta), len(payload))
    body = b"".join([header, positions.tobytes(), uv.tobytes(), octa.tobytes(), tangent.tobytes(),
                     sign.tobytes(), color_attr.tobytes(), indices.tobytes(), meta, payload])
    path.write_bytes(gzip.compress(body, 6, mtime=0))


# ---------------------------------------------------------------------------


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    # TREES_ONLY=spruce,pine re-bakes just those, keeping the others' entries.
    only = [n for n in os.environ.get("TREES_ONLY", "").split(",") if n]
    if only and (OUT / "trees.json").exists():
        info = json.loads((OUT / "trees.json").read_text())
    for name, s in SPECIES.items():
        if only and name not in only:
            continue
        clear()
        rng = random.Random(name)
        if "leaves" in s:
            spray = paint_leaves(rng, s["leaves"], s["twig"])
        else:
            spray = paint_spray(rng, s["needles"], s["twig"], **s["spray"])
        foliage_mat = material(f"{name}-foliage", image(f"{name}-foliage", spray), True, LEAF_ROUGHNESS)
        bark_mat = material(f"{name}-bark", image(f"{name}-bark", paint_bark(rng, s["bark"], s["ridges"])), False, 0.9)
        bark, foliage = Parts(), Parts()
        s["build"](rng, bark, foliage)
        objects = [bark.build(f"{name}-bark", bark_mat), foliage.build(f"{name}-foliage", foliage_mat)]
        depsgraph = bpy.context.evaluated_depsgraph_get()
        vertices, triangles = cheet_export.export_mesh(str(OUT / f"{name}.cheetmesh"), objects, depsgraph)
        print(f"[tree] {name}: {vertices} vertices, {triangles} triangles", flush=True)
        points = np.array(bark.verts + foliage.verts)
        lo, hi = points.min(0), points.max(0)
        centre = (lo + hi) / 2
        radius = float(np.linalg.norm(points - centre, axis=1).max()) * 1.02
        color, second, packed = bake(objects, centre, radius, name)
        write_impostor(OUT / f"{name}-impostor.cheetmesh", color, second, packed)
        # Engine frame: (x, y, z) -> (x, z, -y).
        info[name] = dict(centre=[float(centre[0]), float(centre[2]), float(-centre[1])], radius=radius,
                          height=HEIGHT, frames=FRAMES, triangles=triangles)
    (OUT / "trees.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"[done] {OUT}", flush=True)


main()
