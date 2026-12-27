"""Textures painted from numbers: nothing is downloaded, nothing is drawn by hand.

A Canvas is a flat surface seen from the front, measured in metres from its
middle, +x right and +y up. Whatever is painted on it can change its colour,
roughness, metalness, height, occlusion and glow at once, so a screw is dark
round its edge, shiny, and stands proud. `material()` turns it into the
images the game reads.

A grain (`Grain`) is a tile that repeats without a seam.

Colours are sRGB "#rrggbb". Heights are metres.
"""
import math
from functools import lru_cache
from pathlib import Path

import bpy
import numpy as np

FONTS = Path(__file__).resolve().parents[2] / "assets" / "fonts"
SUPER = 4       # Samples along a texel's side, for lettering's edges.


def rgb(color):
    if isinstance(color, str):
        return np.array([int(color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)
    return np.asarray(color, np.float32)


def linear(color):
    c = rgb(color)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def load_font(name):
    return bpy.data.fonts.load(str(FONTS / f"{name}.ttf"), check_existing=True)


@lru_cache(maxsize=4096)
def lettering(body, font):
    """The text's triangles at size 1, its baseline's left end at the origin:
    (n, 3, 2), and how tall a capital stands."""
    def triangles(text):
        cu = bpy.data.curves.new("lettering", "FONT")
        cu.body, cu.size, cu.font, cu.resolution_u = text, 1.0, load_font(font), 5
        ob = bpy.data.objects.new("lettering", cu)
        bpy.context.scene.collection.objects.link(ob)
        me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        me.calc_loop_triangles()
        out = np.array([[me.vertices[i].co[:2] for i in t.vertices] for t in me.loop_triangles], np.float64)
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.curves.remove(cu)
        return out.reshape(-1, 3, 2)
    return triangles(body), float(triangles("H")[..., 1].max())


def make_image(name, rgba, color):
    """An image from rows top-down, values as stored. `color`: sRGB, else data."""
    h, w = rgba.shape[:2]
    old = bpy.data.images.get(name)
    if old:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.colorspace_settings.name = "sRGB" if color else "Non-Color"
    img.pixels.foreach_set(np.ascontiguousarray(rgba[::-1], np.float32).ravel())
    img.pack()
    return img


def normals_from(height, texel, wrap):
    """Tangent-space normals (+Y up the image) of a height map in metres."""
    if wrap:
        dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * texel)
        dy = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) / (2 * texel)
    else:
        dx, dy = np.gradient(height, texel, axis=1), -np.gradient(height, texel, axis=0)
    n = np.stack([-dx, -dy, np.ones_like(height)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def material(name, color="#808080", rough=0.5, metal=0.0, tile=1.0, base=None, normal=None, orm=None,
             emission=None, glow=0.0, normal_scale=1.0):
    """A material as cheet's exporter reads it. `base`, `normal`, `orm`
    (occlusion, roughness, metalness) and `emission` are images; without them
    the numbers stand. `glow` is how strongly it emits `emission`, an image
    or a colour. `tile`: metres a repeat covers where UVs are projected."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")

    def texture(image):
        node = nodes.new("ShaderNodeTexImage")
        node.image = image
        return node.outputs["Color"]

    bsdf.inputs["Base Color"].default_value = (*map(float, linear(color)), 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Emission Strength"].default_value = glow
    if base is not None:
        links.new(texture(base), bsdf.inputs["Base Color"])
    if orm is not None:
        split = nodes.new("ShaderNodeSeparateColor")
        links.new(texture(orm), split.inputs["Color"])
        links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
        links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    if normal is not None:
        bump = nodes.new("ShaderNodeNormalMap")
        bump.inputs["Strength"].default_value = normal_scale
        links.new(texture(normal), bump.inputs["Color"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if emission is not None:
        if isinstance(emission, str):
            bsdf.inputs["Emission Color"].default_value = (*map(float, linear(emission)), 1.0)
        else:
            links.new(texture(emission), bsdf.inputs["Emission Color"])
    mat.diffuse_color = (*map(float, linear(color)), 1.0)
    mat["tile"] = tile
    return mat


# ---------------------------------------------------------------------------
# Shapes: functions of (x, y) in metres giving the distance to an edge,
# negative inside. Combine them with np.maximum (both) and np.minimum (either).
# ---------------------------------------------------------------------------
def circle(cx, cy, r):
    return lambda x, y: np.hypot(x - cx, y - cy) - r, (cx - r, cy - r, cx + r, cy + r)


def ring(cx, cy, r0, r1):
    mid, half = (r0 + r1) / 2, (r1 - r0) / 2
    return lambda x, y: np.abs(np.hypot(x - cx, y - cy) - mid) - half, (cx - r1, cy - r1, cx + r1, cy + r1)


def arc(cx, cy, r0, r1, a0, a1):
    """A band between two angles, clockwise from straight up, radians."""
    mid, half, span = (a0 + a1) / 2, (r1 - r0) / 2, (a1 - a0) / 2

    def distance(x, y):
        r = np.hypot(x - cx, y - cy)
        turn = (np.arctan2(x - cx, y - cy) - mid + math.pi) % math.tau - math.pi
        return np.maximum(np.abs(r - (r0 + r1) / 2) - half, (np.abs(turn) - span) * r)
    return distance, (cx - r1, cy - r1, cx + r1, cy + r1)


def line(x0, y0, x1, y1, width, square=True):
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    ux, uy, h = dx / length, dy / length, width / 2

    def distance(x, y):
        along, across = (x - x0) * ux + (y - y0) * uy, np.abs((y - y0) * ux - (x - x0) * uy)
        if square:
            return np.maximum(np.abs(along - length / 2) - length / 2, across - h)
        return np.hypot(np.maximum(np.abs(along - length / 2) - length / 2, 0), across) - h
    return distance, (min(x0, x1) - width, min(y0, y1) - width, max(x0, x1) + width, max(y0, y1) + width)


def tick(cx, cy, angle, r0, r1, width):
    """A dial's mark: `angle` clockwise from straight up, radians."""
    s, c = math.sin(angle), math.cos(angle)
    return line(cx + s * r0, cy + c * r0, cx + s * r1, cy + c * r1, width)


def box(cx, cy, hx, hy, r=0.0):
    def distance(x, y):
        qx, qy = np.abs(x - cx) - hx + r, np.abs(y - cy) - hy + r
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    return distance, (cx - hx, cy - hy, cx + hx, cy + hy)


def polygon(points):
    a = np.array(points, float)
    b = np.roll(a, -1, 0)

    def distance(x, y):
        best, inside = np.full(np.broadcast(x, y).shape, np.inf), np.zeros(np.broadcast(x, y).shape, bool)
        for (px, py), (qx, qy) in zip(a, b):
            ex, ey = qx - px, qy - py
            t = np.clip(((x - px) * ex + (y - py) * ey) / max(ex * ex + ey * ey, 1e-18), 0, 1)
            best = np.minimum(best, np.hypot(x - px - t * ex, y - py - t * ey))
            if py != qy:
                inside ^= ((py > y) != (qy > y)) & (x < px + (y - py) * ex / ey)
        return np.where(inside, -best, best)
    return distance, (*a.min(0), *a.max(0))


def outlined(shape, width):
    """The line round a shape's edge."""
    f, (x0, y0, x1, y1) = shape
    return lambda x, y: np.abs(f(x, y)) - width / 2, (x0 - width, y0 - width, x1 + width, y1 + width)


class Canvas:
    def __init__(self, name, width, height, density, color="#808080", rough=0.5, metal=0.0):
        """`density`: texels a metre. A dial close to the eye wants 10,000 or
        so (0.1 mm); sides are rounded up to a multiple of 4."""
        self.name, self.width, self.height = name, width, height
        self.w, self.h = (max(4, 4 * math.ceil(side * density / 4)) for side in (width, height))
        assert max(self.w, self.h) <= 4096, f"{name}: {self.w}x{self.h}"
        self.texel = width / self.w
        self.color = np.empty((self.h, self.w, 3), np.float32)
        self.color[:] = rgb(color)
        self.rough = np.full((self.h, self.w), rough, np.float32)
        self.metal = np.full((self.h, self.w), metal, np.float32)
        self.relief = np.zeros((self.h, self.w), np.float32)
        self.shade = np.ones((self.h, self.w), np.float32)
        self.glow = np.zeros((self.h, self.w, 3), np.float32)
        self.made = None

    def uv(self, x, y):
        """Where a point of the canvas lies in its texture."""
        return x / self.width + 0.5, y / self.height + 0.5

    def grid(self):
        """Every texel's x and y, metres, for painting by a formula straight
        into `color`, `rough`, `metal`, `relief`, `shade` and `glow`."""
        x = (np.arange(self.w) + 0.5) / self.w * self.width - self.width / 2
        y = self.height / 2 - (np.arange(self.h) + 0.5) / self.h * self.height
        return np.meshgrid(x, y)

    def window(self, bounds):
        """The rows and columns a box in metres covers."""
        x0, y0, x1, y1 = bounds
        columns = slice(max(0, int((x0 / self.width + 0.5) * self.w) - 2), min(self.w, int((x1 / self.width + 0.5) * self.w) + 3))
        rows = slice(max(0, int((0.5 - y1 / self.height) * self.h) - 2), min(self.h, int((0.5 - y0 / self.height) * self.h) + 3))
        return rows, columns

    def apply(self, rows, columns, share, color=None, rough=None, metal=None, height=None, shade=None, glow=None):
        """Mixes `share` (0..1 a texel) of what is given over a window. `height`
        is added; `shade` multiplies the light the surroundings send."""
        if color is not None:
            self.color[rows, columns] += (rgb(color) - self.color[rows, columns]) * share[..., None]
        if glow is not None:
            self.glow[rows, columns] += (rgb(glow) - self.glow[rows, columns]) * share[..., None]
        for layer, value in ((self.rough, rough), (self.metal, metal)):
            if value is not None:
                layer[rows, columns] += (value - layer[rows, columns]) * share
        if height is not None:
            self.relief[rows, columns] += height * share
        if shade is not None:
            self.shade[rows, columns] *= 1 + (shade - 1) * share

    def fill(self, shape, soft=0.0, **paint):
        """Paints a shape; `soft` metres of fade across its edge."""
        distance, bounds = shape
        x0, y0, x1, y1 = bounds
        rows, columns = self.window((x0 - soft, y0 - soft, x1 + soft, y1 + soft))
        if rows.stop <= rows.start or columns.stop <= columns.start:
            return
        x = (np.arange(columns.start, columns.stop) + 0.5) / self.w * self.width - self.width / 2
        y = self.height / 2 - (np.arange(rows.start, rows.stop) + 0.5) / self.h * self.height
        x, y = np.meshgrid(x, y)
        share = np.clip(0.5 - distance(x, y) / max(self.texel, soft), 0, 1)
        self.apply(rows, columns, share.astype(np.float32), **paint)

    def text(self, body, x, y, size, align="center", font="BarlowCondensed-SemiBold", turn=0.0, stretch=1.0, **paint):
        """Lettering whose capitals stand `size` metres tall, centred in height
        on `y`. `turn` clockwise, radians, about (x, y); `stretch` its width."""
        triangles, capital = lettering(body, font)
        if not len(triangles):
            return
        t = triangles / capital * size * (stretch, 1.0)
        width = t[..., 0].max()
        t = t - ({"left": 0.0, "center": width / 2, "right": width}[align], size / 2)
        s, c = math.sin(turn), math.cos(turn)
        t = np.stack([t[..., 0] * c + t[..., 1] * s + x, t[..., 1] * c - t[..., 0] * s + y], -1)
        rows, columns = self.window((*t.reshape(-1, 2).min(0), *t.reshape(-1, 2).max(0)))
        if rows.stop <= rows.start or columns.stop <= columns.start:
            return
        # In samples, from the window's top left.
        px = ((t[..., 0] / self.width + 0.5) * self.w - columns.start) * SUPER
        py = ((0.5 - t[..., 1] / self.height) * self.h - rows.start) * SUPER
        covered = np.zeros(((rows.stop - rows.start) * SUPER, (columns.stop - columns.start) * SUPER), bool)
        for ax, ay in zip(px, py):
            c0, c1 = max(0, int(ax.min())), min(covered.shape[1], int(ax.max()) + 2)
            r0, r1 = max(0, int(ay.min())), min(covered.shape[0], int(ay.max()) + 2)
            if c1 <= c0 or r1 <= r0:
                continue
            gx, gy = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
            sides = [(ax[(k + 1) % 3] - ax[k]) * (gy - ay[k]) - (ay[(k + 1) % 3] - ay[k]) * (gx - ax[k]) for k in range(3)]
            covered[r0:r1, c0:c1] |= np.all([s >= 0 for s in sides], 0) | np.all([s <= 0 for s in sides], 0)
        share = covered.reshape(rows.stop - rows.start, SUPER, columns.stop - columns.start, SUPER).mean((1, 3))
        self.apply(rows, columns, share.astype(np.float32), **paint)

    def screw(self, x, y, r, turn=0.6, color="#8d9196", phillips=True):
        """A countersunk screw's head."""
        self.fill(circle(x, y, r * 1.22), soft=r * 0.3, shade=0.45, color="#141517")
        self.fill(circle(x, y, r), color=color, rough=0.34, metal=1.0, height=r * 0.12)
        for a in ((turn, turn + math.pi / 2) if phillips else (turn,)):
            s, c = math.sin(a) * r * 0.68, math.cos(a) * r * 0.68
            self.fill(line(x - s, y - c, x + s, y + c, r * 0.26), color="#1b1c1e", rough=0.7, metal=0.4, height=-r * 0.16, shade=0.5)

    def grain(self, grain, strength=1.0):
        """Lays a Grain's relief and roughness over the whole canvas."""
        x, y = self.grid()
        n = grain.height.shape[0]
        i, j = ((np.asarray(a / grain.tile % 1.0 * n, int)) % n for a in (-y, x))
        self.relief += grain.height[i, j] * strength
        self.rough = np.clip(self.rough + (grain.rough[i, j] - grain.rough.mean()) * strength, 0.02, 1.0)

    def material(self, glow=0.0, normal_scale=1.0):
        """Its material, made once. `glow`: how strongly painted glow shines
        (a lit display about 0.012: a day's sun drowns it, a night's eye
        reads by it)."""
        if self.made is None:
            ones = np.ones((self.h, self.w, 1), np.float32)
            base = make_image(self.name, np.concatenate([np.clip(self.color, 0, 1), ones], -1), True)
            orm = np.stack([self.shade, self.rough, self.metal, ones[..., 0]], -1)
            flat = all(np.ptp(orm[..., k]) < 1e-4 for k in range(3))
            normal = None
            if np.ptp(self.relief) > 0:
                n = normals_from(self.relief, self.texel, False)
                normal = make_image(self.name + "-normal", np.concatenate([n * 0.5 + 0.5, ones], -1), False)
            lit = self.glow.max() > 0 and glow > 0
            self.made = material(
                self.name, rough=float(self.rough.flat[0]), metal=float(self.metal.flat[0]), base=base, normal=normal,
                orm=None if flat else make_image(self.name + "-orm", np.clip(orm, 0, 1), False),
                emission=make_image(self.name + "-glow", np.concatenate([np.clip(self.glow, 0, 1), ones], -1), True) if lit else None,
                glow=glow, normal_scale=normal_scale)
        return self.made


# ---------------------------------------------------------------------------
# Grains
# ---------------------------------------------------------------------------
def noise(size, low, high, seed, falloff=1.0):
    """Seamless noise of waves `low` to `high` to the tile, -1..1 or so (its
    spread is a third)."""
    rng = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(size)[:, None] * size, np.fft.rfftfreq(size)[None] * size)
    band = np.where((f >= low) & (f <= high), 1.0 / np.maximum(f, 1.0) ** falloff, 0.0)
    out = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((size, size))) * band, (size, size))
    return (out / out.std() / 3).astype(np.float32)


def cells(size, count, seed, jitter=0.9):
    """Seamless irregular cells, `count` along the tile: how far each texel is
    from its nearest centre and from the edge to the next, in cells, and a
    random number a cell."""
    rng = np.random.default_rng(seed)
    centre = rng.random((count, count, 2)) * jitter + (1 - jitter) / 2
    value = rng.random((count, count))
    p = (np.arange(size) + 0.5) / size * count
    y, x = np.meshgrid(p, p, indexing="ij")
    iy, ix = y.astype(int), x.astype(int)
    first, second, which = np.full((size, size), 9.0), np.full((size, size), 9.0), np.zeros((size, size))
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            jy, jx = iy + dy, ix + dx
            c = centre[jy % count, jx % count]
            d = np.hypot(jy + c[..., 0] - y, jx + c[..., 1] - x)
            nearer = d < first
            second = np.where(nearer, first, np.minimum(second, d))
            which = np.where(nearer, value[jy % count, jx % count], which)
            first = np.where(nearer, d, first)
    return first.astype(np.float32), (second - first).astype(np.float32), which.astype(np.float32)


class Grain:
    """A seamless tile, `tile` metres along: relief in metres, roughness, and
    a tint that multiplies the colour (about 1)."""

    def __init__(self, name, tile, height, rough, tint=None, shade=None):
        self.name, self.tile, self.height = name, tile, height.astype(np.float32)
        size = height.shape[0]
        self.rough = np.broadcast_to(np.asarray(rough, np.float32), (size, size))
        self.tint = np.ones((size, size), np.float32) if tint is None else tint.astype(np.float32)
        self.shade = np.ones((size, size), np.float32) if shade is None else shade.astype(np.float32)
        self.images = {}

    def material(self, name, color, metal=0.0, rough=0.0, normal_scale=1.0):
        """This grain in a colour: `rough` is added to its roughness. Shares
        its normal map with every other colour of it."""
        size = self.height.shape[0]
        ones = np.ones((size, size, 1), np.float32)
        if "normal" not in self.images:
            n = normals_from(self.height, self.tile / size, True)
            self.images["normal"] = make_image(self.name + "-normal", np.concatenate([n * 0.5 + 0.5, ones], -1), False)
        key = (round(rough, 4), round(metal, 4))
        if key not in self.images:
            orm = np.stack([self.shade, np.clip(self.rough + rough, 0.02, 1), np.full_like(self.rough, metal), ones[..., 0]], -1)
            self.images[key] = make_image(f"{self.name}-orm-{len(self.images)}", orm, False)
        base = None
        if np.ptp(self.tint) > 0.004:
            c = np.clip(rgb(color) * self.tint[..., None], 0, 1)
            base = make_image(name + "-base", np.concatenate([c, ones], -1), True)
        return material(name, color=color, tile=self.tile, base=base, normal=self.images["normal"], orm=self.images[key], normal_scale=normal_scale)
