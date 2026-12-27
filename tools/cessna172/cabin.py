"""The inside of the cabin, but for the panel and the controls: the lining and
its windows' surrounds, the doors, the glareshield, everything overhead, the
floor, the seats and their belts.

Two ways of saying where something goes run through it. On the fuselage's
shell a place is (z, v) as in `frame.skin`, and `lining(z, v, h)` the point
`h` metres out of it; trim is cut out of that sheet. A fitting is built flat,
in the axes of a `Spot`: a along, b up, c out of whatever it is fixed to.
"""
import math
from functools import lru_cache

import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from . import frame as f
from . import paint
from .materials import M
from .paint import Canvas
from .part import Part, smoothstep

SIDES = (-1, 1)
FRONT_Z, REAR_Z = -0.80, 2.0          # The footwell's front; the baggage bulkhead.
QUARTER_Z = 1.28                      # Where the rear side windows' panels end.
GAP = 0.0016                          # Half the gap between two trim panels.


# ---------------------------------------------------------------------------
# The shell
# ---------------------------------------------------------------------------
@lru_cache
def shell():
    """The skin's right half as a table over z and v: (x off the centreline,
    y, and the way out of the section)."""
    zs, vs = np.linspace(-1.0, 2.1, 311), np.linspace(0.0, 1.0, 241)
    points = np.array([[f.skin(z, v)[:2] for v in vs] for z in zs]) - (f.CX, 0.0)
    along = np.gradient(points, axis=1)
    along[:, 0] = (1.0, 0.0)
    along[:, -1] = (-1.0, 0.0)
    out = np.stack([-along[..., 1], along[..., 0]], -1)
    return np.concatenate([points, out / np.linalg.norm(out, axis=-1, keepdims=True)], -1)


def lining(z, v, h=f.LINING):
    """The point `h` out of the skin (negative: inside) straight in from the
    skin's own (z, v), which `frame.skin` with an offset is not. `v` may run on
    past the bottom centreline."""
    v = (v + 1.0) % 2.0 - 1.0
    side, table = (1.0 if v >= 0 else -1.0), shell()
    i, j = (z + 1.0) / 0.01, abs(v) * 240
    i0, j0 = min(int(i), 309), min(int(j), 239)
    s, t = i - i0, j - j0
    x, y, nx, ny = ((1 - s) * ((1 - t) * table[i0, j0] + t * table[i0, j0 + 1])
                    + s * ((1 - t) * table[i0 + 1, j0] + t * table[i0 + 1, j0 + 1]))
    return np.array([f.CX + side * (x + nx * h), y + ny * h, z])


def kept_in(q, h):
    """The point, pushed straight in if it is less than `-h` inside the skin."""
    i = (q[2] + 1.0) / 0.01
    i0 = min(int(i), 309)
    x, y, nx, ny = (shell()[i0] * (1 - i + i0) + shell()[i0 + 1] * (i - i0)).T
    side = 1.0 if q[0] >= f.CX else -1.0
    dx, dy = side * (q[0] - f.CX) - x, q[1] - y
    k = int(np.argmin(dx * dx + dy * dy))
    n = np.array([nx[k], ny[k]]) / math.hypot(nx[k], ny[k])
    over = max(dx[k] * n[0] + dy[k] * n[1] - h, 0.0)
    return np.array([q[0] - side * n[0] * over, q[1] - n[1] * over, q[2]])


def room(z, y, spare=0.006):
    """How far off the centreline there is room beside the lining, `y` high
    in its lower half."""
    x, ys, nx, ny = shell()[round((z + 1.0) / 0.01)].T
    return float(np.interp(-y, -(ys + ny * f.LINING), x + nx * f.LINING)) - spare


def axes_at(z, v):
    """How the skin runs with z and with v there, and the unit normal inward."""
    e = 1e-3
    along = (lining(z + e, v, 0.0) - lining(z - e, v, 0.0)) / (2 * e)
    around = (lining(z, v + e, 0.0) - lining(z, v - e, 0.0)) / (2 * e)
    inward = np.cross(around, along)
    return along, around, inward / np.linalg.norm(inward)


def area(loop):
    a = np.array(loop)
    b = np.roll(a, -1, 0)
    return 0.5 * float(np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]))


def resample(loop, near=0.004, far=0.03):
    """The loop without points crowded together, nor far apart, in metres."""
    metric = (1.0, f.half_girth(0.0))
    out = [loop[0]]
    for q in loop[1:]:
        if math.dist(np.multiply(q, metric), np.multiply(out[-1], metric)) > near:
            out.append(q)
    if math.dist(np.multiply(out[0], metric), np.multiply(out[-1], metric)) <= near:
        out.pop()
    dense = []
    for a, b in zip(out, out[1:] + out[:1]):
        n = max(1, math.ceil(math.dist(np.multiply(a, metric), np.multiply(b, metric)) / far))
        dense += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    return dense


def outward(loop):
    """For every point of a loop on the shell, the step in (z, v) that takes
    it a metre straight away from what the loop encloses."""
    turn = 1.0 if area(loop) > 0 else -1.0
    out = []
    for i, (z, v) in enumerate(loop):
        along, around, inward = axes_at(z, v)
        before, after = ((along * (q[0] - p[0]) + around * (q[1] - p[1])) for p, q in ((loop[i - 1], (z, v)), ((z, v), loop[(i + 1) % len(loop)])))
        before, after = before / np.linalg.norm(before), after / np.linalg.norm(after)
        tangent = before + after
        half = max(np.linalg.norm(tangent) / 2, 0.55)
        away = np.cross(tangent / np.linalg.norm(tangent), inward) * turn / half
        step, *_ = np.linalg.lstsq(np.stack([along, around], 1), away, rcond=None)
        out.append(step)
    # (z, v) seen from inside is mirrored: check which way is out.
    grown = [tuple(np.add(p, np.multiply(d, 1e-4))) for p, d in zip(loop, out)]
    return np.array(out) * (1.0 if abs(area(grown)) > abs(area(loop)) else -1.0)


def grow(loop, width):
    """The loop moved out by `width` metres, one for all or one a point."""
    return [tuple(q) for q in np.array(loop) + outward(loop) * np.reshape(width, (-1, 1))]


def cut(keeps, holes):
    """What lies in every one of `keeps` and in none of `holes`, as a list of
    (outline, [holes])."""
    loops = [*keeps, *holes]
    points, edges = [], []
    for loop in loops:
        edges += [(len(points) + i, len(points) + (i + 1) % len(loop)) for i in range(len(loop))]
        points += [Vector((z, v)) for z, v in loop]
    out, _, faces, *_ = delaunay_2d_cdt(points, edges, [], 0, 1e-6)
    out = np.array([tuple(p) for p in out])
    middles = np.array([out[list(t)].mean(0) for t in faces])

    def within(loop):
        x, y = middles[:, 0][:, None], middles[:, 1][:, None]
        a = np.array(loop)
        b = np.roll(a, -1, 0)
        rise = np.where(b[:, 1] == a[:, 1], 1.0, b[:, 1] - a[:, 1])
        return np.sum(((a[:, 1] > y) != (b[:, 1] > y)) & (x < a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / rise), 1) % 2 == 1

    kept = np.all([within(k) for k in keeps], 0)
    for hole in holes:
        kept &= ~within(hole)
    sides = {(t[i], t[(i + 1) % len(t)]) for t, k in zip(faces, kept) if k for i in range(len(t))}
    follow = {a: b for a, b in sides if (b, a) not in sides}
    outer, inner = [], []
    while follow:
        first, at = follow.popitem()
        loop = [first]
        while at != first:
            loop.append(at)
            at = follow.pop(at)
        loop = [tuple(out[i]) for i in loop]
        if abs(area(loop)) > 2e-4:
            (outer if area(loop) > 0 else inner).append(loop)

    def holds(loop, q):
        return sum((a[1] > q[1]) != (b[1] > q[1]) and q[0] < a[0] + (q[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                   for a, b in zip(loop, loop[1:] + loop[:1])) % 2 == 1
    return [(loop, [h for h in inner if holds(loop, h[0])]) for loop in outer]


def strip(p, label, rows, mat, closed=False, toward=None, normals=None):
    """A sheet through rows of points; `toward` a point it faces, by default
    the cabin's middle. `normals` in rows too, where the mesh is too coarse
    to give them."""
    rows = np.array(rows, float)
    count, length = rows.shape[:2]
    verts = rows.reshape(-1, 3)
    faces = [(k * length + i, k * length + (i + 1) % length, (k + 1) * length + (i + 1) % length, (k + 1) * length + i)
             for k in range(count - 1) for i in range(length if closed else length - 1)]
    corners = verts[np.array(faces)]
    facing = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    middle = corners.mean(1)
    target = np.array(toward) if toward is not None else np.stack([np.full(len(middle), f.CX), np.full(len(middle), -0.25), np.clip(middle[:, 2], -0.4, 1.8)], 1)
    if np.sum(facing * (target - middle)) < 0:
        faces = [t[::-1] for t in faces]
    uvs = None
    if not closed:
        tile = mat.get("tile", 1.0)
        # Metres along the middle row, and down the middle of them all.
        a, b = (np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]) for line in (rows[count // 2], rows[:, length // 2]))
        uvs = np.stack(np.meshgrid(a, b), -1).reshape(-1, 2) / tile
    return p.add_mesh(label, verts, faces, mat, uvs=uvs, normals=None if normals is None else np.reshape(normals, (-1, 3)))


def sheet(p, label, keeps, holes, mat, h=f.LINING, roll=0.003, step=(0.05, 0.03), swell=None):
    """A trim panel of the shell: cut out of it, `h` out of the skin, its edges
    rolled back toward the skin. `swell(z, v, edge)` pads it out, `edge` metres
    from its nearest edge."""
    girth, tile = f.half_girth(0.0), mat["tile"]
    for outline, inner in cut(keeps, holes):
        loops = [resample(loop, 0.007, 0.045) for loop in (outline, *inner)]
        # Out of the panel: away from the outline, into the holes.
        away = [outward(loop) * (1 if i == 0 else -1) for i, loop in enumerate(loops)]
        # Each step a different hair longer: three points of the face's edge in
        # line would make a triangle of no height.
        away = [steps * (1 + 0.00005 / roll * (np.arange(len(steps)) ** 2 * 0.618 % 1.0))[:, None] for steps in away]
        for loop, steps in zip(loops, away):
            edge = [(0.0, h + roll + 0.004)] + [(roll * (1 - math.cos(t)), h + roll * (1 - math.sin(t))) for t in np.linspace(0, math.pi / 2, 3)]
            rows = [[lining(z - dz * inset, v - dv * inset, height - (swell(z, v, 0.0) if swell else 0.0)) for (z, v), (dz, dv) in zip(loop, steps)] for inset, height in edge]
            strip(p, label + "_seam", rows[:3], M("black"), closed=True)
            strip(p, label + "_edge", rows[2:], mat, closed=True)
        loops = [[tuple(np.subtract(q, np.multiply(d, roll))) for q, d in zip(loop, steps)] for loop, steps in zip(loops, away)]
        rim = np.concatenate([np.array(f.dense(loop, 0.012)) for loop in loops]) * (1.0, girth)

        def at(v, z):
            if swell is None:
                return lining(z, v, h)
            edge = float(np.hypot(rim[:, 0] - z, rim[:, 1] - v * girth).min())
            return lining(z, v, h - swell(z, v, edge))
        # The other way round than (z, v), so that it faces in.
        turned = [[(v, z) for z, v in loop] for loop in loops]
        p.surface(label, turned[0], turned[1:], at, mat, (step[1] / girth, step[0]), uv=lambda v, z: (z / tile, v * girth / tile))


# ---------------------------------------------------------------------------
# Fittings
# ---------------------------------------------------------------------------
class Spot:
    """A place to build at: `at(a, b, c)` in its own axes, a to the reader's
    right, b up, c out toward the reader."""

    def __init__(self, origin, out, up=(0.0, 1.0, 0.0)):
        self.o, self.c = np.array(origin, float), np.array(out, float) / np.linalg.norm(out)
        b = np.array(up, float) - self.c * np.dot(up, self.c)
        self.b = b / np.linalg.norm(b)
        self.a = np.cross(self.b, self.c)

    def __call__(self, a, b, c=0.0):
        return self.o + self.a * a + self.b * b + self.c * c

    def moved(self, a, b, c=0.0, turn=0.0):
        """Another a little way off, turned counter-clockwise."""
        return Spot(self(a, b, c), self.c, self.b * math.cos(turn) - self.a * math.sin(turn))


def wall(z, y, side, h=f.LINING):
    """On the lining at the side, `y` high."""
    v = f.v_at_y(z, y, side)
    return Spot(lining(z, v, h), axes_at(z, v)[2])


def soft(height, radius, steps=3):
    """The profile of an edge rolled over: (inset, height) from the foot."""
    return [(0.0, 0.0)] + [(radius * (1 - math.cos(t)), height - radius * (1 - math.sin(t)))
                           for t in (k / steps * math.pi / 2 for k in range(steps + 1))]


def inset(loop, d):
    """A counter-clockwise loop of the plane moved in by `d`."""
    a = np.array(loop, float)
    before, after = a - np.roll(a, 1, 0), np.roll(a, -1, 0) - a
    before, after = (e / np.linalg.norm(e, axis=1, keepdims=True) for e in (before, after))
    mean = before + after
    half = np.maximum(np.linalg.norm(mean, axis=1, keepdims=True) / 2, 0.4)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    return a + np.stack([-mean[:, 1], mean[:, 0]], 1) * d / half


def oblong(width, height, radius, steps=5):
    """A rectangle with round corners, counter-clockwise."""
    w, h = width / 2 - radius, height / 2 - radius
    return [(x + radius * math.cos(t), y + radius * math.sin(t))
            for k, (x, y) in enumerate(((w, h), (-w, h), (-w, -h), (w, -h))) for t in np.linspace(k, k + 1, steps + 1) * math.pi / 2]


def round_loop(radius, sides=24):
    return [(radius * math.cos(math.tau * i / sides), radius * math.sin(math.tau * i / sides)) for i in range(sides)]


def slab(p, label, spot, loop, profile, mat, canvas=None, lid=None):
    """A flat fitting: `loop` raised along `profile`, (inset, height) from its
    foot to its face. The face shows `canvas`, or is made of `lid`."""
    rings = [[spot(a, b, c) for a, b in inset(loop, d)] for d, c in profile]
    n = len(loop)
    verts = [q for ring in rings for q in ring]
    faces = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(len(rings) - 1) for i in range(n)]
    p.add_mesh(label, verts, faces, mat)
    face = inset(loop, profile[-1][0])
    p.add_mesh(label + "_face", rings[-1], [tuple(range(n))], canvas.material() if canvas else lid or mat, smooth=False,
               uvs=[canvas.uv(a, b) for a, b in face] if canvas else None)


def curve(points, count):
    """A smooth line through the points (Catmull-Rom)."""
    q = np.array(points, float)
    q = np.concatenate([[2 * q[0] - q[1]], q, [2 * q[-1] - q[-2]]])
    out = []
    for s in np.linspace(0, len(points) - 1, count):
        i = min(int(s), len(points) - 2)
        t = s - i
        a, b, c, d = q[i:i + 4]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


def tube(p, label, points, radius, mat, count=0, sides=10):
    path = curve(points, count) if count else np.array(points, float)
    return p.sweep_tube(label, [tuple(q) for q in path], [radius] * len(path), mat, sides=sides)


def ribbon(p, label, points, across, width, mat, thickness=0.0014, count=40):
    """A strap: `across` is the way its width lies, one for all or one a point."""
    path = curve(points, count)
    across = np.array(across, float)
    ways = curve(across, count) if across.ndim == 2 else np.tile(across, (count, 1))
    along = np.gradient(path, axis=0)
    ways = ways - along * (np.sum(ways * along, 1) / np.sum(along * along, 1))[:, None]
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    face = np.cross(along, ways)
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    w, t = width / 2, thickness / 2
    # Its four sides apart, so the edges stay crisp.
    for name, a, b in (("top", (-w, t), (w, t)), ("under", (w, -t), (-w, -t)), ("left", (-w, -t), (-w, t)), ("right", (w, t), (w, -t))):
        rows = [path + ways * q[0] + face * q[1] for q in (a, b)]
        middle = path[count // 2] + ways[count // 2] * (a[0] + b[0]) * 0.5 + face[count // 2] * (a[1] + b[1]) * 0.5
        out = {"top": face, "under": -face, "left": -ways, "right": ways}[name][count // 2]
        strip(p, f"{label}_{name}", rows, mat, toward=middle + out * 5.0)


def stitches(p, label, path, normals, mat, pitch=0.0085, length=0.0058, radius=0.0007):
    """A row of thread along `path`, standing a little out of the cloth."""
    path, normals = np.array(path, float), np.array(normals, float)
    if normals.ndim == 1:
        normals = np.tile(normals, (len(path), 1))
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    verts, faces = [], []
    for start in np.arange(pitch / 2, run[-1] - length, pitch):
        a, b, n = (np.array([np.interp(s, run, line[:, k]) for k in range(3)])
                   for s, line in ((start, path), (start + length, path), (start, normals)))
        side = np.cross(b - a, n)
        side *= radius / np.linalg.norm(side)
        n = n * radius / np.linalg.norm(n)
        i = len(verts)
        ends = (b - a) * 0.18
        verts += [a - side - n, a + side - n, a + ends + n, b - ends + n, b - side - n, b + side - n]
        faces += [(i, i + 2, i + 3, i + 4), (i + 1, i + 5, i + 3, i + 2)]
    p.add_mesh(label, verts, faces, mat)


@lru_cache
def screw_face():
    c = Canvas("cabin-screw", 0.0072, 0.0072, 9000, "#8d9196", 0.35, 1.0)
    c.screw(0.0, 0.0, 0.0032)
    return c


def screw(p, spot, radius=0.0034, turn=0.0):
    """A screw's head in a finishing washer."""
    profile = [(radius * 2.0, 0.0), (radius * 1.7, 0.0011), (radius * 1.2, 0.0016), (radius * 1.02, 0.0013)]
    p.revolve("washer", profile, spot.o, spot.c, M("aluminium"), sides=14, caps=False)
    face = spot.moved(0, 0, 0.00135, turn)
    c, loop = screw_face(), round_loop(radius * 1.06, 12)
    k = 0.0034 / radius
    p.add_mesh("screw", [face(a, b) for a, b in loop], [tuple(range(12))], c.material(), smooth=False, uvs=[c.uv(a * k, b * k) for a, b in loop])


def placard(p, spot, name, width, height, lines, ground="#17181a", ink="#eceadf", density=5000):
    """A small plate; `lines` are (text, x, y, capital's height)."""
    c = Canvas(name, width, height, density, ground, 0.45)
    c.fill(paint.outlined(paint.box(0, 0, width / 2 - 0.0016, height / 2 - 0.0016, 0.001), 0.0004), color=ink)
    for body, x, y, size in lines:
        c.text(body, x, y, size, color=ink)
    slab(p, name, spot, oblong(width, height, 0.0015, 2), [(0, 0), (0, 0.0007), (0.0003, 0.001)], M("plastic_black"), canvas=c)


@lru_cache
def grille(name, radius):
    """A speaker's: pressed holes, with cloth behind them."""
    c = Canvas(name, 2 * radius, 2 * radius, 5000, "#6b675f", 0.55)
    pitch = 0.0052
    for j in range(-20, 21):
        for i in range(-20, 21):
            x, y = (i + 0.5 * (j % 2)) * pitch, j * pitch * 0.866
            if math.hypot(x, y) < radius - 0.007:
                c.fill(paint.circle(x, y, 0.00165), soft=0.0002, color="#0b0b0c", rough=0.95, shade=0.35, height=-0.0006)
    return c


# ---------------------------------------------------------------------------
# Lining and windows
# ---------------------------------------------------------------------------
RAIL_V = f.v_at_y(0.0, 0.274)                  # The rail between headliner and sides.
BELT_Y, KICK_Y = -0.345, -0.600                # Seams of the side panels.
BELT_V, KICK_V = (f.v_at_y(0.42, y) for y in (BELT_Y, KICK_Y))
SILL_V = f.v_at_y(0.0, -0.795)              # Where the floor's carpet begins.


@lru_cache
def door_seam(side):
    """The door's edge as the cabin shows it: `frame.DOOR_SIDE`, but its front
    follows the window up the post, where that one runs across the
    windshield."""
    (z0, y0), (z1, y1) = (-0.5747, -0.292), (-0.2185, 0.262)
    side_loop = f.rounded([(-0.592, -0.790), (0.330, -0.790), (0.412, -0.560), (0.412, 0.262), (z1, y1), (z0, y0), (-0.592, -0.345)],
                          [0.06, 0.08, 0.10, 0.05, 0.045, 0.05, 0.05])
    return resample(f.from_side(side_loop, side, 0.02), 0.004, 0.02)


def band(z0, z1, v0, v1):
    """A stretch of the shell between two z and two v."""
    return f.dense([(z0, v0), (z1, v0), (z1, v1), (z0, v1)], 0.03)


def side_band(z0, z1, y0, y1, side):
    return f.from_side([(z0, y0), (z1, y0), (z1, y1), (z0, y1)], side)


def clearance(loop, other, low, high):
    """How wide a moulding round `loop` can be before it meets `other`."""
    there = np.array([lining(z, v) for z, v in f.dense(other, 0.004)])
    here = np.array([lining(z, v) for z, v in loop])
    free = np.array([np.linalg.norm(there - q, axis=1).min() for q in here]) - GAP / 4
    width = np.clip(free, low, high)
    for _ in range(3):
        width = np.minimum(width, (np.roll(width, 1) + 2 * width + np.roll(width, -1)) / 4)
    return width


@lru_cache
def openings():
    """{name: (loop, its surround's width at every point, how it crowns, how
    much of its depth it has at every point)}"""
    out = {}
    glass = []
    loop = resample(f.windshield(), 0.007, 0.03)
    for a, b in zip(loop, loop[1:] + loop[:1]):
        # Closer where the posts' covers end, by the glareshield.
        foot = max(a[0], b[0]) > -0.5451 and min(a[0], b[0]) < -0.48
        glass += [(a[0] + (b[0] - a[0]) * k / 6, a[1] + (b[1] - a[1]) * k / 6) for k in range(6 if foot else 1)]
    high, depth = np.empty(len(glass)), np.empty(len(glass))
    for i, (z, v) in enumerate(glass):
        y = lining(z, v, 0.0)[1]
        # Slight at the foot, under the glareshield; the post's whole cover at
        # the sides; a lip against the header.
        up = smoothstep((y + 0.127) / 0.012) if z > -0.5451 else 0.0
        on_side = min(up, smoothstep((-0.2435 - z) / 0.012))
        high[i] = (0.012 if y < 0 else 0.034) * (1 - on_side) + 0.075 * on_side
        depth[i] = 0.28 + 0.72 * up
    width = np.minimum(clearance(glass, door_seam(-1), 0.010, high), clearance(glass, door_seam(1), 0.010, high))
    out["windshield"] = glass, width, 0.30, depth
    for side in SIDES:
        window = resample(f.door_window(side), 0.006, 0.03)
        out["door", side] = window, clearance(window, door_seam(side), 0.009, 0.034), 0.10, np.ones(len(window))
        window = resample(f.rear_window(side), 0.008, 0.04)
        out["rear", side] = window, clearance(window, door_seam(side), 0.020, 0.044), 0.16, np.ones(len(window))
    glass = resample(f.rear_windshield(), 0.010, 0.05)
    out["rear_windshield"] = glass, np.full(len(glass), 0.034), 0.16, np.ones(len(glass))
    return out


def tucked(key, lap=0.007):
    """The opening to leave in the panel round a window: its edge is hidden
    under the surround."""
    loop, width, *_ = openings()[key]
    # Up the post nothing of the door's panel is left between window and seam.
    return grow(loop, np.where((width > 0.024) | (key == "windshield"), np.maximum(width - lap, 0.004), width + 0.012))


def surround(p, key):
    """A window's moulding: rubber at the skin's edge, the plastic's rounded
    lip, a crown across its width and a lip back onto the lining."""
    loop, width, crown, depth = openings()[key]
    away = outward(loop)

    def rows(profile):
        return [[lining(z + dz * d(w), v + dv * d(w), max(h(w), h(w) * k - 0.0085 * (1 - k)))
                 for (z, v), (dz, dv), w, k in zip(loop, away, width, depth)] for d, h in profile]

    def fixed(d, h):
        return lambda w: d, lambda w: h

    def across(share, rise):
        lip = 0.0065
        return (lambda w: lip + (w - lip) * share), (lambda w: -0.0295 - crown * max(w - lip, 0.0) * rise)
    strip(p, "seal", rows([fixed(d, h) for d, h in ((0.0015, -0.0036), (-0.0040, -0.0036), (-0.0058, -0.0058), (-0.0050, -0.0090), (0.0015, -0.0106))]),
          M("rubber"), closed=True)
    profile = [fixed(d, h) for d, h in ((0.0002, -0.0085), (-0.0014, -0.0210), (-0.0006, -0.0256), (0.0014, -0.0281))]
    profile += [across(s, math.sin(math.pi * min(1.0, 0.04 + s * 0.92)) ** 0.8) for s in (0.0, 0.16, 0.38, 0.62, 0.84)]
    lip = [((lambda w, d=d: w - d), (lambda w, h=h: h)) for d, h in ((0.0030, -0.0290), (0.0006, -0.0266), (0.0, -0.0140))]
    strip(p, "surround", rows(profile + lip[:2]), M("trim"), closed=True)
    # The seam it leaves against the lining is dark.
    strip(p, "surround_seam", rows(lip[1:]), M("black"), closed=True)


def lining_panels(p):
    trim, dark, carpet = M("trim"), M("trim_dark"), M("carpet")
    windows = openings()
    # Behind every seam, and the end of any daylight.
    for z0, z1, step in ((-0.985, -0.140, 0.040), (-0.150, REAR_Z + 0.03, 0.11)):
        for outline, holes in cut([band(z0, z1, -1.0, 1.0)], [grow(resample(loop), 0.005) for loop, *_ in windows.values()]):
            p.surface("underlay", [(v, z) for z, v in outline], [[(v, z) for z, v in h] for h in holes], lambda v, z: lining(z, v, -0.0125), M("black"), (0.05, step))

    # The lining runs on behind the glareshield's ends, over the windshield's
    # lower corners.
    corners = [side_band(-0.590, -0.480, -0.180, f.GLARE_LIP[1] + 0.003, side) for side in SIDES]
    (glass, _), = cut([tucked("windshield")], corners)
    for side in SIDES:
        door = grow(door_seam(side), GAP)
        sheet(p, "kick", [side_band(FRONT_Z, -0.195, BELT_Y + GAP, 0.272, side)], [door, glass], trim)
        kick = [(z, f.v_at_y(z, BELT_Y - GAP, side)) for z in np.linspace(FRONT_Z, -0.30, 18)] + [(-0.30, side * (SILL_V - GAP)), (FRONT_Z, side * (SILL_V - GAP))]
        sheet(p, "kick_carpet", [f.dense(kick, 0.03)], [door], carpet, roll=0.004)
        quarter = band(0.30, QUARTER_Z - GAP, side * (RAIL_V + 0.012), side * (BELT_V - GAP))
        sheet(p, "quarter", [quarter], [door, tucked(("rear", side))], trim)
        sheet(p, "side_pad", [band(0.30, QUARTER_Z - GAP, side * (BELT_V + GAP), side * (KICK_V - GAP))], [door], M("leather"), roll=0.005, step=(0.03, 0.02),
              swell=lambda z, v, edge: 0.007 * smoothstep(edge / 0.03))
        sheet(p, "side_carpet", [band(0.30, QUARTER_Z - GAP, side * (KICK_V + GAP), side * (SILL_V - GAP))], [door], carpet, roll=0.004)
    v = SILL_V + GAP
    sheet(p, "floor", [band(FRONT_Z, QUARTER_Z - GAP, v, 2 - v)], [grow([(z, w % 2.0) for z, w in door_seam(side)], GAP) for side in SIDES], carpet, roll=0.004)
    # Round the rear windshield, and the baggage area below it.
    sheet(p, "aft_shell", [band(QUARTER_Z + GAP, REAR_Z, -BELT_V + GAP, BELT_V - GAP)], [tucked("rear_windshield")], trim)
    sheet(p, "aft_carpet", [band(QUARTER_Z + GAP, REAR_Z, BELT_V + GAP, 2 - BELT_V - GAP)], [], carpet, roll=0.004)

    for key in windows:
        surround(p, key)
    bulkhead(p, "firewall", FRONT_Z, 1, dark)
    bulkhead(p, "aft_bulkhead", REAR_Z - 0.006, -1, carpet)


def bulkhead(p, label, z, facing, mat, h=f.LINING + 0.003):
    ring = [lining(z, v, h) for v in np.linspace(-1, 1, 96, endpoint=False)]
    middle = np.array([f.CX, -0.45, z])
    rows = [[middle + (q - middle) * s for q in ring] for s in (0.001, 0.35, 0.7, 1.0)]
    strip(p, label, rows, mat, closed=True, toward=middle + (0, 0, facing))


def headliner_sag(z, v):
    """How far the cloth hangs below the lining: taut at the rails, down to
    frame.CEILING_Y on the centreline."""
    return 0.004 + 0.020 * (1 - min(abs(v) / RAIL_V, 1.0) ** 2) * smoothstep((1.29 - z) / 0.25)


BAYS = (-0.173, 0.150, 0.470, 0.840, 1.275)


def headliner(p):
    liner, trim = M("liner"), M("trim")
    edge_v = RAIL_V + 0.002
    for z0, z1 in zip(BAYS, BAYS[1:]):
        sheet(p, "headliner", [band(z0 + 0.0006, z1 - 0.0006, -edge_v, edge_v)], [], liner, h=f.LINING - 0.001, roll=0.005, step=(0.03, 0.03),
              swell=lambda z, v, edge: headliner_sag(z, v) - 0.0035 * math.exp(-edge / 0.012))
    # The rows of thread either side of each seam.
    for z0 in BAYS[1:-1]:
        for dz in (-0.0105, 0.0105):
            vs = np.linspace(-edge_v + 0.01, edge_v - 0.01, 40)
            path = [lining(z0 + dz, v, f.LINING - 0.0012 - headliner_sag(z0 + dz, v) + 0.0035 * math.exp(-0.0055 / 0.012)) for v in vs]
            stitches(p, "headliner_thread", path, [axes_at(z0, v)[2] for v in vs], M("stitch"))
    # The rails the cloth is tucked into, and the header over the windshield.
    girth = f.half_girth(0.0)
    half = 0.014 / girth
    lip = [(-1.0, -0.018), (-1.0, -0.026), (-0.86, -0.0295), (-0.55, -0.0325), (0.0, -0.034), (0.55, -0.0325), (0.86, -0.0295), (1.0, -0.026), (1.0, -0.018)]
    zs = np.linspace(-0.206, QUARTER_Z + 0.004, 60)
    for side in SIDES:
        strip(p, "rail", [[lining(z, side * (RAIL_V + 0.004 + s * half), h) for z in zs] for s, h in lip], trim)
        for z in (-0.10, 0.24, 0.60, 0.98, 1.24):
            v = side * (RAIL_V + 0.004)
            screw(p, Spot(lining(z, v, -0.0338), axes_at(z, v)[2]), turn=z * 9)
    vs = np.linspace(-RAIL_V - 0.016, RAIL_V + 0.016, 50)
    header = [(-0.2235, -0.016), (-0.2235, -0.026), (-0.2215, -0.031), (-0.216, -0.0355), (-0.204, -0.0405), (-0.190, -0.0435),
              (-0.176, -0.0440), (-0.168, -0.0425), (-0.1635, -0.039), (-0.1625, -0.034), (-0.1625, -0.018)]
    strip(p, "header", [[lining(z, v, h - 0.004 * (1 - (v / RAIL_V) ** 2)) for v in vs] for z, h in header], trim)
    for x in (-0.25, -0.105, 0.105, 0.25):
        v = f.v_at_x(-0.19, x)
        screw(p, Spot(lining(-0.19, v, -0.0434 - 0.004 * (1 - (v / RAIL_V) ** 2)), axes_at(-0.10, v)[2], (0, 0, -1)), turn=x * 7)


# ---------------------------------------------------------------------------
# Glareshield
# ---------------------------------------------------------------------------
LIP_R = 0.5 * (f.GLARE_LIP[0] - f.GLARE_LIP[1])


def glare_front(k):
    """Under the skin's edge at the windshield's foot, `k` -1..1 across."""
    z = -0.545 - 0.085 * (1 - k * k) - 0.004
    return lining(z, k * f.v_at_y(-0.545, -0.128) * 1.003, -0.011)


def wall_x(z, y):
    """Where the glareshield ends: a little into the lining."""
    return f.skin_x(z, y, f.LINING) + 0.006


def glare_point(k, t):
    """On top of the glareshield: `t` from 0 at the windshield to 1 at the lip."""
    front = glare_front(k)
    z = front[2] + (f.GLARE_LIP_Z - LIP_R - front[2]) * t
    y = front[1] + (f.GLARE_LIP[0] - front[1]) * math.sin(t * math.pi / 2) ** 0.8 + 0.004 * math.sin(math.pi * t) * (1 - k * k)
    aft = k * wall_x(f.GLARE_LIP_Z, -0.112)
    x = front[0] - f.CX + (aft - (front[0] - f.CX)) * t
    return kept_in(np.array([f.CX + x, y, z]), -0.010)


def glareshield(p):
    ks = np.linspace(-1, 1, 65)
    rows = [[glare_point(k, t) for k in ks] for t in np.linspace(0, 1, 12)]
    middle = (f.GLARE_LIP_Z - LIP_R, f.GLARE_LIP[0] - LIP_R)
    for turn in np.linspace(0, math.pi, 13)[1:]:
        z, y = middle[0] + LIP_R * math.sin(turn), middle[1] + LIP_R * math.cos(turn)
        rows.append([np.array([f.CX + k * wall_x(z, y), y, z]) for k in ks])
    for z, y in ((-0.530, -0.1200), (-0.556, -0.1202), (-0.572, -0.1245), (-0.582, -0.1330), (-0.5835, -0.1400), (-0.5840, -0.1460)):
        rows.append([np.array([f.CX + k * wall_x(z, y), y, z]) for k in ks])
    # Above it, in front of it and below it: outward all round.
    strip(p, "glareshield", rows, M("glare"), toward=(f.CX, 0.0, 0.2))
    # The seam where the lip's cover is sewn on.
    for t, dy in ((0.880, 0.0004), (0.930, 0.0004)):
        stitches(p, "glare_thread", [glare_point(k, t) + (0, dy, 0) for k in np.linspace(-0.985, 0.985, 90)], (0, 1, 0), M("plastic_grey"), pitch=0.009, length=0.006, radius=0.0005)
    tube(p, "glare_seam", [glare_point(k, 0.905) + (0, -0.0007, 0) for k in np.linspace(-0.99, 0.99, 60)], 0.0013, M("rubber"), sides=6)

    # The defroster's outlets.
    for x0, x1 in ((-0.33, -0.09), (0.09, 0.33)):
        def on_top(a, b, c, x0=x0, x1=x1):
            k = (0.5 * (x0 + x1) + a) / 0.455
            return glare_point(k, 0.34 + b / 0.105) + (0, c, 0)
        loop = f.dense(oblong(x1 - x0, 0.019, 0.006), 0.012)
        slab(p, "defroster", on_top, loop, [(0, -0.002), (0, 0.0004), (0.0006, 0.0010), (0.0030, 0.0010), (0.0036, 0.0003)], M("plastic_black"), lid=M("black"))
        for a in np.linspace(-0.108, 0.108, 25):
            ends = [on_top(a + d, b, c) for d in (-0.0007, 0.0007) for b, c in ((-0.0060, 0.0002), (0.0060, 0.0002), (0.0060, 0.0009), (-0.0060, 0.0009))]
            p.add_mesh("defroster_vane", ends, [(3, 2, 1, 0), (4, 5, 6, 7), (2, 3, 7, 6), (0, 4, 7, 3), (1, 2, 6, 5)], M("plastic_black"), smooth=False)
    # The flood lights' housings under the lip.
    for x in (-0.12, 0.14):
        spot = Spot((x, -0.1196, -0.530), (0, -1, 0), (0, 0, -1))
        slab(p, "flood", spot, oblong(0.034, 0.020, 0.006), [(0, 0), (0, 0.0040), (0.001, 0.0054), (0.0025, 0.0060), (0.0040, 0.0060), (0.0046, 0.0044)], M("plastic_black"), lid=M("plastic_ivory"))
    # Nothing is seen up behind the panel.
    rows = [[(x, -0.488, z) for x in np.linspace(f.CX - 0.49, f.CX + 0.49, 9)] for z in (FRONT_Z + 0.004, -0.600)]
    strip(p, "under_panel", rows, M("black"), toward=(f.CX, -0.8, -0.7))


# ---------------------------------------------------------------------------
# Doors
# ---------------------------------------------------------------------------
def door(p, side):
    trim, dark = M("trim"), M("trim_dark")
    seam = grow(door_seam(side), -GAP)
    pad_top, pad_low = BELT_Y, KICK_Y
    face = f.LINING - 0.0025
    sheet(p, "door_top", [seam, side_band(-0.7, 0.5, pad_top + GAP, 0.35, side)], [tucked(("door", side))], trim, h=face)
    sheet(p, "door_pad", [seam, side_band(-0.7, 0.5, pad_low + GAP, pad_top - GAP, side)], [], M("leather"), h=face, roll=0.005, step=(0.025, 0.018),
          swell=lambda z, v, edge: 0.009 * smoothstep(edge / 0.032))
    sheet(p, "door_low", [seam, side_band(-0.7, 0.5, -0.85, pad_low - GAP, side)], [], dark, h=face)

    # Piping round the pad, and a row of thread inside it.
    for outline, _ in cut([seam, side_band(-0.7, 0.5, pad_low + GAP, pad_top - GAP, side)], []):
        loop = resample(outline, 0.008, 0.045)
        for depth, kind in ((0.0045, "piping"), (0.013, "thread")):
            path = [(z, v) for z, v in grow(loop, -depth)]
            path.append(path[0])
            if kind == "piping":
                p.sweep_tube("door_piping", [tuple(lining(z, v, face - 0.0020)) for z, v in path], [0.0024] * len(path), M("leather_dark"), sides=6, caps=False)
            else:
                stitches(p, "door_thread", [lining(z, v, face - 0.0006 - 0.009 * smoothstep(0.008 / 0.032)) for z, v in path], [axes_at(z, v)[2] for z, v in path], M("stitch"))

    def on(z, y, lift=0.0):
        return wall(z, y, side, face - lift)

    for z, y in ((-0.545, -0.655), (-0.545, -0.745), (-0.30, -0.765), (0.02, -0.765), (0.29, -0.745), (0.375, -0.625),
                 (-0.42, -0.334), (-0.17, -0.334), (0.20, -0.334), (0.392, -0.30), (0.392, -0.05), (0.392, 0.18), (-0.08, 0.249), (0.18, 0.249)):
        screw(p, on(z, y), turn=z * 11 + y * 5)

    # Armrest: a padded top aft, a moulded cup to pull the door shut ahead of it.
    y_arm = -0.480
    x_wall = lining(0.0, f.v_at_y(0.0, y_arm, side), face - 0.004)[0]
    along = Spot((x_wall, y_arm - 0.052, 0.0), (0, 1, 0), (-side, 0, 0))       # a: along z; b: into the cabin.
    forward = -1.0 if along.a[2] > 0 else 1.0

    def plan(a0, a1, reach, radius):
        a0, a1 = sorted((forward * a0, forward * a1))
        return f.dense(f.rounded([(a0, -0.012), (a1, -0.012), (a1, reach), (a0, reach)], [0.012, 0.012, radius, radius], 6), 0.03)
    slab(p, "armrest_body", along, plan(-0.250, 0.205, 0.046, 0.026), [(0.008, -0.008), (0.003, -0.003), (0, 0.008)] + [(0, 0.034), (0.001, 0.0365), (0.004, 0.0375)], dark)
    slab(p, "armrest_pad", along.moved(0, 0, 0.0365), plan(-0.248, 0.060, 0.0475, 0.024), [(0.003, 0), (0, 0.004), (0, 0.010), (0.0025, 0.0155), (0.007, 0.0185), (0.014, 0.0200)], M("leather"))
    pad = inset(plan(-0.248, 0.060, 0.0475, 0.024), 0.0085)
    pad = [q for q in pad if q[1] > 0.004]
    stitches(p, "armrest_thread", [along(a, b, 0.0365 + 0.0190) for a, b in pad], (0, 1, 0), M("stitch"))
    slab(p, "armrest_cup", along.moved(0, 0, 0.0370), plan(0.066, 0.200, 0.0465, 0.024),
         [(0, 0), (0, 0.008), (0.0012, 0.0105), (0.004, 0.0115), (0.0068, 0.0105), (0.008, 0.0070), (0.0085, -0.020), (0.0125, -0.026)], dark, lid=M("carpet"))

    # The long handle, pointing forward: closed. Low, clear of the yoke's sweep.
    hub = on(-0.335, -0.525, 0.0085)
    ahead = -1.0 if hub.a[2] > 0 else 1.0
    slab(p, "handle_plate", hub.moved(ahead * 0.020, 0, 0), oblong(0.150, 0.060, 0.016), soft(0.004, 0.002), dark)
    c = Canvas(f"cabin-handle-{'l' if side < 0 else 'r'}", 0.142, 0.052, 5000, "#2a2b2d", 0.5)
    c.fill(paint.outlined(paint.box(0, 0, 0.0695, 0.0245, 0.011), 0.0005), color="#d8d5c8")
    for word, x, y in (("CLOSE", ahead * 0.052, 0.0180), ("OPEN", ahead * 0.012, 0.0180), ("LOCK", ahead * -0.040, 0.0180)):
        c.text(word, x, y, 0.0048, color="#f0ede0" if word != "OPEN" else "#ff6a4d")
    slab(p, "handle_card", hub.moved(ahead * 0.020, 0, 0.004), oblong(0.142, 0.052, 0.012), [(0, 0), (0, 0.0006), (0.0004, 0.001)], M("plastic_black"), canvas=c)
    p.revolve("handle_boss", [(0.0165, 0.004), (0.0165, 0.012), (0.015, 0.0142), (0.013, 0.015), (0.0128, 0.026), (0.0118, 0.0276), (0.009, 0.0282)], hub.o, hub.c, M("plastic_black"), sides=32)
    lever = [(-0.017, -0.0095), (0.0, -0.0125), (0.040, -0.0100), (0.128, -0.0085), (0.140, 0.0), (0.128, 0.0085), (0.040, 0.0100), (0.0, 0.0125), (-0.017, 0.0095)]
    lever = f.rounded([(ahead * a, b) for a, b in lever][::1 if ahead > 0 else -1], 0.006, 3)
    slab(p, "handle", hub.moved(0, 0, 0.0195, ahead * -0.06), lever, [(0.003, 0), (0.0006, 0.0014), (0, 0.004), (0.0006, 0.0085), (0.0022, 0.0108), (0.0048, 0.0118)], M("plastic_black"))
    screw(p, hub.moved(0, 0, 0.0312), 0.003, 0.4)

    # Speaker, map pocket.
    ears = on(-0.475, -0.690)
    slab(p, "speaker", ears, round_loop(0.050, 40), [(0, 0), (0, 0.0025), (0.0015, 0.0045), (0.004, 0.005), (0.006, 0.0042)], dark, canvas=grille("cabin-speaker", 0.050))
    pocket(p, side, face)

    if side < 0:
        window_latch(p, on)


def pocket(p, side, face):
    """The map pocket: a sagging sheet, sewn down on three sides."""
    z0, z1, low, high = -0.385, 0.215, -0.752, -0.632
    ends, tops = np.linspace(0, 1, 25), np.linspace(0, 1, 9)

    def at(s, t, lift):
        z, y = z0 + (z1 - z0) * s, low + (high - low + 0.004 * math.sin(s * 9)) * t
        belly = (1 - (2 * s - 1) ** 6) * (1 - (1 - t) ** 3) * (0.020 + 0.004 * math.sin(s * 7 + 1))
        return lining(z, f.v_at_y(z, y, side), face - 0.0012 - lift - belly)
    strip(p, "pocket", [[at(s, t, 0.001) for s in ends] for t in tops], M("leather"))
    strip(p, "pocket_inside", [[at(s, t, -0.0008) for s in ends[::2]] for t in tops[3:]], M("leather_dark"), toward=lining(0.0, f.v_at_y(0.0, -0.6, side), 0.4))
    tube(p, "pocket_hem", [at(s, 1.0, 0.0) for s in ends], 0.0030, M("leather_dark"), sides=8)
    tube(p, "pocket_piping", [at(0.0, t, 0.0) for t in tops[::-1]] + [at(s, 0.0, 0.0) for s in ends[1:-1]] + [at(1.0, t, 0.0) for t in tops], 0.0024, M("leather_dark"), sides=8)
    stitches(p, "pocket_thread", [at(s, 0.90, 0.0016) for s in ends[1:-1]], axes_at(0.0, f.v_at_y(0.0, -0.69, side))[2], M("stitch"))


def window_latch(p, on):
    """The left window opens: its latch on the sill."""
    base = on(-0.075, -0.313, 0.0075)
    slab(p, "latch_base", base, oblong(0.052, 0.020, 0.006), soft(0.006, 0.002), M("steel"))
    p.cylinder("latch_pin", base(0, 0, 0.005), base(0, 0, 0.0125), 0.0055, M("chrome"), sides=20)
    slab(p, "latch", base.moved(0, 0, 0.0100, 0.0), f.rounded([(-0.012, -0.006), (0.006, -0.008), (0.040, -0.0045), (0.040, 0.0045), (0.006, 0.008), (-0.012, 0.006)], 0.004, 4), soft(0.005, 0.0018), M("chrome"))
    placard(p, on(0.075, -0.3345, 0.0), "cabin-window", 0.074, 0.0125, [("DO NOT OPEN ABOVE 163 KIAS", 0, 0, 0.0048)], density=6000)


# ---------------------------------------------------------------------------
# Overhead
# ---------------------------------------------------------------------------
def ceiling(z, x, drop=0.0):
    """Under the headliner's cloth, `x` off the centreline."""
    v = f.v_at_x(z, x)
    return Spot(lining(z, v, f.LINING - 0.001 - headliner_sag(z, v) - drop), axes_at(max(z, -0.1), v)[2], (0, 0, -1))


def fittings_overhead(p):
    trim, dark = M("trim"), M("trim_dark")
    # Sun visors, folded up against the headliner.
    for side in SIDES:
        x = side * 0.200
        hang = ceiling(-0.085, x, 0.010)
        loop = f.dense(oblong(0.265, 0.128, 0.022, 6), 0.05)
        slab(p, "visor", hang, loop, [(0.0040, 0), (0.0012, 0.0012), (0, 0.0045), (0.0012, 0.0078), (0.0040, 0.0090), (0.010, 0.0101), (0.018, 0.0104)], M("liner"))
        rim = [hang(a, b, 0.0045) for a, b in loop]
        p.sweep_tube("visor_piping", [tuple(q) for q in rim + rim[:1]], [0.0022] * (len(rim) + 1), dark, sides=8, caps=False)
        stitches(p, "visor_thread", [hang(a, b, 0.0100) for a, b in inset(loop, 0.0085)], hang.c, M("stitch"))
        rod = [hang(a, 0.071, 0.0045) for a in (-0.140, 0.140)]
        p.cylinder("visor_rod", rod[0], rod[1], 0.0036, M("chrome"), sides=16)
        out = -1 if (rod[0][0] - f.CX) * side > (rod[1][0] - f.CX) * side else 1
        end = hang(out * 0.140, 0.071, 0.0045)
        foot = ceiling(-0.185, side * 0.325, 0.008)
        tube(p, "visor_arm", [end, end + (side * 0.012, 0.000, -0.004), foot(0, 0, 0.016), foot(0, 0, 0.0)], 0.0036, M("chrome"), count=14, sides=12)
        slab(p, "visor_foot", foot.moved(0, 0, -0.004), round_loop(0.013), soft(0.010, 0.003), M("plastic_ivory"))
        for a in (-0.085, 0.085):
            slab(p, "visor_clip", hang.moved(a, 0.0705, -0.004), oblong(0.016, 0.014, 0.004), soft(0.014, 0.0026), M("plastic_ivory"))
    console(p)
    # Fresh-air vents in the wing roots.
    for side in SIDES:
        v = side * (RAIL_V + 0.002)
        inward = axes_at(-0.10, v)[2]
        # A housing moulded over the corner where post, header and rail meet.
        foot = Spot(lining(-0.196, v, -0.022), inward + (0, 0, 0.25))
        profile = [(0.058, -0.030), (0.057, 0.004), (0.0545, 0.0105), (0.050, 0.0150), (0.044, 0.0180), (0.038, 0.0195), (0.030, 0.0200)]
        strip(p, "vent_housing", [[kept_in(foot(a, b, c), -0.009) for a, b in round_loop(radius, 48)] for radius, c in profile], M("trim"), closed=True)
        vent(p, Spot(lining(-0.196, v, -0.040) + (0, 0, 0.004), inward + (0, 0, 0.25)))
    # Grab handles, coat hooks.
    for side, z in ((1, 0.12), (-1, 0.80), (1, 0.80)):
        v = side * (RAIL_V + 0.004)
        ends = [Spot(lining(z + dz, v, -0.033), axes_at(z, v)[2]) for dz in (-0.082, 0.082)]
        for spot in ends:
            slab(p, "grab_foot", spot, oblong(0.030, 0.021, 0.007), soft(0.007, 0.003), trim)
            screw(p, spot.moved(0, 0, 0.0068), 0.0026)
        a, b = (s(0, 0, 0.004) for s in ends)
        out = ends[0].c * 0.036
        path = curve([a, a + out * 0.55 + (0, 0, 0.006), a + out + (0, 0, 0.030), b + out - (0, 0, 0.030), b + out * 0.55 - (0, 0, 0.006), b], 24)
        p.sweep_tube("grab", [tuple(q) for q in path], [0.0062 + 0.0022 * math.sin(math.pi * i / 23) for i in range(24)], trim, sides=12)
    for side in SIDES:
        v = side * (RAIL_V + 0.004)
        spot = Spot(lining(0.445, v, -0.033), axes_at(0.445, v)[2])
        slab(p, "hook_foot", spot, oblong(0.020, 0.020, 0.006), soft(0.005, 0.002), M("plastic_ivory"))
        tube(p, "hook", [spot(0, 0.002, 0.004), spot(0, 0.0, 0.016), spot(0, -0.016, 0.021), spot(0, -0.024, 0.029), spot(0, -0.018, 0.037)], 0.0032, M("plastic_ivory"), count=16)


def vent(p, spot):
    """A pull-tube air vent: its flange, its barrel and the ball in it."""
    p.revolve("vent_flange", [(0.036, -0.012), (0.036, 0.004), (0.0345, 0.0065), (0.031, 0.0078), (0.0275, 0.0078), (0.0262, 0.0066), (0.0258, 0.0)], spot.o, spot.c, M("trim"), sides=40, caps=False)
    p.revolve("vent_barrel", [(0.0250, -0.006), (0.0250, 0.020), (0.0243, 0.0222), (0.0228, 0.0232), (0.0212, 0.0226), (0.0205, 0.0205), (0.0200, 0.0060)], spot.o, spot.c, M("plastic_black"), sides=40, caps=False)
    p.revolve("vent_well", [(0.0202, 0.0070), (0.0001, 0.0060)], spot.o, spot.c, M("black"), sides=32, caps=False)
    for r in (0.0155, 0.0095):
        p.ring("vent_vane", spot(0, 0, 0.0), tuple(spot.c), r - 0.0008, r + 0.0008, 0.008, 0.0195, M("plastic_grey"), sides=32, chamfer=0.0004)
    for turn in (0.0, math.pi / 2):
        s = spot.moved(0, 0, 0.0, turn)
        slab(p, "vent_spoke", s.moved(0, 0, 0.0085), oblong(0.0412, 0.0018, 0.0004, 1), [(0, 0), (0, 0.0100)], M("plastic_grey"))
    p.revolve("vent_hub", [(0.0048, 0.008), (0.0048, 0.0205), (0.0040, 0.0218), (0.0, 0.0222)], spot.o, spot.c, M("plastic_grey"), sides=20, caps=False)


def console(p):
    """Between the pilots' heads: the dome light, two map lights, switches."""
    trim, black = M("trim"), M("plastic_black")
    base = ceiling(0.115, 0.0, -0.003)
    slab(p, "console", base, f.dense(oblong(0.118, 0.250, 0.024, 8), 0.03), [(0, 0), (0.0005, 0.012), (0.003, 0.021), (0.0075, 0.0268), (0.0135, 0.029)], trim)
    top = base.moved(0, 0, 0.029)
    slab(p, "dome_frame", top.moved(0, -0.045), oblong(0.082, 0.096, 0.012), [(0, 0), (0, 0.002), (0.0012, 0.0034), (0.0040, 0.0036), (0.0052, 0.0026)], M("chrome"), lid=M("plastic_ivory"))
    # The lens is ribbed.
    for b in np.linspace(-0.038, 0.038, 13):
        s = top.moved(0, -0.045 + b, 0.0026)
        rows = [[s(a, math.cos(t) * -0.0030, math.sin(t) * 0.0026) for a in (-0.0355, 0.0355)] for t in np.linspace(0, math.pi, 7)]
        strip(p, "dome_rib", rows, M("plastic_ivory"), toward=s(0, 0, 1))
    for a in (-0.030, 0.030):
        s = top.moved(a, 0.055)
        p.revolve("map_ring", [(0.0215, -0.001), (0.0215, 0.0020), (0.0200, 0.0036), (0.0178, 0.0040), (0.0165, 0.0026)], s.o, s.c, M("chrome"), sides=40, caps=False)
        tilt = Spot(s(0, 0, -0.006), s.c + s.a * (0.35 * np.sign(a)) - s.b * 0.25, s.b)
        p.revolve("map_ball", [(0.0170, 0.0), (0.0168, 0.0055), (0.0152, 0.0105), (0.0126, 0.0145), (0.0110, 0.0160), (0.0102, 0.0150), (0.0096, 0.0110), (0.0050, 0.0085), (0.0, 0.0080)],
                  tilt.o, tilt.c, black, sides=36, caps=False)
        p.sphere("map_bulb", tuple(tilt(0, 0, 0.0100)), 0.0052, M("plastic_ivory"), segs=16, rings=8)
    c = Canvas("cabin-console", 0.092, 0.020, 6000, "#b3ada1", 0.55)
    for word, a in (("MAP", -0.034), ("DOME", 0.0), ("MAP", 0.034)):
        c.text(word, a, 0.0065, 0.0034, color="#26272a")
    slab(p, "console_print", top.moved(0, 0.0165), oblong(0.092, 0.020, 0.003, 3), [(0, 0), (0.0003, 0.0008)], trim, canvas=c)
    for a in (-0.034, 0.0, 0.034):
        s = top.moved(a, 0.0145, 0.0008)
        slab(p, "switch_frame", s, oblong(0.019, 0.0100, 0.002, 3), [(0, 0), (0, 0.0014), (0.0006, 0.0020), (0.0016, 0.0020), (0.0018, 0.001)], black, lid=M("black"))
        rock = [(-0.0066, 0.0022), (-0.0066, 0.0042), (-0.0030, 0.0036), (0.0, 0.0028), (0.0040, 0.0026), (0.0066, 0.0024), (0.0066, 0.0010)]
        strip(p, "switch", [[s(x, b, h) for b in (-0.0028, 0.0028)] for x, h in rock], black, toward=s(0, 0, 1))
    # The cabin's speaker, aft of it.
    s = ceiling(0.310, 0.0, -0.001)
    slab(p, "speaker", s, round_loop(0.060, 48), [(0, 0), (0, 0.004), (0.002, 0.0062), (0.005, 0.0068), (0.007, 0.0058)], trim, canvas=grille("cabin-speaker-roof", 0.060))
    for turn in range(4):
        t = turn * math.pi / 2 + 0.78
        screw(p, s.moved(math.cos(t) * 0.0565, math.sin(t) * 0.0565, 0.0066), 0.0017, t)


# ---------------------------------------------------------------------------
# Floor
# ---------------------------------------------------------------------------
def floor_y(x, z):
    """How high the carpet lies, `x` in the cockpit's frame."""
    vs = np.linspace(0.70, 1.0, 40)
    points = np.array([lining(z, v) for v in vs])
    return float(np.interp(abs(x - f.CX), points[::-1, 0] - f.CX, points[::-1, 1]))


def seat_rails(seat):
    """Where a front seat's rails lie: the outer one as far out as the floor
    is flat enough for it."""
    out = 1 if seat > f.CX else -1
    return f.CX + out * 0.335, seat - out * 0.140


def floor_fittings(p):
    steel, dark = M("steel"), M("trim_dark")
    rail_top = -0.800
    for seat in f.SEAT_X:
        for x in seat_rails(seat):
            low = max(floor_y(x + d, z) for d in (-0.012, 0.012) for z in (-0.44, 0.0, 0.44))
            p.box("rail_plinth", (x, 0.5 * (low + rail_top - 0.006) - 0.004, -0.005), (0.012, 0.5 * (rail_top - 0.006 - low) + 0.004, 0.455), M("carpet"), bevel=0.004)
            p.box("seat_rail", (x, rail_top - 0.004, -0.005), (0.0145, 0.0025, 0.450), steel, bevel=0.0008)
            p.box("seat_rail_head", (x, rail_top + 0.0005, -0.005), (0.0085, 0.0032, 0.450), steel, bevel=0.0010)
            for z in np.arange(-0.43, 0.43, 0.0254):
                hole = Spot((x, rail_top + 0.0041, z), (0, 1, 0), (0, 0, -1))
                p.add_mesh("rail_hole", [hole(a, b) for a, b in round_loop(0.0046, 10)], [tuple(range(10))], M("black"), smooth=False)
        # The rubber mat under the heels, ribbed, lying on the carpet.
        def on_mat(a, b, c, middle=seat + 0.022 * np.sign(f.CX - seat)):
            return (middle + a, floor_y(middle + a, -0.500 - b) + 0.0015 + c, -0.500 - b)
        slab(p, "mat", on_mat, f.dense(oblong(0.270, 0.170, 0.018), 0.03), [(0, 0), (0, 0.003), (0.001, 0.004), (0.006, 0.004)], M("rubber"))
        xs = np.linspace(-0.122, 0.122, 11)
        for b in np.linspace(-0.070, 0.070, 13):
            rows = [[on_mat(x, b + db, h) for x in xs] for db, h in ((-0.0032, 0.0040), (-0.0022, 0.0062), (0.0022, 0.0062), (0.0032, 0.0040))]
            strip(p, "mat_rib", rows, M("rubber"), toward=(seat, 5, -0.5))
    # Heat, out of the tunnel's sides and the front of the footwells.
    for x in (-0.115, 0.075, 0.42, 0.60):
        s = Spot((x, -0.585, FRONT_Z + 0.002), (0, 0, 1))
        slab(p, "heat_outlet", s, oblong(0.090, 0.044, 0.008), [(0, 0), (0, 0.010), (0.0015, 0.012), (0.004, 0.012), (0.005, 0.010)], M("plastic_black"), lid=M("black"))
        for b in (-0.010, 0.0, 0.010):
            p.box("heat_vane", tuple(s(0, b, 0.0095)), (0.0395, 0.0010, 0.0030), M("plastic_black"), bevel=0.0004)
    extinguisher(p)


def extinguisher(p):
    """Between the front seats, on its bracket, the valve forward."""
    red, x, y, r = M("plastic_red"), 0.5 * sum(f.SEAT_X), -0.722, 0.0345
    z0, z1 = -0.270, 0.020
    profile = [(0.0, 0.0), (r * 0.70, 0.0), (r * 0.94, 0.006), (r, 0.014)] + [(r, 0.225), (r * 0.96, 0.240), (r * 0.80, 0.254), (r * 0.48, 0.263), (0.013, 0.266), (0.013, 0.274), (0.0, 0.274)]
    p.revolve("extinguisher", profile, (x, y, z1), (0, 0, -1), red, sides=40, caps=False)
    c = Canvas("cabin-extinguisher", 0.080, 0.100, 3500, "#efece1", 0.4)
    c.fill(paint.box(0, 0.036, 0.040, 0.014), color="#b3221d")
    c.text("HALON 1211", 0, 0.036, 0.0080, color="#ffffff")
    c.text("FIRE EXTINGUISHER", 0, 0.012, 0.0052, color="#1b1c1e")
    for i, words in enumerate(("PULL PIN   HOLD UPRIGHT", "AIM AT BASE OF FIRE", "SQUEEZE LEVER   SWEEP")):
        c.text(f"{i + 1}  {words}", -0.034, 0.001 - i * 0.0095, 0.0036, align="left", color="#1b1c1e")
    c.text("B : C", 0, -0.038, 0.0085, color="#17315f")
    turns, runs = np.linspace(-1.15, 1.15, 17), (-0.05, 0.05)
    verts = [(x + math.sin(t) * (r + 0.0004), y + math.cos(t) * (r + 0.0004), z1 - 0.125 - a) for a in runs for t in turns]
    uvs = [c.uv(t / 1.15 * 0.040, a) for a in runs for t in turns]
    p.add_mesh("extinguisher_label", verts, [(i, i + 1, i + 18, i + 17) for i in range(16)], c.material(), uvs=uvs)
    for z in (-0.030, -0.205):
        p.ring("clamp", (x, y, z), (0, 0, 1), r + 0.0005, r + 0.0022, -0.008, 0.008, M("steel"), sides=40, chamfer=0.0006)
        p.box("clamp_buckle", (x, y + r + 0.005, z), (0.010, 0.004, 0.0075), M("steel"), bevel=0.0015)
        p.box("bracket", (x, 0.5 * (y - r + floor_y(x, z)), z), (0.012, 0.5 * (y - r - floor_y(x, z)) + 0.002, 0.009), M("dark_metal"), bevel=0.001)
    neck = z1 - 0.274
    p.box("valve", (x, y, neck - 0.010), (0.011, 0.012, 0.013), M("dark_metal"), bevel=0.003)
    p.box("valve_lever", (x, y + 0.019, neck + 0.016), (0.008, 0.0022, 0.042), M("plastic_black"), bevel=0.0012)
    p.box("valve_grip", (x, y + 0.0105, neck + 0.022), (0.008, 0.0022, 0.034), M("plastic_black"), bevel=0.0012)
    p.ring("valve_pin", (x + 0.018, y + 0.014, neck - 0.006), (1, 0, 0.3), 0.0075, 0.0092, -0.0008, 0.0008, M("steel"), sides=20, chamfer=0.0003)
    p.cylinder("valve_gauge", (x, y - 0.002, neck - 0.022), (x, y - 0.002, neck - 0.032), 0.010, M("steel"), sides=24)


# ---------------------------------------------------------------------------
# Seats
# ---------------------------------------------------------------------------
def rise(distance, radius):
    """A cushion's quarter round: 0 at its edge, 1 from `radius` in."""
    q = 1 - min(max(distance, 0.0) / radius, 1.0)
    return (1 - q ** 2.3) ** (1 / 2.3)


def bump(x, width):
    return math.exp(-(x / width) ** 2)


def knots(low, high, step, seams=(), edge=0.02, sink=1.0, fine=True):
    """Where to cut a cushion: evenly, but close at its edges and seams.
    `sink`: what a metre is, in the units given; `fine`: for the front seats,
    an arm's length off."""
    out = set(np.linspace(low, high, max(2, round((high - low) / step) + 1)).round(6))
    seams = [s for s in seams if low < s < high]
    out = {q for q in out if min(q - low, high - q, *(abs(q - s) for s in seams), 9.0) > step * 0.55 or q in (round(low, 6), round(high, 6))}
    for d in (0.012, 0.05, 0.12, 0.24, 0.42, 0.64, 0.86, 1.1) if fine else (0.02, 0.12, 0.35, 0.8):
        out |= {low + d * edge, high - d * edge}
    for s in seams:
        out |= {s + d * sink for d in ((-0.011, -0.0045, 0.0, 0.0045, 0.011) if fine else (-0.010, 0.0, 0.010))}
    return sorted(out)


class Cushion:
    """A stuffed cover: x across, l along, d out of its face, from `origin`
    at the middle of its near end. `front` and `back` are how far it swells
    either way from its rim; `side` and `cross` the seams sunk into the face,
    `side` at shares of the half width, `cross` at metres along, between the
    innermost pair of the side seams."""

    def __init__(self, origin, along, out, half, length, front, back, bolster=0.0, side=(), cross=(), corner=0.05, soft_edge=0.05, bow=0.0, taper=0.0, seed=0.0):
        self.o = np.array(origin, float)
        self.l, self.d = (np.array(q, float) / np.linalg.norm(q) for q in (along, out))
        self.x = np.array([1.0, 0.0, 0.0])
        self.half, self.length, self.front, self.back = half, length, front, back
        self.bolster, self.side, self.cross = bolster, side, cross
        self.corner, self.soft_edge, self.bow, self.taper, self.seed = corner, soft_edge, bow, taper, seed

    def width(self, l):
        """Half of it, `l` along."""
        end = min(l, self.length - l)
        return self.half - self.taper * (l / self.length) - self.corner * (1 - rise(end, self.corner))

    def height(self, u, l, face=1):
        """Out of the rim's plane, `u` -1..1 across."""
        a = self.width(l)
        x, end = u * a, min(l, self.length - l)
        rounding = rise(a - abs(x), self.soft_edge) * rise(end, self.soft_edge)
        if face < 0:
            return -self.back * rounding
        inner = min(self.side, default=1.0)
        middle = smoothstep((inner - abs(u)) / 0.06 + 0.5) if self.side else 1.0
        h = self.front + self.bolster * bump(abs(u) - 0.5 * (1 + inner), 0.23) * smoothstep(end / 0.12)
        # Worn hollow in the middle, and never quite even.
        h -= 0.006 * middle * bump(u, 0.6) * bump(l / self.length - 0.42, 0.35)
        h += 0.0011 * math.sin(41 * x + self.seed) * math.sin(33 * l + 2 * self.seed) + 0.0007 * math.sin(97 * x - 71 * l + self.seed)
        for s in self.side:
            near = abs(abs(u) - s) * a
            h -= 0.0085 * bump(near, 0.0065) - 0.0020 * bump(near - 0.020, 0.012)
            # Pulled in at each stitch or so.
            h += 0.0007 * math.sin(l * 260 + self.seed) * bump(near - 0.010, 0.009)
        if self.cross:
            near = min(abs(l - c) for c in self.cross)
            pitch = self.cross[1] - self.cross[0]
            within = self.cross[0] - pitch < l < self.cross[-1] + pitch
            h += middle * within * (0.0050 * math.sqrt(math.sin(math.pi * min(near / pitch, 0.5))) - 0.0060 * bump(near, 0.0055) + 0.0006 * math.sin(x * 210 + self.seed) * bump(near - 0.008, 0.008))
        return h * rounding

    def at(self, u, l, lift=0.0, face=1):
        bow = self.bow * math.sin(math.pi * l / self.length)
        q = self.o + self.l * l + self.d * (bow + self.height(u, l, face) + lift)
        # Squeezed on the side where the wall is nearer than it is wide.
        a, off = self.width(l), self.o[0] - f.CX
        if u * off > 0:
            a = min(a, room(q[2], q[1]) - abs(off))
        return q + self.x * (u * a)

    def normal(self, u, l, face=1):
        """Which way the cover faces; its rim as just inside of it."""
        e = 0.002
        u, l = max(-1 + 3 * e / self.half, min(1 - 3 * e / self.half, u)), max(3 * e, min(self.length - 3 * e, l))
        n = np.cross(self.at(u + e / self.half, l, face=face) - self.at(u - e / self.half, l, face=face), self.at(u, l + e, face=face) - self.at(u, l - e, face=face))
        return n * (math.copysign(1.0, float(n @ self.d)) * face / np.linalg.norm(n))

    def rest(self, u, l, width=0.048):
        """Where a strap lies: on the highest of what is under it."""
        across = np.linspace(-0.5, 0.5, 5) * width
        top = max(self.height(max(-1.0, min(1.0, u + a / self.half)), max(0.0, min(self.length, l + b))) for a in across for b in across)
        return self.at(u, l, top - self.height(u, l) + 0.0030)

    def build(self, p, label, mat, back_mat, step=0.030, fine=True):
        edge = self.soft_edge / self.half
        us = knots(-1, 1, step / self.half, [s * k for s in self.side for k in (-1, 1)], edge, 1 / self.half, fine)
        ls = knots(0, self.length, step, self.cross, self.soft_edge, fine=fine)
        for face, name in ((1, mat), (-1, back_mat)):
            across, down = (us, ls) if face > 0 else (knots(-1, 1, 0.4, (), edge, fine=fine), knots(0, self.length, 0.10, (), self.soft_edge, fine=fine))
            rows = [[self.at(u, l, face=face) for u in across] for l in down]
            strip(p, label, rows, M(name), toward=self.at(0, self.length / 2) + self.d * 9 * face, normals=[[self.normal(u, l, face) for u in across] for l in down])
        # Piping where front and back are sewn together.
        rim = [(1, l) for l in knots(0, self.length, 0.06, (), self.corner)] + [(u, self.length) for u in np.linspace(1, -1, 17)[1:-1]]
        rim += [(-1, l) for l in reversed(knots(0, self.length, 0.06, (), self.corner))] + [(u, 0.0) for u in np.linspace(-1, 1, 9)[1:-1]]
        path = []
        for u, l in rim:
            q = tuple(self.at(u, l))
            if not path or math.dist(q, path[-1]) > 0.002:
                path.append(q)
        path.append(path[0])
        p.sweep_tube(label + "_piping", path, [0.0033] * len(path), M("leather_dark"), sides=6, caps=False)

    def sew(self, p, label, **thread):
        """Thread along the seams."""
        for s in self.side:
            for k in (-1, 1):
                for off in (-0.0085, 0.0085):
                    ls = np.linspace(0.008, self.length - 0.008, 90)
                    stitches(p, label, [self.at(k * s + off / self.width(l), l, 0.0003) for l in ls], self.d, M("stitch"), **thread)
        inner = min(self.side, default=0.9) - 0.05
        for c in self.cross:
            stitches(p, label, [self.at(u, c + 0.0075, 0.0003) for u in np.linspace(-inner, inner, 30)], self.d, M("stitch"), **thread)


def headrest(p, x, y, z, lean, half=0.128, fine=True):
    along, out = (0, math.cos(lean), math.sin(lean)), (0, math.sin(lean), -math.cos(lean))
    pad = Cushion((x, y, z), along, out, half, 0.170, 0.046, 0.040, corner=0.050, soft_edge=0.045, side=(0.68,), seed=x * 9)
    pad.build(p, "headrest", "leather", "leather_dark", fine=fine)
    pad.sew(p, "headrest_thread")
    for dx in (-0.055, 0.055):
        a = np.array([x + dx, y, z]) + np.array(along) * 0.03
        p.cylinder("headrest_post", a, a - np.array(along) * 0.095, 0.0058, M("chrome"), sides=16)
        foot = a - np.array(along) * 0.062
        p.cylinder("headrest_collar", foot, foot - np.array(along) * 0.012, 0.0105, M("plastic_black"), sides=20)


@lru_cache
def front_seat(x):
    """(cushion, back) of a front seat."""
    tilt, lean = math.radians(3.0), math.radians(10.0)
    seat = Cushion((x, -0.722, 0.100), (0, math.sin(tilt), -math.cos(tilt)), (0, math.cos(tilt), math.sin(tilt)), 0.222, 0.495, 0.058, 0.040,
                   bolster=0.022, side=(0.60,), cross=tuple(np.arange(0.10, 0.44, 0.055)), soft_edge=0.050, corner=0.060, seed=1.3 + x)
    back = Cushion((x, -0.690, 0.128), (0, math.cos(lean), math.sin(lean)), (0, math.sin(lean), -math.cos(lean)), 0.220, 0.610, 0.050, 0.045,
                   bolster=0.028, side=(0.58,), cross=tuple(np.arange(0.13, 0.55, 0.060)), soft_edge=0.050, corner=0.085, bow=0.010, taper=0.022, seed=4.1 + x)
    return seat, back


def beside(x, k, reach, z, y, spare):
    """`reach` to the side `k` of a seat at `x`, or as far as there is room."""
    return x + k * min(reach, room(z, y, spare) - k * (x - f.CX))


def front_seats(p):
    dark, black, chrome = M("trim_dark"), M("plastic_black"), M("chrome")
    for x in f.SEAT_X:
        outer = -1 if x < f.CX else 1
        for cushion, label in zip(front_seat(x), ("seat", "seat_back")):
            cushion.build(p, label, "leather", "leather_dark")
            cushion.sew(p, label + "_thread")
        lean = math.radians(10.0)
        headrest(p, x, -0.055, 0.262, lean)
        # The frame on its rollers, the skirts, and the levers.
        rails = seat_rails(x)
        p.box("seat_pan", (sum(rails) / 2, -0.768, -0.140), (abs(rails[0] - rails[1]) / 2 + 0.016, 0.010, 0.215), dark, bevel=0.005)
        for rail in rails:
            p.box("seat_leg", (rail, -0.780, -0.140), (0.007, 0.022, 0.205), M("dark_metal"), bevel=0.002)
            for z in (-0.320, 0.040):
                p.box("roller", (rail, -0.791, z), (0.017, 0.011, 0.026), M("dark_metal"), bevel=0.003)
        for k in (-1, 1):
            path = [(-0.750, -0.02), (-0.735, 0.09), (-0.700, 0.145), (-0.600, 0.172)]
            tube(p, "recline_arm", [(beside(x, k, 0.202, z, y, 0.016), y, z) for y, z in path], 0.0085, M("dark_metal"), count=14)
        front = -0.392
        tube(p, "slide_bar", [(x - 0.10, -0.776, front + 0.05), (x - 0.10, -0.779, front - 0.006), (x - 0.085, -0.780, front - 0.022), (x + 0.085, -0.780, front - 0.022), (x + 0.10, -0.779, front - 0.006), (x + 0.10, -0.776, front + 0.05)], 0.0052, chrome, count=26, sides=10)
        crank = Spot((x - outer * 0.130, -0.752, front + 0.010), (0, 0, -1))
        p.cylinder("crank_shaft", crank(0, 0, -0.03), crank(0, 0, 0.018), 0.006, chrome, sides=16)
        slab(p, "crank_arm", crank.moved(0, 0, 0.012, 0.5), f.rounded([(-0.010, -0.009), (0.050, -0.006), (0.050, 0.006), (-0.010, 0.009)], 0.005, 4), soft(0.006, 0.002), chrome)
        knob = crank.moved(0, 0, 0.012, 0.5)
        p.revolve("crank_knob", [(0.006, 0.004), (0.0095, 0.008), (0.0100, 0.022), (0.0080, 0.027), (0.0, 0.029)], knob(0.044, 0), knob.c, black, sides=20, caps=False)
        lever = np.array([x - outer * 0.226, -0.728, 0.060])
        p.sweep_tube("recline", [tuple(lever), tuple(lever + (0, 0.012, -0.05)), tuple(lever + (0, 0.022, -0.105))], [(0.006, 0.006), (0.0050, 0.0085), (0.0045, 0.0110)], black, sides=14)
        seat_pocket(p, front_seat(x)[1])


def seat_pocket(p, back):
    """On the back of a front seat, for charts."""
    us, ls = np.linspace(-0.74, 0.74, 21), np.linspace(0.09, 0.37, 11)

    def at(u, l, lift):
        s, t = (l - 0.09) / 0.28, 1 - (u / 0.74) ** 6
        return back.at(u, l, -0.0012 - lift - t * (1 - (1 - s) ** 2) * 0.020, face=-1)
    behind = at(0, 0.2, 9.0)
    strip(p, "seat_pocket", [[at(u, l, 0) for u in us] for l in ls], M("leather"), toward=behind)
    tube(p, "seat_pocket_hem", [at(u, 0.37, 0) for u in us], 0.0036, M("leather_dark"), sides=8)
    stitches(p, "seat_pocket_thread", [at(u, 0.352, 0.0004) for u in us], -back.d, M("stitch"))


@lru_cache
def rear_seat(x):
    lean = math.radians(9.0)
    seat = Cushion((x, -0.655, 1.225), (0, 0.06, -1), (0, 1, 0.06), 0.232, 0.450, 0.055, 0.050, bolster=0.010, side=(0.66,), cross=tuple(np.arange(0.12, 0.40, 0.065)), corner=0.040, seed=2 + x)
    back = Cushion((x, -0.630, 1.235), (0, math.cos(lean), math.sin(lean)), (0, math.sin(lean), -math.cos(lean)), 0.232, 0.620, 0.055, 0.040,
                   bolster=0.012, side=(0.66,), cross=tuple(np.arange(0.12, 0.56, 0.070)), corner=0.050, bow=0.010, seed=6 + x)
    return seat, back


def rear_bench(p):
    for x in (f.CX - 0.234, f.CX + 0.234):
        for cushion, label in zip(rear_seat(x), ("bench", "bench_back")):
            cushion.build(p, label, "leather", "leather_dark", step=0.060, fine=False)
            cushion.sew(p, label + "_thread", pitch=0.014, length=0.010)
        headrest(p, x, 0.020, 1.350, math.radians(9.0), 0.115, fine=False)
    p.box("bench_base", (f.CX, -0.755, 1.030), (0.300, 0.062, 0.185), M("carpet"), bevel=0.012)


def baggage(p):
    """The raised floor behind the bench, its net and the shelf."""
    carpet, y = M("carpet"), -0.590
    zs = np.linspace(1.300, REAR_Z - 0.004, 12)

    def sheet_at(y, zs):
        return [[(f.CX + k * (f.skin_x(z, y, f.LINING) + 0.002), y, z) for z in zs] for k in np.linspace(-1, 1, 9)]
    strip(p, "baggage_floor", sheet_at(y, zs), carpet, toward=(f.CX, 5, 1.6))
    shelf = np.linspace(1.700, REAR_Z - 0.004, 8)
    strip(p, "shelf", sheet_at(-0.160, shelf), M("liner"), toward=(f.CX, 5, 1.8))
    strip(p, "shelf_under", sheet_at(-0.172, shelf), M("trim_dark"), toward=(f.CX, -5, 1.8))
    x = f.skin_x(1.70, -0.166, f.LINING)
    tube(p, "shelf_edge", [(f.CX - x, -0.166, 1.700), (f.CX + x, -0.166, 1.700)], 0.0075, M("trim_dark"), sides=12)
    # The net, hooked to rings at the sides, hangs a little slack.
    def net(s, t):
        z = 1.500 + 0.02 * math.sin(math.pi * t)
        y = -0.560 + 0.360 * t - 0.022 * math.sin(math.pi * s) * t
        return np.array([f.CX + (2 * s - 1) * (f.skin_x(z, y, f.LINING) - 0.006), y, z + 0.035 * math.sin(math.pi * s) * math.sin(math.pi * t)])
    n = 11
    for i in range(-5, n + 1):
        for lean in (1, -1):
            points = [(i / n + lean_t * 5 / n if lean > 0 else 1 - i / n - lean_t * 5 / n, lean_t) for lean_t in np.linspace(0, 1, 11)]
            points = [net(s, t) for s, t in points if -1e-6 <= s <= 1 + 1e-6]
            if len(points) > 1:
                p.sweep_tube("net", [tuple(q) for q in points], [0.0016] * len(points), M("belt"), sides=4, caps=False)
    for t in (0.0, 1.0):
        ribbon(p, "net_hem", [net(s, t) for s in np.linspace(0, 1, 7)], (0, 1, 0), 0.022, M("belt"), count=24)
    for side in SIDES:
        placard(p, wall(1.62, -0.30, side), f"cabin-baggage-{'l' if side < 0 else 'r'}", 0.110, 0.034,
                [("BAGGAGE AREA", 0, 0.0085, 0.0058), ("120 LBS. MAXIMUM", 0, 0.0, 0.0050), ("SECURE WITH NET", 0, -0.0085, 0.0042)], density=3000)


# ---------------------------------------------------------------------------
# Belts
# ---------------------------------------------------------------------------
BELT = 0.046


def buckle(p, spot, tongue=False):
    """A lift-lever buckle, or the tongue that goes into it; b along the strap."""
    if tongue:
        slab(p, "tongue", spot, f.rounded([(-0.026, -0.022), (0.026, -0.022), (0.026, 0.004), (0.013, 0.012), (0.013, 0.038), (-0.013, 0.038), (-0.013, 0.012), (-0.026, 0.004)], 0.004, 3), soft(0.0028, 0.0008), M("chrome"))
        return
    slab(p, "buckle", spot, oblong(0.056, 0.060, 0.007), [(0.001, 0), (0, 0.002), (0, 0.010), (0.0012, 0.0128), (0.004, 0.0140)], M("steel"))
    slab(p, "buckle_lid", spot.moved(0, 0.002, 0.0138), oblong(0.048, 0.046, 0.005), soft(0.0035, 0.0014), M("chrome"))
    slab(p, "buckle_mark", spot.moved(0, 0.004, 0.0172), oblong(0.024, 0.012, 0.003), soft(0.0006, 0.0003), M("plastic_black"))


def belts(p):
    for x in f.SEAT_X:
        outer = -1 if x < f.CX else 1
        seat, back = front_seat(x)
        # The harness: from the door post, over the backrest's shoulder and
        # down it to the lap belt.
        post = wall(0.436, 0.120, outer, -0.034)
        slab(p, "harness_plate", post, oblong(0.034, 0.062, 0.008), soft(0.004, 0.0015), M("steel"))
        p.revolve("harness_bolt", [(0.0105, 0.004), (0.0105, 0.009), (0.0085, 0.0115), (0.0, 0.0120)], post(0, 0.012), post.c, M("chrome"), sides=6, caps=False)
        ring = post(0, -0.022, 0.010)
        tube(p, "harness_ring", [post(-0.026, -0.018, 0.006), post(-0.028, -0.030, 0.013), post(0.028, -0.030, 0.013), post(0.026, -0.018, 0.006), post(-0.026, -0.018, 0.006)], 0.0028, M("chrome"), count=28, sides=8)
        def over(l, lift):
            """On the backrest's shoulder, 0.112 out."""
            return back.at(outer * min(0.112 / back.width(l), 1.0), l, lift)
        hang = [post(0, -0.022, 0.0135), post(0, -0.050, 0.0200), post(0, -0.095, 0.034) + (0, 0, -0.035), over(back.length, 0.0) + (outer * 0.020, 0.024, 0.030),
                over(back.length - 0.014, 0.014), back.rest(outer * 0.52, back.length - 0.060)]
        lie = [back.rest(outer * s, l) for s, l in ((0.50, 0.47), (0.47, 0.38), (0.43, 0.28), (0.40, 0.18))]
        ways = [(0, 0, 1), (0, 0, 1), (outer * -0.3, 0, 0.9), (-outer, 0, 0.35)] + [(-outer, 0.0, 0)] * 6
        ribbon(p, "harness", hang + lie, ways, BELT, M("belt"), count=70)
        end = Spot(back.rest(outer * 0.40, 0.165), back.d, -back.l)
        buckle(p, end, tongue=True)
        # The lap belt's halves, lying on the cushion.
        for k in (-1, 1):
            reach = 0.15 if k == outer else 0.10
            anchor = np.array([beside(x, k, 0.214, 0.075, -0.755, 0.004), -0.755, 0.075])
            path = [anchor, np.array([beside(x, k, 0.226, 0.052, -0.690, 0.002), -0.690, 0.052]), seat.rest(k * 0.93, 0.085), seat.rest(k * 0.74, 0.125), seat.rest(k * 0.52, 0.165), seat.rest(k * 0.52 - k * reach / 0.22, 0.165 + 0.35 * reach)]
            turned = [(0, 0, 1)] * 2 + [(0, 0.1, 1), (k * 0.2, 0, 1), (k * 0.35, 0, 1), (k * 0.35, 0, 1)]
            ribbon(p, "lap", path, turned, BELT, M("belt"), count=44)
            way = path[-1] - path[-2]
            buckle(p, Spot(path[-1] + way * 0.06 / np.linalg.norm(way) * 0.4 + seat.d * 0.004, seat.d, way), tongue=k == outer)
    for x in (f.CX - 0.234, f.CX + 0.234):
        seat, back = rear_seat(x)
        for k in (-1, 1):
            path = [seat.at(k * 0.62, 0.02, 0.0), seat.rest(k * 0.60, 0.07), seat.rest(k * 0.52, 0.14), seat.rest(k * 0.20, 0.21)]
            ribbon(p, "rear_lap", path, [(1, 0, 0)] * 2 + [(0.8, 0, 0.5 * k), (0.4, 0, k)], BELT, M("belt"), count=26)
            way = path[-1] - path[-2]
            buckle(p, Spot(path[-1] + way * 0.2, seat.d, way), tongue=k < 0)


def jacks(p):
    """The headsets' sockets on the panel behind each door."""
    for side in SIDES:
        s = wall(0.545, -0.318, side, f.LINING)
        slab(p, "jack_plate", s, oblong(0.066, 0.030, 0.004, 3), soft(0.002, 0.0008), M("plastic_black"))
        for a in (-0.017, 0.017):
            p.revolve("jack", [(0.0088, 0.002), (0.0088, 0.0045), (0.0076, 0.0060), (0.0042, 0.0060), (0.0038, 0.0050)], s(a, 0), s.c, M("chrome"), sides=6 if a > 0 else 24, caps=False)
            p.add_mesh("jack_hole", [s(a + x, b, 0.0052) for x, b in round_loop(0.0040, 14)], [tuple(range(14))], M("black"), smooth=False)


def cockpit_shell():
    p = Part("cockpit-shell")
    lining_panels(p)
    headliner(p)
    for side in SIDES:
        door(p, side)
    glareshield(p)
    fittings_overhead(p)
    floor_fittings(p)
    front_seats(p)
    rear_bench(p)
    baggage(p)
    belts(p)
    jacks(p)
    return p


def parts():
    return {"cockpit_shell": cockpit_shell}
