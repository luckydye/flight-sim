"""What carries the aircraft, steers it, pulls it and stands under it: wings,
struts, tail, control surfaces, landing gear, propeller and position lights.

Wings, tailplane and fin are each a `Foil`: a section swept along a span, with
a rounded tip. A `Moving` is the hinge between one and its control surface, and
knows both sides of the gap: the surface's round nose, and the cove it turns in.
"""
import math

import numpy as np

from . import frame as f
from .materials import ACCENT, NAVY, WHITE, M
from .paint import Canvas, box, circle, line, make_image, material, noise, normals_from, outlined, polygon, ring
from .part import Part, smoothstep

EDGE = 0.0012          # Half the thickness a trailing edge is folded to.
GAP = 0.006            # Between a surface and what is round it.
SHEET = 0.0016         # The skin's thickness where its edge shows.
FLAT = 0.30            # The wing's upper skin is level this near the centreline.
FRONT = [0.5 * (k / 20) ** 2 for k in range(21)]     # Chord shares, close at the leading edge.


# --- Sheets ----------------------------------------------------------------
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def sheet(p, label, rows, mat, inside, uv=None, hollow=False, lead=None):
    """A smooth sheet through rows of points, facing away from `inside` (a
    point, or one a row), or toward it if `hollow`. `uv` places a point on its
    canvas. With `lead`, the first column is a leading edge that faces there,
    so that upper and lower side shade as one."""
    g = np.array(rows, float)
    n, m = g.shape[:2]
    along, across = np.gradient(g, axis=0), np.gradient(g, axis=1)
    normals = np.cross(along, across)
    length = np.linalg.norm(normals, axis=2, keepdims=True)
    assert length.min() > 0, label
    normals /= length
    inside = np.asarray(inside, float)
    turned = np.sum(normals * (g - (inside[:, None] if inside.ndim == 2 else inside))) * (-1 if hollow else 1) < 0
    if turned:
        normals = -normals
    if lead is not None:
        for i in range(n):
            s = unit(along[i, 0])
            normals[i, 0] = unit(np.array(lead) - s * (s @ np.array(lead)))
    middle = np.abs(g[..., 0] - f.CX) < 1e-6
    if middle[0].all() and not middle.all():      # Its other half is the mirror image.
        normals[0, :, 0] = 0
        normals[0] /= np.linalg.norm(normals[0], axis=1, keepdims=True)
    faces = [(i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1) for i in range(n - 1) for j in range(m - 1)]
    points = g.reshape(-1, 3)
    return p.add_mesh(label, points, [q[::-1] for q in faces] if turned else faces, mat,
                      uvs=None if uv is None else [uv(q) for q in points], normals=normals.reshape(-1, 3))


def cap(p, label, loop, mat, out):
    """A flat face over a loop of points, facing `out`."""
    loop = np.array(loop)
    normal = np.cross(loop, np.roll(loop, -1, 0)).sum(0)
    face = tuple(range(len(loop)))
    return p.add_mesh(label, loop, [face if normal @ np.asarray(out) > 0 else face[::-1]], mat, smooth=False)


def plate(p, label, loop, across, mat, bevel=0.0):
    """A loop of points thickened by the vector `across`, half to each side."""
    half = np.asarray(across) / 2
    n = len(loop)
    verts = [q - half for q in loop] + [q + half for q in loop]
    faces = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)]
    return p.add_mesh(label, verts, faces, mat, smooth=bevel > 0, bevel=bevel, closed=True)


def fairing(p, label, path, chords, thicks, mat, n=14, caps=True, loop=None):
    """A streamlined tube along `path`, its section's chord fore and aft."""
    section = loop or f.naca4(n, 0.0, 0.4, 1.0)
    path = [np.array(q, float) for q in path]
    rings = []
    for i, q in enumerate(path):
        run = unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)])
        aft = unit(np.array([0, 0, 1.0]) - run * run[2])
        out = np.cross(run, aft)
        rings.append([tuple(q + aft * (u - 0.4) * chords[i] + out * v * thicks[i]) for u, v in section])
    return p.loft(label, rings, mat, caps=caps)


# --- Foils -----------------------------------------------------------------
class Foil:
    """A wing or what is built like one. `at(side, d, u, v)` places a point of
    the section `d` along the span; `camber` and `thick` are NACA's; from `tip`
    on, the end is rounded off until `end`: the leading edge falls back by
    `front` chords, the trailing edge comes forward by `back`, the whole bends
    down by `droop`."""

    def __init__(self, at, chord, camber, thick, tip, end, front, back, droop=0.0):
        self.at, self.chord, self.camber, self.thick = at, chord, camber, thick
        self.tip, self.end, self.front, self.back, self.droop = tip, end, front, back, droop

    def height(self, u, up):
        """The skin's, in chords, above (`up` 1) or below (-1) the chord line."""
        m, p = self.camber, 0.4
        middle = m / p ** 2 * (2 * p * u - u * u) if u < p else m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * u - u * u)
        half = 5 * self.thick * (0.2969 * math.sqrt(u) - 0.1260 * u - 0.3516 * u * u + 0.2843 * u ** 3 - 0.1036 * u ** 4)
        return middle + up * half

    def rounding(self, d):
        """At `d`: how thick the end still is (1 to 0), and how far its
        outline has gone in (0 to 1)."""
        t = min(max((d - self.tip) / (self.end - self.tip), 0.0), 1.0)
        return math.sqrt(1 - t * t), 1 - math.sqrt(1 - t ** 2.5), t

    def point(self, side, d, u, up, out=0.0):
        """Of the skin; `out` metres off it."""
        k, inward, t = self.rounding(d)
        c = self.chord(d)
        v = (self.height(u, up) + up * EDGE / c * u) * k - self.droop * t * t + up * out / c
        return np.array(self.at(side, d, self.front * inward + u * (1 - (self.front + self.back) * inward), v))

    def stations(self, d0, count=12):
        """Along the rounded end from `d0`, closer together outward, to a hair
        short of its end, where the section would be a line."""
        q0, q1 = math.asin((d0 - self.tip) / (self.end - self.tip)), math.pi / 2 - 0.004
        return [self.tip + (self.end - self.tip) * math.sin(q0 + (q1 - q0) * k / count) for k in range(count + 1)]


def wing_at(side, d, u, v):
    """frame's wing, level in the middle, where the skin crosses the cabin."""
    x, y, z = f.wing_point(side, d, u, v)
    if d < FLAT:
        x = f.CX + side * d + (x - f.CX - side * d) * d / FLAT
        y += math.tan(f.WING_DIHEDRAL) * (FLAT - d) ** 2 / (2 * FLAT)
    return x, y, z


def fin_chord(y):
    return f.fin_point(1, y, 1, 0)[2] - f.fin_point(1, y, 0, 0)[2]


WING = Foil(wing_at, f.wing_chord, 0.024, 0.12, 5.03, f.WING_TIP, 0.30, 0.06, 0.050)
STAB = Foil(f.stab_point, f.stab_chord, 0.0, 0.09, 1.594, f.STAB_TIP, 0.16, 0.06)
FIN = Foil(f.fin_point, fin_chord, 0.0, 0.09, 1.279, f.FIN_TOP, 0.12, 0.05)

# --- Hinges ----------------------------------------------------------------
# Each kind of surface: its foil, how far it turns up and down (left and right)
# in degrees, where it begins and ends, and where its brackets are.
KINDS = {
    "flap": (WING, 0, 30, (0.562, 2.636), (0.74, 1.60, 2.46)),
    "aileron": (WING, 20, 15, (2.643, 5.012), (2.80, 3.84, 4.86)),
    "elevator": (STAB, 28, 23, (0.105, 1.594), (0.27, 0.85, 1.45)),
    "rudder": (FIN, 16, 16, (0.162, 1.279), (0.26, 0.70, 1.16)),
}
FLAP_STEP = 0.0050      # The flap's top lies this far under the wing's lip,
FLAP_LIP = 0.040        # which reaches this far aft of the hinge.
SLOT = 0.026            # A nose is cut this wide about a bracket.


class Moving:
    def __init__(self, name):
        self.name, self.kind = name, name.split("-")[0]
        self.foil, up, down, self.ends, self.brackets = KINDS[self.kind]
        self.travel = {1: math.radians(up), -1: math.radians(down)}
        self.side, self.share = f.SURFACES[name][1], f.SURFACES[name][4]
        self.pivot, self.axis = f.hinge(name)
        self.known = {}

    def skin(self, d, u, up):
        """The surface's own skin: a step under the wing's lip on the flap's
        top, and cut slantwise at the elevator's inner end, for the rudder."""
        c = self.foil.chord(d)
        out = 0.0
        if self.kind == "flap" and up > 0:
            out = -FLAP_STEP * (1 - smoothstep(((u - self.share) * c - FLAP_LIP) / 0.07))
        if self.kind == "elevator":
            d += 0.10 * max(0.0, (u - self.share) / (1 - self.share)) * max(0.0, 1 - (d - self.ends[0]) / 0.30)
        return self.foil.point(self.side, d, u, up, out)

    def frame(self, d):
        """At `d`: the hinge line's point, and aft and up as seen along it (aft
        stretched so that a circle about the hinge is one)."""
        if d not in self.known:
            i = 1 if self.kind == "rudder" else 0
            a, axis = np.array(self.pivot), np.array(self.axis)
            low, high = (np.array(self.foil.at(self.side, d, self.share, v)) for v in (-0.01, 0.01))
            hinge = a + axis * ((low[i] + high[i]) / 2 - a[i]) / axis[i]
            aft = unit(np.subtract(self.foil.at(self.side, d, self.share + 0.01, 0), self.foil.at(self.side, d, self.share, 0)))
            stretch = 1 / math.sqrt(1 - (aft @ axis) ** 2)
            self.known[d] = hinge, aft * stretch, unit(high - low), stretch ** 2
        return self.known[d]

    def place(self, d, a, b):
        """The point `a` aft of the hinge and `b` above it."""
        hinge, aft, up, _ = self.frame(d)
        return hinge + aft * a + up * b

    def local(self, d, point):
        hinge, aft, up, square = self.frame(d)
        return (point - hinge) @ aft / square, (point - hinge) @ up

    def tangent(self, d, up):
        """Where the round nose meets the skin: chord share, angle and radius."""
        near = []
        for u in np.linspace(self.share - 0.01, self.share + 0.08, 60):
            a, b = self.local(d, self.skin(d, u, up))
            near.append((math.hypot(a, b), u, math.atan2(b, -a)))
        r, u, angle = min(near)
        return u, angle, r

    def nose(self, d, count=12, out=0.0):
        """The nose's arc, from the top round the front to the bottom."""
        (_, a0, r0), (_, a1, r1) = self.tangent(d, 1), self.tangent(d, -1)
        points = []
        for k in range(count + 1):
            t = k / count
            angle, r = a0 + (a1 - a0) * t, r0 + (r1 - r0) * t + out
            points.append(self.place(d, -math.cos(angle) * r, math.sin(angle) * r))
        return points

    def lip(self, d, up):
        """The chord share at which the fixed skin ends: clear of the skin
        aft of the hinge, at full travel."""
        r = self.tangent(d, up)[2]
        aft = FLAP_LIP if self.kind == "flap" and up > 0 else -r * math.tan(self.travel[-1 if up < 0 else 1] / 2) - GAP
        return self.share + aft / self.foil.chord(d)

    def cove(self, d, count=12):
        """The fixed side of the gap, from the upper lip's edge to the lower's."""
        wall = max(self.tangent(d, 1)[2], self.tangent(d, -1)[2]) + GAP
        ends = {}
        for up in (1, -1):
            angle = up * 0.9
            for _ in range(6):
                u = self.share - wall * math.cos(angle) / self.foil.chord(d)
                b = self.local(d, self.foil.point(self.side, d, u, up, -2 * SHEET))[1]
                angle = math.asin(max(-0.98, min(0.98, b / wall)))
            ends[up] = angle
        arc = [ends[1] + (ends[-1] - ends[1]) * k / count for k in range(count + 1)]
        lips = {up: [self.foil.point(self.side, d, self.lip(d, up), up, out) for out in (0.0, -SHEET)] for up in (1, -1)}
        return lips[1] + [self.place(d, -math.cos(a) * wall, math.sin(a) * wall) for a in arc] + lips[-1][::-1]


def shares(start):
    """FRONT from `start` on."""
    return [start] + [u for u in FRONT if u > start + (0.002 if start else 0)]


def fixed(p, label, foil, side, ds, moving, mats, uv, front=(0.0, 0.0), cove=None):
    """The part of a foil ahead of a surface over `ds`, open at `front` (chord
    shares above and below the leading edge), with the cove it turns in."""
    middle = [foil.at(side, d, 0.3, 0.0) for d in ds]
    for up, start, mat in zip((1, -1), front, mats):
        head = shares(start)
        rows = [[foil.point(side, d, u, up) for u in head + list(np.linspace(0.5, moving.lip(d, up), 6)[1:])] for d in ds]
        sheet(p, f"{label}_{up}", rows, mat, middle, uv, lead=(0, 0, -1) if start == 0 else None)
    walls = [moving.cove(d) for d in ds]
    hinge = [moving.frame(d)[0] for d in ds]
    for name, columns in (("lip_up", slice(0, 2)), ("roof", slice(1, 3)), ("wall", slice(2, -2)), ("floor", slice(-3, -1)), ("lip_low", slice(-2, None))):
        edge = name.startswith("lip")
        sheet(p, f"{label}_{name}", [w[columns] for w in walls], M("white") if edge else cove, middle if edge else hinge, hollow=not edge)


def fixed_loop(foil, side, d, moving):
    """The outline of the section `fixed` makes, for a rib."""
    top = [foil.point(side, d, u, 1) for u in FRONT[::-1]]
    low = [foil.point(side, d, u, -1) for u in FRONT[1:]]
    return top + low + moving.cove(d)[::-1]


def full_loop(foil, side, d, start=0.0, inset=0.0):
    us = shares(start) + list(np.linspace(0.5, 1, 8)[1:])
    return [foil.point(side, d, u, 1, -inset) for u in us[::-1]] + [foil.point(side, d, u, -1, -inset) for u in us[0 if start else 1:]]


def bracket(p, moving, d):
    """A hinge bracket: an arm out of the cove to the hinge pin."""
    r = moving.tangent(d, -1)[2]
    arm = [(-(r + GAP + 0.004), 0.42 * r), (-0.010, 0.0085)]
    arm += [(math.cos(a) * 0.0085, math.sin(a) * 0.0085) for a in np.linspace(math.pi / 2, -math.pi / 2, 9)]
    arm += [(-0.010, -0.0085), (-(r + GAP + 0.004), -0.42 * r)]
    axis = np.array(moving.axis)
    plate(p, "bracket", [moving.place(d, a, b) for a, b in arm], axis * 0.0050, M("aluminium"))
    pin = moving.frame(d)[0]
    p.cylinder("pin", pin - axis * 0.0085, pin + axis * 0.0085, 0.0042, M("steel"), sides=12)


# --- Paint -----------------------------------------------------------------
def stain(c, shape, soft, share, color):
    """Dirt: a colour let through by `share`, fading over `soft`."""
    distance, bounds = shape
    rows, columns = c.window([b + s * soft for b, s in zip(bounds, (-1, -1, 1, 1))])
    x, y = window_grid(c, rows, columns)
    amount = np.clip(0.5 - distance(x, y) / soft, 0, 1) * share
    c.apply(rows, columns, amount.astype(np.float32), color=color, rough=0.6)


def window_grid(c, rows, columns):
    x = (np.arange(columns.start, columns.stop) + 0.5) / c.w * c.width - c.width / 2
    y = c.height / 2 - (np.arange(rows.start, rows.stop) + 0.5) / c.h * c.height
    return np.meshgrid(x, y)


def rivets(c, points, pitch=0.026, r=0.0034, proud=0.0009):
    """A row of round heads along a polyline of canvas points."""
    for a, b in zip(points, points[1:]):
        a, b = np.array(a), np.array(b)
        n = max(1, round(np.linalg.norm(b - a) / pitch))
        for k in range(n):
            x, y = a + (b - a) * (k + 0.5) / n
            c.fill(circle(x, y, r * 1.55), soft=r * 0.8, shade=0.55)
            stain(c, ring(x, y, r * 0.9, r * 1.5), r * 0.8, 0.45, "#7f807d")
            c.fill(circle(x, y, r), soft=r * 0.8, height=proud)


def lap(c, points, width=0.0022, dirt=0.30):
    """Where one skin ends on the next."""
    for a, b in zip(points, points[1:]):
        stain(c, line(*a, *b, 0.004), 0.010, dirt * 0.5, "#6d6a62")
        c.fill(line(*a, *b, width), soft=0.0015, color="#8f9192", shade=0.55, height=-0.0007)


def sag(c, points, depth=0.0005):
    """The skin drawn in along a row of rivets."""
    for a, b in zip(points, points[1:]):
        c.fill(line(*a, *b, 0.006), soft=0.045, height=-depth)


def weathered(c, seed, grime=0.05):
    """Uneven gloss, a slightly wavy skin and a breath of dirt."""
    n = noise(1024, 1, 40, seed, 1.0)
    x, y = c.grid()
    i, j = ((a / 1.4 * 1024).astype(int) % 1024 for a in (-y, x))
    n = n[i, j]
    c.rough += 0.05 * n
    c.relief += 0.000025 * n
    c.color *= (1 + grime * 0.35 * n - grime * 0.2)[..., None]


WING_CANVAS = 5.54       # Its length: a little past the tip, so that no edge bleeds in.


def painted(c):
    """The canvas's material, made once: gloss, metal and occlusion at half its
    size, as they vary slowly and the wings' maps are the largest there are."""
    if c.made is None:
        ones = np.ones((c.h, c.w, 1), np.float32)
        orm = np.concatenate([np.stack([c.shade, c.rough, c.metal], -1), ones], -1)
        orm = orm.reshape(c.h // 2, 2, c.w // 2, 2, 4).mean((1, 3))
        normal = normals_from(c.relief, c.texel, False) * 0.5 + 0.5
        c.made = material(c.name, base=make_image(c.name, np.concatenate([np.clip(c.color, 0, 1), ones], -1), True),
                          normal=make_image(c.name + "-normal", np.concatenate([normal, ones], -1), False),
                          orm=make_image(c.name + "-orm", np.clip(orm, 0, 1), False))
    return c.made


def plan(d, z):
    """A point of the wing from above on its canvases: outward and forward."""
    return d - f.WING_TIP / 2, 0.6775 - (z - f.WING_LE_Z)


def wing_canvas(name):
    return Canvas(name, WING_CANVAS, WING_CANVAS / 4, 4096 / WING_CANVAS - 0.01, WHITE, rough=0.30)


def wing_uv(canvas):
    return lambda q: canvas.uv(*plan(abs(q[0] - f.CX), q[2]))


def on_wing(d, u):
    return plan(d, f.wing_point(1, d, u, 0)[2])


def tip_paint(c):
    """The wing tips' navy, with the pinstripe inboard of it."""
    out = WING_CANVAS / 2 + 0.01

    def slant(d):
        return [plan(d + 0.10, f.WING_LE_Z - 0.02), plan(d, f.WING_LE_Z + 1.38)]
    for d, width, color in ((5.115, None, NAVY), (5.090, 0.014, ACCENT)):
        a, b = slant(d)
        shape = line(*a, *b, width) if width else polygon([a, (out, a[1]), (out, b[1]), b])
        c.fill(shape, color=color, rough=0.27)


RIBS = [0.62, 0.99, 1.37, 1.75, 2.13, 2.52, 2.90, 3.28, 3.66, 4.04, 4.42, 4.72, 4.99]


def wing_structure(c, spars, rear):
    """Ribs, spars and stringers, as rivets and laps. `rear(d)` is the chord
    share the fixed skin ends at."""
    for d in RIBS:
        row = [on_wing(d, 0.055), on_wing(d, rear(d) - 0.012)]
        sag(c, row)
        rivets(c, row, 0.030)
    for u, pitch, double in spars:
        ends = [on_wing(d, u) for d in (0.585, f.WING_BREAK, 5.01)]
        sag(c, ends)
        rivets(c, ends, pitch)
        if double:
            rivets(c, [on_wing(d, u + 0.012) for d in (0.585, f.WING_BREAK, 5.01)], pitch)
    for d in (1.56, 2.605, 3.85):
        lap(c, [on_wing(d, 0.05), on_wing(d, rear(d))])
        rivets(c, [on_wing(d + 0.012, 0.06), on_wing(d + 0.012, rear(d) - 0.01)], 0.022)
    lap(c, [on_wing(d, spars[0][0] - 0.008) for d in (0.56, f.WING_BREAK, 5.02)])
    # The tip is screwed on.
    lap(c, [on_wing(5.03, 0.02), on_wing(5.03, 0.99)], dirt=0.2)
    for k in range(17):
        c.screw(*on_wing(5.045, 0.05 + 0.054 * k), 0.0042)


def rear_share(d):
    return 0.70 if d < 2.64 else 0.75


def upper_canvas():
    c = wing_canvas("wing-upper")
    tip_paint(c)
    wing_structure(c, [(0.255, 0.024, True), (0.42, 0.032, False), (0.56, 0.032, False), (0.675, 0.028, False)], rear_share)
    # The tank's cover: screwed, between the spars.
    a, b = on_wing(0.70, 0.29), on_wing(1.52, 0.655)
    tank = box((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (b[0] - a[0]) / 2, (a[1] - b[1]) / 2, 0.03)
    c.fill(outlined(tank, 0.0025), soft=0.0015, color="#8f9192", shade=0.55, height=-0.0006)
    for k in range(28):
        for y in (a[1] - 0.014, b[1] + 0.014):
            c.screw(a[0] + 0.03 + k * (b[0] - a[0] - 0.06) / 27, y, 0.0040)
    x, y = on_wing(1.18, 0.33)
    stain(c, line(x, y - 0.06, x, y - 0.55, 0.05), 0.09, 0.16, "#9a937c")
    for d0, d1, u in ((0.56, 2.64, 0.735), (2.64, 5.02, 0.75)):
        stain(c, line(*on_wing(d0, u), *on_wing(d1, u), 0.012), 0.03, 0.25, "#77736a")
    weathered(c, 31)
    return c


PLATES = [(1.18, 0.50), (1.94, 0.50), (2.71, 0.50), (3.47, 0.50), (4.23, 0.50), (4.86, 0.50), (2.71, 0.19), (3.84, 0.19)]


def lower_canvas():
    c = wing_canvas("wing-lower")
    tip_paint(c)
    wing_structure(c, [(0.255, 0.024, True), (0.40, 0.032, False), (0.60, 0.032, False), (0.675, 0.028, False)], rear_share)
    for d, u in PLATES:
        # A round inspection cover on its screws.
        x, y = on_wing(d, u)
        c.fill(circle(x, y, 0.071), soft=0.006, shade=0.72)
        c.fill(circle(x, y, 0.066), soft=0.0015, height=0.0009, color="#e2e4e5")
        c.fill(ring(x, y, 0.0655, 0.0672), color="#9a9c9d", shade=0.6)
        for k in range(8):
            t = math.tau * (k + 0.5) / 8
            c.screw(x + math.sin(t) * 0.056, y + math.cos(t) * 0.056, 0.0040, turn=t)
    # The tank's drain, the strut's fitting, the drain holes at the hinge.
    for d, u, r in ((0.80, 0.30, 0.012), (0.80, 0.62, 0.012), (1.45, 0.62, 0.012)):
        x, y = on_wing(d, u)
        c.fill(circle(x, y, r * 2.1), soft=0.002, height=0.0008, shade=0.8)
        c.fill(circle(x, y, r), soft=0.002, color="#77797b", rough=0.4, metal=0.8, height=0.001)
        c.fill(circle(x, y, r * 0.45), color="#1a1b1c", shade=0.3)
        stain(c, line(x, y - 0.02, x, y - 0.30, 0.012), 0.03, 0.30, "#5f7d95")
    for d in np.arange(0.80, 5.0, 0.38):
        c.fill(circle(*on_wing(d, rear_share(d) - 0.035), 0.0035), color="#1a1b1c", shade=0.3)
    # Exhaust haze toward the root, warmer than the paint.
    x, y = c.grid()
    haze = np.exp(-(x + f.WING_TIP / 2) / 0.9) * 0.10 * np.clip((0.6 - y) / 0.25, 0, 1) * np.clip((y + 0.60) / 0.35, 0, 1)
    c.color *= 1 - haze[..., None] * np.array([0.8, 0.95, 1.2], np.float32)
    for d0, d1, u in ((0.56, 2.64, 0.685), (2.64, 5.02, 0.745)):
        stain(c, line(*on_wing(d0, u), *on_wing(d1, u), 0.012), 0.04, 0.30, "#77736a")
    weathered(c, 32)
    return c


# The wing's placards, each cut from one canvas: middle and half size.
DECALS = {"fuel": (-0.16, 0.0, 0.085, 0.085), "step": (0.05, 0.05, 0.11, 0.022), "drain": (0.05, 0.0, 0.07, 0.016),
          "tie": (0.05, -0.045, 0.055, 0.016)}


def decal_canvas():
    c = Canvas("wing-placards", 0.50, 0.25, 1536, WHITE, rough=0.34)
    x, y, _, _ = DECALS["fuel"]
    c.fill(ring(x, y, 0.055, 0.083), color=ACCENT)
    for k, word in enumerate("AVGAS 100LL · MIN. GRADE · 28.0 US GAL · 106 L · "):
        turn = k * math.tau / 49
        if word != " ":
            c.text(word, x + math.sin(turn) * 0.069, y + math.cos(turn) * 0.069, 0.0098, turn=turn, color=WHITE)
    x, y, hx, hy = DECALS["step"]
    c.fill(outlined(box(x, y, hx - 0.003, hy - 0.003, 0.004), 0.002), color=ACCENT)
    c.text("NO STEP", x, y, 0.024, color=ACCENT, stretch=1.2)
    x, y, _, _ = DECALS["drain"]
    c.text("FUEL DRAIN", x, y + 0.005, 0.0095, color="#22252a")
    c.text("DRAIN DAILY BEFORE FLIGHT", x, y - 0.008, 0.0055, color="#22252a")
    x, y, _, _ = DECALS["tie"]
    c.text("TIE DOWN HERE", x, y, 0.0095, color="#22252a")
    return c


def decal(p, canvas, name, side, d, u, up):
    """A placard on the wing, upright for who stands behind it."""
    x, y, hx, hy = DECALS[name]
    chord, turn = f.wing_chord(d), side * up
    if name == "fuel":       # A ring about its cap.
        grid = [[(r * math.cos(t), r * math.sin(t)) for r in (0.60, 0.80, 0.97, 0.99)] for t in np.linspace(0, math.tau, 41)]
    else:
        grid = [[(a, b) for b in (-1, -0.92, 0, 0.92, 1)] for a in (-1, -0.97, -0.5, 0, 0.5, 0.97, 1)]

    def off(a, b):
        """Its edge lies on the skin."""
        return 0.0001 if max(abs(a), abs(b), math.hypot(a, b) if name == "fuel" else 0) > 0.98 else 0.0008
    rows = [[WING.point(side, d + a * hx, u - b * hy / chord, up, off(a, b)) for a, b in row] for row in grid]
    spots = iter([(x + turn * a * hx, y + b * hy) for row in grid for a, b in row])
    sheet(p, "placard_" + name, rows, painted(canvas), WING.at(side, d, u, 0), lambda q: canvas.uv(*next(spots)))


# --- Wings -----------------------------------------------------------------
LIGHT_BAY = (3.02, 3.42)            # Left only: landing and taxi light.
LIGHT_OPEN = (0.034, 0.075)         # Chord shares above and below.


def roof(d, z):
    """How high the cabin's skin is, `d` metres off the centreline."""
    return f.skin(z, f.v_at_x(z, d))[1]


def wing_centre(p, side, upper, lower):
    """Over the cabin: the upper skin runs across; the underside ends where it
    dips into the roof. The fillet along the side is the fuselage's."""
    outer = KINDS["flap"][3][0] - GAP
    ds = [outer * k / 8 for k in range(9)]
    middle = [WING.at(side, d, 0.3, 0.0) for d in ds]
    back = 0.79                      # What lies aft of the canvas is plain.
    ahead, aft = FRONT + [0.6, 0.7, back], np.linspace(back, 1, 6)
    for label, us, mat, uv in (("ahead", ahead, painted(upper), wing_uv(upper)), ("aft", aft, M("white"), None)):
        sheet(p, "centre_top_" + label, [[WING.point(side, d, u, 1) for u in us] for d in ds], mat, middle, uv,
              lead=(0, 0, -1) if label == "ahead" else None)

    def inner(u):
        """How far out the underside comes clear of the roof."""
        for d in np.linspace(0, 0.5, 501):
            q = WING.point(side, d, u, -1)
            if q[1] > roof(d, q[2]) + 0.0008:
                return d
        raise AssertionError(u)
    for label, us, mat, uv in (("ahead", sorted(ahead + list(np.linspace(0.036, 0.078, 14))), painted(lower), wing_uv(lower)), ("aft", aft, M("white"), None)):
        starts = [inner(u) for u in us]
        rows = [[WING.point(side, s + (outer - s) * (k / 9), u, -1) for u, s in zip(us, starts)] for k in range(10)]
        sheet(p, "centre_low_" + label, rows, mat, WING.at(side, outer, 0.4, 0.0), uv, lead=(0, 0, -1) if label == "ahead" else None)
    cap(p, "root_rib", full_loop(WING, side, outer), M("white"), (side, 0, 0))
    edge = [[WING.point(side, d, 1, up) for up in (1, -1)] for d in ds]
    sheet(p, "centre_edge", edge, M("white"), middle)


def light_bay(p):
    """The landing and the taxi light, behind the left leading edge."""
    d0, d1 = LIGHT_BAY
    lining = paint_plain("light_bay", "#b9bcbe", 0.35, 0.6)

    def at(d, z, y):
        """`z` metres aft of the leading edge, `y` above it."""
        return np.array(WING.at(-1, d, z / f.wing_chord(d), y / f.wing_chord(d)))
    depth, ds = 0.150, np.linspace(d0, d1, 5)
    middle = [at(d, 0.07, 0) for d in ds]
    edges = {up: [WING.point(-1, d, share, up, -0.0005) for d in ds] for up, share in zip((1, -1), LIGHT_OPEN)}
    back = {up: [at(d, depth, height) for d in ds] for up, height in ((1, 0.062), (-1, -0.042))}
    for up in (1, -1):
        sheet(p, "light_wall", list(zip(edges[up], back[up])), lining, middle, hollow=True)
    sheet(p, "light_back", list(zip(back[1], back[-1])), lining, middle, hollow=True)
    for k, out in ((0, -1), (-1, 1)):
        nose = [WING.point(-1, ds[k], u, 1) for u in FRONT if u < LIGHT_OPEN[0]][::-1] + [WING.point(-1, ds[k], u, -1) for u in FRONT[1:] if u < LIGHT_OPEN[1]]
        cap(p, "light_end", [edges[1][k]] + nose + [edges[-1][k], back[-1][k], back[1][k]], lining, (out, 0, 0))
    # The lens's frame, screwed round the opening.
    rim = [WING.point(-1, d, LIGHT_OPEN[0], 1) for d in np.linspace(d0, d1, 9)]
    rim += [WING.point(-1, d1, u, 1) for u in FRONT[::-1] if 0 < u < LIGHT_OPEN[0]] + [WING.point(-1, d1, u, -1) for u in FRONT if u < LIGHT_OPEN[1]]
    rim += [WING.point(-1, d, LIGHT_OPEN[1], -1) for d in np.linspace(d1, d0, 9)]
    rim += [WING.point(-1, d0, u, -1) for u in FRONT[::-1] if 0 < u < LIGHT_OPEN[1]] + [WING.point(-1, d0, u, 1) for u in FRONT if u < LIGHT_OPEN[0]]
    p.sweep_tube("light_frame", rim + rim[:1], [0.0055] * (len(rim) + 1), M("aluminium"), sides=8, caps=False)
    for d in np.linspace(d0 + 0.03, d1 - 0.03, 6):
        for up, share in zip((1, -1), LIGHT_OPEN):
            q = WING.point(-1, d, share + 0.006, up, 0.0)
            p.sphere("light_screw", q, 0.0035, M("steel"), segs=8, rings=5)
    # Two sealed beams, the taxi light's aimed lower.
    for d, tilt in ((d0 + 0.105, -0.03), (d1 - 0.105, -0.10)):
        ahead = unit((0, tilt, -1))
        c = at(d, 0.100, 0.002)
        dish = [(0.001, 0.004), (0.012, 0.0055), (0.022, 0.009), (0.031, 0.015), (0.038, 0.023), (0.043, 0.032)]
        p.revolve("lamp_dish", dish, c, ahead, paint_plain("reflector", "#e4e6e8", 0.20, 1.0), sides=40, caps=False)
        p.ring("lamp_rim", c, ahead, 0.0425, 0.049, 0.026, 0.036, M("dark_metal"), sides=40, chamfer=0.002)
        p.sphere("lamp_bulb", c + ahead * 0.017, 0.0085, paint_plain("lamp_glass", "#f4f1e6", 0.15), segs=16, rings=10)
        p.ring("lamp_shield", c, ahead, 0.0100, 0.0112, 0.012, 0.022, M("steel"), sides=20, chamfer=0.0)
        p.cylinder("lamp_can", c - ahead * 0.030, c + ahead * 0.026, 0.026, M("dark_metal"), sides=24, r2=0.046, caps=False)


PLAIN = {}


def paint_plain(name, color, rough, metal=0.0):
    """One of this module's own plain materials, made once."""
    if name not in PLAIN:
        PLAIN[name] = material("flying_" + name, color, rough, metal)
    return PLAIN[name]


def wing(p, side, upper, lower, placards):
    letter = "l" if side < 0 else "r"
    flap, aileron = Moving("flap-" + letter), Moving("aileron-" + letter)
    mats = painted(upper), painted(lower)
    cove = paint_plain("cove", "#a9acad", 0.55)
    uv = wing_uv(upper)
    wing_centre(p, side, upper, lower)
    seam = (flap.ends[1] + aileron.ends[0]) / 2
    inner, outer = flap.ends[0] - GAP, aileron.ends[1] + GAP
    fixed(p, "flap_bay", WING, side, sorted([*np.linspace(inner, seam, 9), f.WING_BREAK]), flap, mats, uv, cove=cove)
    if side < 0:
        for label, a, b, front in (("bay_in", seam, LIGHT_BAY[0], (0, 0)), ("bay_light", *LIGHT_BAY, LIGHT_OPEN), ("bay_out", LIGHT_BAY[1], outer, (0, 0))):
            fixed(p, label, WING, side, np.linspace(a, b, max(3, round((b - a) / 0.3))), aileron, mats, uv, front, cove)
        light_bay(p)
    else:
        fixed(p, "aileron_bay", WING, side, np.linspace(seam, outer, 9), aileron, mats, uv, cove=cove)
    cap(p, "seam_rib", fixed_loop(WING, side, seam, aileron), M("white"), (-side, 0, 0))
    cap(p, "tip_rib", full_loop(WING, side, outer), M("white"), (-side, 0, 0))
    for moving in (flap, aileron):
        for d in moving.brackets:
            bracket(p, moving, d)

    ds = [outer] + WING.stations(WING.tip, 16)
    middle = [WING.at(side, d, 0.45, -WING.droop * WING.rounding(d)[2] ** 2) for d in ds]
    us = FRONT + list(np.linspace(0.5, 1, 9)[1:])
    for up, mat in zip((1, -1), mats):
        sheet(p, f"tip_{up}", [[WING.point(side, d, u, up) for u in us] for d in ds], mat, middle, uv, lead=(0, 0, -1))
    sheet(p, "tip_edge", [[WING.point(side, d, 1, up) for up in (1, -1)] for d in ds], M("navy"), middle)

    # Fuel cap: a flush lid in its ring, on its placard.
    q = WING.point(side, 1.18, 0.33, 1)
    n = unit(np.cross(WING.point(side, 1.18, 0.35, 1) - q, WING.point(side, 1.25, 0.33, 1) - q)) * side
    n = n if n[1] > 0 else -n
    decal(p, placards, "fuel", side, 1.18, 0.33, 1)
    p.lathe_closed("cap_ring", [(0.040, -0.002), (0.054, -0.002), (0.053, 0.004), (0.050, 0.006), (0.042, 0.005)], q, n, M("steel"), sides=40)
    p.revolve("cap_lid", [(0.0415, -0.001), (0.0415, 0.003), (0.038, 0.0045), (0.001, 0.0048)], q, n, M("aluminium"), sides=40)
    p.box("cap_tab", tuple(q + n * 0.007), (0.026, 0.0028, 0.006), M("steel"), bevel=0.002)

    decal(p, placards, "step", side, 0.78, 0.685, 1)

    # Underneath: the strut's fitting, the tie-down ring, the drain's words.
    decal(p, placards, "drain", side, 0.93, 0.62, -1)
    decal(p, placards, "tie", side, 2.33, 0.245, -1)
    q = WING.point(side, 2.33, 0.205, -1)
    p.cylinder("tie_shank", q + (0, 0.004, 0), q - (0, 0.020, 0), 0.0055, M("steel"), sides=12)
    turn = np.linspace(0, math.tau, 25)
    p.sweep_tube("tie_ring", [q + (0, -0.038 + math.cos(t) * 0.018, math.sin(t) * 0.018) for t in turn], [0.0042] * 25, M("steel"), sides=10, caps=False)


def wing_probes(p):
    """On the left wing: pitot tube, tank vent and stall warning inlet."""
    q = WING.point(-1, 2.80, 0.27, -1)
    fairing(p, "pitot_mast", [q + (0, 0.004, 0.02), q + (0, -0.03, 0.014), q + (0, -0.095, 0.0), q + (0, -0.128, -0.006)],
            [0.085, 0.066, 0.052, 0.046], [0.020, 0.013, 0.011, 0.011], M("white"))
    tube = q + (0, -0.128, 0)
    p.revolve("pitot", [(0.0045, 0.0), (0.0070, 0.002), (0.0105, 0.030), (0.0112, 0.060), (0.0112, 0.190), (0.008, 0.215), (0.002, 0.225)],
              tube + (0, 0, -0.165), (0, 0, 1), M("steel"), sides=20)
    p.cylinder("pitot_hole", tube + (0, 0, -0.1656), tube + (0, 0, -0.16), 0.0032, M("black"), sides=12)
    p.revolve("pitot_foot", [(0.052, 0.0), (0.052, 0.0012), (0.050, 0.002)], q + (0, 0.0005, 0.02), (0, -1, 0), M("white"), sides=32)

    q = WING.point(-1, 2.58, 0.33, -1)
    path = [q + (0, 0.004, 0), q + (0, -0.05, 0), q + (0, -0.068, -0.004), q + (0, -0.077, -0.018), q + (0, -0.078, -0.055)]
    p.sweep_tube("vent", path, [0.0065] * 5, M("aluminium"), sides=14)
    p.cylinder("vent_hole", path[-1] + (0, 0, -0.0006), path[-1] + (0, 0, 0.003), 0.0048, M("black"), sides=12)
    p.revolve("vent_foot", [(0.022, 0.0), (0.022, 0.0015), (0.020, 0.0022)], q, (0, -1, 0), M("aluminium"), sides=24)

    # The stall horn's inlet: a plate round the leading edge with a slot.
    ds = [1.671, 1.672, 1.694, 1.718, 1.740, 1.741]
    us = [(u, 1) for u in FRONT[3:0:-1]] + [(u, -1) for u in FRONT[:9]]
    sheet(p, "stall_plate", [[WING.point(-1, d, u, up, 0.0 if d in (ds[0], ds[-1]) else 0.0016) for u, up in us] for d in ds], M("aluminium"), WING.at(-1, 1.70, 0.2, 0))
    sheet(p, "stall_slot", [[WING.point(-1, d, u, -1, 0.0022) for u in np.linspace(0.006, 0.014, 5)] for d in np.linspace(1.692, 1.720, 5)],
          M("black"), WING.at(-1, 1.70, 0.2, 0))
    for d in (1.679, 1.733):
        p.sphere("stall_screw", WING.point(-1, d, FRONT[7], -1, 0.0012), 0.0024, M("steel"), segs=8, rings=5)


def strut(p, side):
    """From the fuselage's foot to the wing's front spar."""
    x, y, z = f.STRUT_FOOT
    foot = np.array([f.CX + side * x, y, z])
    top = WING.point(side, f.STRUT_TOP_D, f.STRUT_TOP_U, -1)
    top = top + unit(top - foot) * 0.09       # Into the wing, slantwise as it meets it.
    span = np.linalg.norm(top - foot)

    def swell(s, thick):
        """The cuffs at both ends, `s` metres up the strut."""
        low, high = 1 - smoothstep(s / 0.16), 1 - smoothstep((span - s) / 0.22)
        return 1 + low * (0.12 if thick else 0.06) + high * (0.65 if thick else 0.28)
    ss = [*np.linspace(0, 0.17, 7), *np.linspace(0.25, span - 0.30, 6), *np.linspace(span - 0.23, span, 9)]
    path = [foot + (top - foot) * s / span for s in ss]
    fairing(p, "strut", path, [0.130 * swell(s, False) for s in ss], [0.046 * swell(s, True) for s in ss], paint_plain("gloss", WHITE, 0.28), n=20)
    # Where the cuffs are lapped on, and the wing fitting's cover.
    for s in (0.172, span - 0.245):
        q = [foot + (top - foot) * (s + e) / span for e in (-0.004, 0.0, 0.004)]
        fairing(p, "cuff_edge", q, [0.1312 * swell(s, False)] * 3, [0.0476 * swell(s, True)] * 3, M("aluminium"), n=20)
    rows = [[WING.point(side, f.STRUT_TOP_D + math.cos(t) * r, f.STRUT_TOP_U + 0.008 + math.sin(t) * r * 0.62, -1, out) for r, out in ((0.02, 0.0024), (0.150, 0.0024), (0.153, 0.0002))]
            for t in np.linspace(0, math.tau, 41)]
    sheet(p, "strut_plate", rows, M("white"), WING.at(side, f.STRUT_TOP_D, f.STRUT_TOP_U, 0.02))


# --- Tail ------------------------------------------------------------------
DORSAL = [(2.90, 0.100), (4.055, 0.146), (4.300, 0.5345)]      # (z, y): the last on the fin's leading edge.
FIN_HORN = 0.36                                               # Ahead of it, the tip stays.
STAB_HORN = 0.30


def fin_front(y):
    """Where the fin begins, `y` high, with its fillet along the tailcone."""
    if y < DORSAL[-1][1]:
        (z0, y0), (z1, y1), (z2, y2) = DORSAL
        a, b, c = y0 - 2 * y1 + y2, 2 * (y1 - y0), y0 - y
        t = (-b + math.sqrt(max(b * b - 4 * a * c, 0))) / (2 * a)
        return (1 - t) ** 2 * z0 + 2 * t * (1 - t) * z1 + t * t * z2
    inward = FIN.rounding(y)[1]
    return f.fin_point(1, y, FIN.front * inward, 0)[2]


def fin_half(y, z):
    """Half the fin's thickness at (`y`, `z`): the section, the fillet ahead of
    it, and the flare that takes both down to the tailcone."""
    k, inward, _ = FIN.rounding(y)
    front, chord = f.fin_point(1, y, FIN.front * inward, 0)[2], fin_chord(y) * (1 - (FIN.front + FIN.back) * inward)
    u = min((z - front) / chord, 1.0)
    section = (FIN.height(u, 1) * fin_chord(y) + EDGE * u) * k if u > 0 else 0.0
    a = max(z - fin_front(y), 0.0)
    fade = 1 - smoothstep((y - 0.42) / 0.12)
    ridge = (0.012 * math.sqrt(1 - (1 - min(a / 0.03, 1)) ** 2) + 0.014 * min(a / 0.6, 1)) * fade
    flare = 0.050 * math.exp(-(y - DORSAL[0][1]) / 0.035) * min(a / 0.30, 1) ** 0.6 * (1 - 0.9 * smoothstep((z - 4.4) / 0.6))
    return (section ** 3 + ridge ** 3) ** (1 / 3) + flare


def fin_skin(side, y, z):
    x = fin_half(y, z)
    down = (roof(min(x, 0.09), z) - 0.003 - DORSAL[0][1]) * math.exp(-(y - DORSAL[0][1]) / 0.10)
    return np.array([f.CX + side * x, y + down, z])


def fin_place(z, y):
    return z - 4.13, y - 0.73


def livery(c, place):
    """The fin's and the rudder's paint, one sweep over both: navy up the tail
    behind a white gap and the pinstripe. `place` puts (z, y) on the canvas."""
    ys = np.linspace(-0.1, 1.5, 40)

    def edge(y, off):
        return place(4.36 + 0.42 * max(y, 0) + 0.34 * max(y, 0) ** 2 + off, y)
    c.fill(polygon([edge(y, 0.0) for y in ys] + [place(6.2, 1.5), place(6.2, -0.1)]), color=NAVY, rough=0.27)
    c.fill(polygon([edge(y, -0.052) for y in ys] + [edge(y, -0.026) for y in ys[::-1]]), color=ACCENT, rough=0.27)


def fin_canvas():
    c = Canvas("fin", 2.56, 1.28, 800, WHITE, rough=0.30)
    livery(c, fin_place)

    def at(y, u):
        return fin_place(f.fin_point(1, y, u, 0)[2], y)
    for u, pitch in ((0.10, 0.03), (0.33, 0.026), (0.585, 0.026)):
        row = [at(0.17, u), at(1.27, u)]
        sag(c, row, 0.0003)
        rivets(c, row, pitch, r=0.0032)
    for y in (0.34, 0.62, 0.90, 1.14):
        row = [at(y, 0.05), at(y, 0.59)]
        sag(c, row, 0.0003)
        rivets(c, row, 0.03, r=0.0032)
    lap(c, [at(0.18, 0.315), at(1.27, 0.315)])
    lap(c, [at(1.279, 0.0), at(1.279, 0.62)], dirt=0.1)
    for k in range(9):
        c.screw(*at(1.266, 0.05 + k * 0.063), 0.0036)
    # The fillet's edge, screwed to the tailcone.
    for z in np.arange(3.30, 4.02, 0.085):
        c.screw(*fin_place(z, 0.112), 0.0040)
    weathered(c, 33)
    return c


def fin(p, canvas):
    rudder = Moving("rudder")
    base, foot = DORSAL[0][1], rudder.ends[0] - GAP
    cove = paint_plain("cove", "#a9acad", 0.55)

    def uv(q):
        return canvas.uv(*fin_place(q[2], q[1]))

    def rows(ys, end, side, count=46):
        return [[fin_skin(side, y, fin_front(y) + (end(y) - fin_front(y)) * (k / count) ** 1.7) for k in range(count + 1)] for y in ys]
    low = [base + (foot - base) * (k / 9) ** 1.5 for k in range(10)]
    ys = [foot + (rudder.ends[1] - foot) * (k / 26) for k in range(27)]

    def tail(y):
        return f.fin_point(1, y, 1, 0)[2]

    def heel(y):
        """Under the rudder the fin runs out aft in a slope."""
        return tail(y) + (foot - y) * 3.2

    def hinge_lip(y):
        return f.fin_point(1, y, rudder.lip(y, 1), 0)[2]
    for side in (1, -1):
        sheet(p, "fin_foot", rows(low, heel, side), painted(canvas), (f.CX, 0.1, 4.0), uv, lead=(0, 0.3, -1))
        sheet(p, "fin_side", rows(ys, hinge_lip, side), painted(canvas), (f.CX, 0.7, 4.6), uv, lead=(0, 0.5, -1))
    sheet(p, "fin_foot_edge", [[fin_skin(side, y, heel(y)) for side in (1, -1)] for y in low], M("navy"), (f.CX, 0.1, 4.0))
    top = rows([foot], tail, 1)[0]
    cap(p, "fin_shelf", top + [q * (-1, 1, 1) + (2 * f.CX, 0, 0) for q in top[:0:-1]], M("navy"), (0, 1, 0))
    walls = [rudder.cove(y) for y in ys]
    hinge = [rudder.frame(y)[0] for y in ys]
    for columns, mat in ((slice(0, 2), M("white")), (slice(1, 3), cove), (slice(2, -2), cove), (slice(-3, -1), cove), (slice(-2, None), M("white"))):
        sheet(p, "fin_cove", [w[columns] for w in walls], mat, hinge, hollow=True)
    for y in rudder.brackets:
        bracket(p, rudder, y)
    fixed_tip(p, FIN, 1, rudder, FIN_HORN, painted(canvas), uv, (0, 1, 0))


def fixed_tip(p, foil, side, moving, horn, mat, uv, out):
    """The part of a rounded tip ahead of the surface's horn."""
    ds = foil.stations(foil.tip, 10)
    end = horn - 0.045
    us = [u for u in FRONT if u < end] + [end]
    middle = [foil.at(side, d, 0.25, 0) for d in ds]
    for up in (1, -1):
        sheet(p, "fixed_tip", [[foil.point(side, d, u, up) for u in us] for d in ds], mat, middle, uv, lead=(0, 0, -1))
    sheet(p, "fixed_tip_back", [[foil.point(side, d, end, up) for up in (1, -1)] for d in ds], M("white"), middle)
    cap(p, "tip_shelf", fixed_loop(foil, side, foil.tip - 0.0004, moving), M("white"), out)


def stab_place(d, z):
    return d - 0.86, 0.40 - (z - 4.16)


def stab_canvas():
    c = Canvas("tailplane", 1.76, 0.88, 509, WHITE, rough=0.30)

    def at(d, u):
        return stab_place(d, f.stab_point(1, d, u, 0)[2])
    for u in (0.10, 0.34, 0.565):
        row = [at(0.06, u), at(1.585, u)]
        sag(c, row, 0.0003)
        rivets(c, row, 0.028, r=0.0036)
    for d in (0.14, 0.42, 0.72, 1.02, 1.30, 1.56):
        row = [at(d, 0.05), at(d, 0.57)]
        sag(c, row, 0.0003)
        rivets(c, row, 0.03, r=0.0036)
    lap(c, [at(0.02, 0.325), at(1.59, 0.325)])
    lap(c, [at(1.594, 0.0), at(1.594, 0.6)], dirt=0.1)
    for d, width, color in ((1.680, 0.14, NAVY), (1.596, 0.012, ACCENT)):
        c.fill(line(*stab_place(d, 4.0), *stab_place(d, 5.2), width), color=color, rough=0.27)
    weathered(c, 34)
    return c


def tailplane(p, canvas):
    cove = paint_plain("cove", "#a9acad", 0.55)

    def uv(q):
        return canvas.uv(*stab_place(abs(q[0] - f.CX), q[2]))
    for side, letter in ((1, "r"), (-1, "l")):
        elevator = Moving("elevator-" + letter)
        ds = np.linspace(0.0, elevator.ends[1], 9)
        fixed(p, "stab", STAB, side, ds, elevator, (painted(canvas),) * 2, uv, cove=cove)
        fixed_tip(p, STAB, side, elevator, STAB_HORN, painted(canvas), uv, (side, 0, 0))
        for d in elevator.brackets:
            bracket(p, elevator, d)
    a, b = (Moving("elevator-" + s).frame(0.104)[0] for s in "lr")
    p.cylinder("torque_tube", a, b, 0.016, M("aluminium"), sides=20)
    p.box("bell_crank", tuple((a + b) / 2), (0.006, 0.034, 0.014), M("steel"), bevel=0.003)


def tail_fittings(p):
    """Beacon, whiskers and the tail light's housing."""
    top = np.array(f.fin_point(1, f.FIN_TOP, 0.255, 0))
    p.revolve("beacon_base", [(0.034, -0.030), (0.034, 0.004), (0.031, 0.007), (0.001, 0.007)], top, (0, 1, 0), M("white"), sides=32)
    red = paint_plain("beacon", "#c01712", 0.16)
    p.revolve("beacon", [(0.0275, 0.0065), (0.0285, 0.010), (0.0285, 0.040), (0.0265, 0.050), (0.020, 0.058), (0.010, 0.0625), (0.001, 0.0635)],
              top, (0, 1, 0), red, sides=40, radial_fn=lambda k, t: 1 + 0.012 * math.cos(20 * t) * (1 if k < 4 else 0))
    p.ring("beacon_band", top, (0, 1, 0), 0.0275, 0.0305, 0.007, 0.012, M("steel"), sides=32)
    for side in (1, -1):
        root = np.array(f.fin_point(1, 1.245, 0.30, 0)) + (side * 0.012, 0, 0)
        p.revolve("whisker_boss", [(0.016, 0.0), (0.016, 0.010), (0.011, 0.018), (0.005, 0.030)], root, unit((side, 0.12, 0.55)), M("plastic_black"), sides=16)
        tip = root + unit((side, 0.12, 0.75)) * 0.56
        p.sweep_tube("whisker", [root, (root + tip) / 2, tip], [0.0032, 0.0026, 0.0020], M("steel"), sides=8)
        p.sphere("whisker_end", tip, 0.0042, M("plastic_black"), segs=10, rings=6)
    lamp = np.array(TAIL_LAMP)
    p.revolve("tail_light_housing", [(0.030, -0.040), (0.0285, -0.010), (0.0255, -0.001), (0.0225, 0.0)], lamp, (0, 0, 1), M("navy"), sides=32)


# --- Control surfaces ------------------------------------------------------
# Each kind's canvas: its size in metres and texels a metre; upper side in the
# upper half, lower in the lower (the rudder's both alike, on all of it).
SURFACE_CANVAS = {"flap": (2.16, 1.08, 474), "aileron": (2.44, 1.22, 419), "elevator": (2.32, 1.16, 441), "rudder": (1.36, 0.68, 752)}
BEAD = 0.074            # From one stiffening bead to the next.
TAB = (0.30, 0.98, 0.84)      # The trim tab, on the right elevator: span and chord share.


def surface_place(moving, q, up):
    """Where a point of the surface lies on its canvas."""
    width, height, _ = SURFACE_CANVAS[moving.kind]
    if moving.kind == "rudder":
        return q[1] - 0.735 - 0.02, height / 2 - 0.02 - (q[2] - f.fin_point(1, q[1], 0.33, 0)[2])
    d = abs(q[0] - f.CX)
    middle = 0.5 * (moving.ends[0] + (moving.foil.end if moving.kind == "elevator" else moving.ends[1]))
    front = {"flap": 0.84, "aileron": 0.765, "elevator": 4.53}[moving.kind]
    return moving.side * up * (d - middle), (height / 2 if up > 0 else 0.0) - 0.012 - (q[2] - front)


def surface_canvas(moving):
    kind = moving.kind
    c = Canvas(moving.name, *SURFACE_CANVAS[kind][:2], SURFACE_CANVAS[kind][2], WHITE, rough=0.31)
    x, y = c.grid()
    sides = (1,) if kind == "rudder" else (1, -1)
    foil, (d0, d1) = moving.foil, moving.ends

    def at(d, u, up):
        return surface_place(moving, np.array(foil.at(moving.side, d, u, 0)), up)
    if kind == "rudder":
        ys = x + 0.755
        zs = SURFACE_CANVAS[kind][1] / 2 - 0.02 - y + f.fin_point(1, 0, 0.33, 0)[2] + ys * (f.fin_point(1, 1, 0.33, 0)[2] - f.fin_point(1, 0, 0.33, 0)[2])
        rudder_paint(c, ys, zs)
    # The beads run chordwise, pressed out of the skin.
    count = round((d1 - d0) / BEAD)
    pitch = (d1 - d0) / count
    for up in sides:
        for k in range(count):
            d = d0 + pitch * (k + 0.5)
            a, b = at(d, moving.share + 0.055 / foil.chord(d) + (0.05 / foil.chord(d) if kind == "flap" and up > 0 else 0), up), at(d, 1 - 0.030 / foil.chord(d), up)
            if kind == "elevator" and moving.side > 0 and TAB[0] - 0.01 < d < TAB[1] + 0.01:
                b = at(d, TAB[2] - 0.022, up)
            if kind == "elevator" and d < 0.24:
                b = at(d, 0.88, up)
            c.fill(line(*a, *b, 0.005, square=False), soft=0.024, height=0.0038)
            c.fill(line(*a, *b, 0.030, square=False), soft=0.014, shade=0.90)
        if kind != "flap" or up < 0:
            rivets(c, [at(d, moving.share + 0.030 / foil.chord(d0), up) for d in (d0 + 0.01, d1 - 0.01)], 0.028, r=0.0036)
        rivets(c, [at(d, 1 - 0.014 / foil.chord(d), up) for d in (d0 + (0.11 if kind == "elevator" else 0.01), d1 - 0.01)], 0.036, r=0.0034)
        for d in (d0 + 0.014, d1 - 0.014):
            rivets(c, [at(d, moving.share + 0.03, up), at(d, 0.95 if d > d0 + 0.02 or kind != "elevator" else 0.7, up)], 0.03, r=0.0034)
        a, b = at(d0, moving.share + 0.01, up), at(d1, moving.share + 0.01, up)
        stain(c, line(*a, *b, 0.02), 0.05, 0.22, "#77736a")
    if kind == "flap":
        for d in (1.05, 2.05):
            spot = at(d, 0.93, 1)
            c.fill(box(*spot, 0.125, 0.026, 0.004), color=WHITE)
            c.text("NO STEP", *spot, 0.030, color=ACCENT, stretch=1.25)
    if kind == "elevator":
        for up in sides:
            for d, width, color in ((1.680, 0.14, NAVY), (1.596, 0.012, ACCENT)):
                q = at(d, 0.5, up)
                half = SURFACE_CANVAS[kind][1] / 4
                c.fill(box(q[0], half if up > 0 else -half, width / 2, half), color=color, rough=0.27)
    weathered(c, 40 + len(kind), 0.07)
    return c


def rudder_paint(c, ys, zs):
    """`livery` on the rudder's canvas, whose rows follow the swept hinge."""
    edge = 4.36 + 0.42 * ys + 0.34 * ys ** 2
    for low, high, color in ((0.0, 9.0, NAVY), (-0.052, -0.026, ACCENT)):
        off = zs - edge
        share = np.clip(0.5 + np.minimum(off - low, high - off) / c.texel, 0, 1)
        c.apply(slice(None), slice(None), share.astype(np.float32), color=color, rough=0.27)


def spans(d0, d1, holes, half):
    """What is left of a length with pieces cut out of it."""
    marks = [d0] + [e for h in holes for e in (h - half, h + half)] + [d1]
    return list(zip(marks[::2], marks[1::2]))


def control(name):
    """A control surface: beaded skins on a round nose, slotted for its hinge
    brackets, with end caps and its own fittings."""
    moving = Moving(name)
    p = Part(name, moving.pivot, moving.axis)
    canvas = surface_canvas(moving)
    side, foil, (d0, d1) = moving.side, moving.foil, moving.ends
    white, kind = M("white"), moving.kind
    out = np.array([0, 1.0, 0]) if kind == "rudder" else np.array([side, 0, 0])
    pieces = [(d0, d1, 1.0)]
    if name == "elevator-r":
        pieces = [(d0, TAB[0], 1.0), (*TAB[:2], TAB[2]), (TAB[1], d1, 1.0)]

    def us(d, up, end):
        start = moving.tangent(d, up)[0]
        return [start + (end - start) * k / 10 for k in range(11)]

    def loop(d, end):
        return [moving.skin(d, u, 1) for u in us(d, 1, end)[::-1]] + moving.nose(d)[1:-1] + [moving.skin(d, u, -1) for u in us(d, -1, end)]
    for a, b, end in pieces:
        ds = sorted(set(np.linspace(a, b, max(3, round((b - a) / 0.16)))) | ({f.WING_BREAK} if a < f.WING_BREAK < b else set()))
        middle = [foil.at(side, d, moving.share + 0.12, 0) for d in ds]
        for up in (1, -1):
            sheet(p, "skin", [[moving.skin(d, u, up) for u in us(d, up, end)] for d in ds], painted(canvas), middle,
                  lambda q, up=up: canvas.uv(*surface_place(moving, q, up)))
        edge = M("navy") if kind == "rudder" else white if end == 1.0 else paint_plain("cove", "#a9acad", 0.55)
        sheet(p, "edge", [[moving.skin(d, end, up) for up in (1, -1)] for d in ds], edge, middle)
    cap(p, "end_in", loop(d0, 1.0), white, -out)
    horned = kind in ("elevator", "rudder")
    if not horned:
        cap(p, "end_out", loop(d1, 1.0), white, out)

    for a, b in spans(d0, d1, moving.brackets, SLOT / 2):
        ds = np.linspace(a, b, max(3, round((b - a) / 0.3)))
        cover = dict(mat=painted(canvas), uv=lambda q: canvas.uv(*surface_place(moving, q, 1))) if kind == "rudder" else dict(mat=white)
        sheet(p, "nose", [moving.nose(d) for d in ds], inside=[moving.place(d, 0.02, 0) for d in ds], **cover)
        for d, way in ((a, -1), (b, 1)):
            if d not in (d0, d1):
                cap(p, "slot_side", moving.nose(d) + [moving.place(d, 0.016, 0)], white, way * out)
    for d in moving.brackets:
        ds = (d - SLOT / 2, d + SLOT / 2)
        rows = [[moving.nose(e)[0], moving.place(e, 0.016, 0), moving.nose(e)[-1]] for e in ds]
        sheet(p, "slot_back", rows, paint_plain("cove", "#a9acad", 0.55), [moving.place(e, -0.05, 0) for e in ds], hollow=True)

    if horned:
        horn(p, moving, canvas, {"elevator": STAB_HORN, "rudder": FIN_HORN}[kind], out)
    if name == "elevator-r":
        trim_tab(p, moving, canvas)
    if kind == "aileron":
        # The mass balance: lead under the nose, between the brackets.
        for a, b in spans(d0 + 0.05, d1 - 0.05, moving.brackets, 0.05):
            strip = [moving.nose(d, out=0.0022)[8:11] for d in np.linspace(a, b, 5)]
            sheet(p, "balance", strip, M("dark_metal"), moving.place((a + b) / 2, 0, 0))
    if kind != "flap":
        wicks = {"aileron": (3.9, 4.35, 4.8), "elevator": (1.22, 1.45, 1.66), "rudder": (0.60, 0.92, 1.22)}[kind]
        for d in wicks:
            q = (foil.point(side, d, 1, 1) + foil.point(side, d, 1, -1)) / 2
            aft = unit((0, 0.25 if kind == "rudder" else 0, 1.0))
            p.cylinder("wick_base", q - aft * 0.018, q + aft * 0.012, 0.0036, M("aluminium"), sides=8)
            p.cylinder("wick", q + aft * 0.010, q + aft * 0.115, 0.0021, M("plastic_black"), sides=6, r2=0.0014)
    if kind == "flap":
        # The push rod's fitting under the inner end.
        q = moving.skin(1.60, moving.share + 0.09, -1)
        p.box("flap_horn", tuple(q + (0, -0.010, 0)), (0.004, 0.016, 0.026), M("aluminium"), bevel=0.003)
        p.cylinder("flap_bolt", q + (-0.010, -0.016, 0), q + (0.010, -0.016, 0), 0.0045, M("steel"), sides=12)
    return p


def horn(p, moving, canvas, start, out):
    """The balance horn: the tip's part of the surface, reaching ahead of the
    hinge to `start`."""
    foil, side = moving.foil, moving.side
    ds = foil.stations(foil.tip, 10)
    us = list(np.linspace(start, 1, 15))
    middle = [foil.at(side, d, 0.6, 0) for d in ds]
    paint = painted(canvas)
    for up in (1, -1):
        sheet(p, "horn", [[foil.point(side, d, u, up) for u in us] for d in ds], paint, middle,
              lambda q, up=up: canvas.uv(*surface_place(moving, q, up)))
    trim = M("white" if moving.kind == "rudder" else "navy")
    sheet(p, "horn_edge", [[foil.point(side, d, 1, up) for up in (1, -1)] for d in ds], trim, middle)

    def nose(d):
        top, low = foil.point(side, d, start, 1), foil.point(side, d, start, -1)
        half = np.linalg.norm(top - low) / 2
        return [(top + low) / 2 + (top - low) / 2 * math.sin(a) - np.array([0, 0, 0.7 * half * math.cos(a)]) for a in np.linspace(math.pi / 2, -math.pi / 2, 9)]
    sheet(p, "horn_nose", [nose(d) for d in ds], trim, middle)
    top = [foil.point(side, foil.tip, u, 1) for u in us[::-1]]
    cap(p, "horn_side", top + nose(foil.tip)[1:-1] + [foil.point(side, foil.tip, u, -1) for u in us], M("white"), -out)


def trim_tab(p, moving, canvas):
    d0, d1, share = TAB
    d0, d1, share = d0 + 0.004, d1 - 0.004, share + 0.006
    ds, us = np.linspace(d0, d1, 4), np.linspace(share + 0.004, 1, 5)
    middle = [STAB.at(1, d, 0.92, 0) for d in ds]
    for up in (1, -1):
        sheet(p, "tab", [[STAB.point(1, d, u, up) for u in us] for d in ds], painted(canvas), middle,
              lambda q, up=up: canvas.uv(*surface_place(moving, q, up)))
    sheet(p, "tab_edge", [[STAB.point(1, d, 1, up) for up in (1, -1)] for d in ds], M("white"), middle)

    def nose(d):
        top, low = (STAB.point(1, d, us[0], up) for up in (1, -1))
        return [(top + low) / 2 + (top - low) / 2 * math.sin(a) - np.array([0, 0, math.cos(a) * 0.004]) for a in np.linspace(math.pi / 2, -math.pi / 2, 7)]
    sheet(p, "tab_nose", [nose(d) for d in ds], M("white"), middle)
    for d, way in ((d0, -1), (d1, 1)):
        cap(p, "tab_end", [STAB.point(1, d, u, 1) for u in us[::-1]] + nose(d)[1:-1] + [STAB.point(1, d, u, -1) for u in us], M("white"), (way, 0, 0))
        cap(p, "tab_bay", [STAB.point(1, d + way * 0.004, u, 1) for u in np.linspace(1, TAB[2], 5)] + [STAB.point(1, d + way * 0.004, u, -1) for u in np.linspace(TAB[2], 1, 5)], M("white"), (-way, 0, 0))
    # Its horn and push rod, below.
    q = STAB.point(1, 0.42, share + 0.02, -1)
    p.box("tab_horn", tuple(q + (0, -0.014, 0)), (0.0025, 0.019, 0.010), M("steel"), bevel=0.002)
    p.cylinder("tab_rod", q + (0.006, -0.026, 0), STAB.point(1, 0.426, 0.68, -1) + (0, -0.004, 0), 0.0032, M("steel"), sides=10)
    p.cylinder("tab_bolt", q + (-0.005, -0.026, 0), q + (0.011, -0.026, 0), 0.0038, M("steel"), sides=10)


# --- Landing gear ----------------------------------------------------------
class Pant:
    """A wheel's fairing: a drop `length` long about the axle `wheel`."""

    def __init__(self, wheel, radius, length, half, high, low, tyre):
        self.x, self.y, self.z = wheel
        self.radius, self.length, self.half, self.high, self.low, self.tyre = radius, length, half, high, low, tyre
        self.front = self.z - 0.42 * length

    def size(self, q):
        """At `q` (0 the nose, 1 the tail): z, half width, top, bottom."""
        t = q * q
        if t < 0.36:
            w = math.sqrt(1 - (1 - t / 0.36) ** 2)
            h = w
        else:
            s = (t - 0.36) / 0.64
            w, h = 1 - 0.95 * s ** 1.8, 1 - 0.90 * s ** 2.0
        middle = 0.35 * (self.high - self.low) * 0.5 + 0.05 * max(t - 0.36, 0)
        return self.front + t * self.length, self.half * w, middle + (self.high - middle) * h, middle - (self.low + middle) * h

    def at(self, q, v):
        """`v`: 0 the bottom's middle, +-1 the top's."""
        z, w, top, bottom = self.size(q)
        s, c = math.sin(v * math.pi), math.cos(v * math.pi)
        power = 2 / 2.35
        return (self.x + w * math.copysign(abs(s) ** power, s),
                self.y + (top + bottom) / 2 - (top - bottom) / 2 * math.copysign(abs(c) ** power, c), z)

    def spot(self, z, x):
        """(q, v) of the bottom's point at `z`, `x` off the middle."""
        q = ((z - self.front) / self.length) ** 0.5
        w = self.size(q)[1]
        return q, math.copysign(math.asin(min(abs(x) / w, 1) ** (2.35 / 2)) / math.pi, x)

    def build(self, p, canvas):
        reach = math.sqrt(self.radius ** 2 - (self.low - 0.004) ** 2) + 0.016
        side = self.tyre + 0.014
        opening = f.dense(f.rounded([(self.z - reach, -side), (self.z + reach, -side), (self.z + reach, side), (self.z - reach, side)], 0.03), 0.02)
        hole = [self.spot(z, x) for z, x in opening]
        n = 24
        outline = [(0.012 + 0.988 * k / 40, -1.0) for k in range(41)] + [(1.0, -1 + 2 * k / n) for k in range(1, n)]
        outline += [(1.0 - 0.988 * k / 40, 1.0) for k in range(41)] + [(0.012, 1 - 2 * k / n) for k in range(1, n)]
        p.surface("pant", outline, [hole], self.at, painted(canvas), (0.032, 0.05), uv=lambda q, v: canvas.uv((q - 0.5) * 1.0, (abs(v) - 0.5) * 0.5), thickness=0.0022)
        for q, out in ((0.0121, -1), (0.9998, 1)):
            cap(p, "pant_end", [self.at(q, v) for v in np.linspace(-1, 1, 25)[:-1]], M("white"), (0, 0, out))
        rim = [np.array(self.at(*h)) for h in hole]
        p.sweep_tube("scraper", rim + rim[:1], [0.0032] * (len(rim) + 1), M("rubber"), sides=8, caps=False)


def pant_canvas():
    """Unrolled: nose to tail across, belly to crown upward."""
    c = Canvas("wheel-fairing", 1.0, 0.5, 768, WHITE, rough=0.30)
    xs = np.linspace(-0.40, 0.5, 40)
    for base, wide, color in ((0.0, 0.026, NAVY), (-0.013, 0.006, ACCENT)):
        c.fill(polygon([(x, 0.03 + 0.05 * x + base) for x in xs] + [(x, 0.03 + 0.05 * x + base + wide * (x + 0.40) / 0.9) for x in xs[::-1]]), color=color, rough=0.27)
    for y in np.linspace(-0.22, 0.22, 14):
        c.screw(0.265, y, 0.0036)
    c.fill(line(0.25, -0.25, 0.25, 0.25, 0.002), soft=0.001, color="#8f9192", shade=0.5, height=-0.0005)
    x, y = c.grid()
    dirt = np.clip((-y - 0.10) / 0.15, 0, 1) * np.clip(0.4 + noise(1024, 3, 60, 51)[:c.h, :c.w] * 0.8, 0, 1) * 0.55
    c.apply(slice(None), slice(None), dirt.astype(np.float32), color="#7b756a", rough=0.75)
    weathered(c, 35, 0.06)
    return c


def wheel(p, centre, radius, half, inboard):
    """A tyre on its rim, flat where it stands. `inboard`: the brake's side."""
    c, bead = np.array(centre), radius * 0.56
    groove = 0.0045
    profile = [(bead, -0.62), (bead * 1.06, -0.78), (radius * 0.72, -0.98), (radius * 0.84, -0.99), (radius * 0.935, -0.86), (radius * 0.975, -0.66)]
    for a in (-0.42, 0.0, 0.42):
        profile += [(radius * 0.995, a - 0.10), (radius * 0.995 - groove, a - 0.06), (radius * 0.995 - groove, a + 0.06), (radius * 0.995, a + 0.10)]
    profile += [(r, -h) for r, h in profile[5::-1]]
    sides, rows, middles = 72, [], []
    for i in range(sides + 1):
        t = math.tau * i / sides
        row = []
        for r, h in profile:
            y, z = math.cos(t) * r, math.sin(t) * r
            sunk = max(f.GROUND_Y - (c[1] + y), 0.0)
            near = max(0.0, (-math.cos(t) - 0.8) / 0.2)
            row.append(c + (h * half * (1 + 0.05 * near), y + sunk, z))
        rows.append(row)
        middles.append(c + (0, math.cos(t) * radius * 0.78, math.sin(t) * radius * 0.78))
    sheet(p, "tyre", rows, M("tyre"), middles)
    for s in (1, -1):
        rim = [(0.024, 0.55), (0.030, 0.58), (0.034, 0.36), (bead * 0.62, 0.30), (bead * 0.80, 0.38), (bead * 0.90, 0.60), (bead * 1.02, 0.70), (bead * 1.04, 0.66), (bead * 0.95, 0.52), (bead * 0.93, 0.0)]
        p.revolve("rim", [(r, h * half) for r, h in rim], c, (s, 0, 0), M("aluminium"), sides=40, caps=False)
        p.revolve("hub_cap", [(0.022, 0.0), (0.022, 0.60 * half), (0.018, 0.68 * half), (0.001, 0.70 * half)], c, (s, 0, 0), M("steel"), sides=24)
        for k in range(6):
            a = math.tau * k / 6
            q = c + (s * 0.33 * half, math.cos(a) * bead * 0.70, math.sin(a) * bead * 0.70)
            p.cylinder("wheel_bolt", q, q + (s * 0.008, 0, 0), 0.006, M("steel"), sides=6)
    if inboard:
        p.ring("brake_disc", c + (inboard * half * 0.90, 0, 0), (inboard, 0, 0), 0.045, bead * 0.92, 0.0, 0.007, M("steel"), sides=40)
        p.box("caliper", tuple(c + (inboard * (half * 0.9 + 0.008), -0.006, bead * 0.72)), (0.021, 0.040, 0.026), M("dark_metal"), bevel=0.005)


def main_gear(p, side, canvas):
    d, y, z = f.MAIN_WHEEL
    centre = np.array([f.CX + side * d, y, z])
    wheel(p, centre, f.MAIN_WHEEL_R, 0.076, -side)
    Pant(centre, f.MAIN_WHEEL_R, 1.00, 0.122, 0.232, 0.128, 0.076).build(p, canvas)
    # The spring leg in its fairing, bowed as it carries the weight.
    a, b, c = np.array([0.36, -0.800, 0.455]), np.array([0.80, -0.905, 0.475]), np.array([1.165, -1.105, 0.495])
    ts = np.linspace(0, 1, 15)
    path = [(1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c for t in ts]
    path = [np.array([f.CX + side * q[0], q[1], q[2]]) for q in path]
    chords = [0.150 - 0.052 * t + 0.05 * (1 - smoothstep(t / 0.25)) for t in ts]
    fairing(p, "leg", path, chords, [0.046 - 0.012 * t + 0.02 * (1 - smoothstep(t / 0.25)) for t in ts], paint_plain("gloss", WHITE, 0.28), n=16)
    fairing(p, "leg_boot", path[-3:], [0.135, 0.150, 0.175], [0.052, 0.060, 0.072], M("white"), n=16)
    # The brake's hose along the leg, and the step to climb in by.
    hose = [q + (0, -0.026 + 0.006 * t, 0.030) for q, t in zip(path, ts)]
    p.sweep_tube("brake_hose", hose, [0.0045] * len(hose), M("rubber"), sides=8)
    q = path[5]
    p.box("step_arm", tuple(q + (0, 0.020, 0.010)), (0.012, 0.022, 0.030), M("white"), bevel=0.004)
    p.box("step", tuple(q + (side * 0.006, 0.044, 0.006)), (0.052, 0.0065, 0.066), M("white"), bevel=0.004)
    p.box("step_grip", tuple(q + (side * 0.006, 0.0512, 0.006)), (0.045, 0.0012, 0.058), M("rubber"), bevel=0.0005)


def nose_gear(p, canvas):
    x, y, z = f.NOSE_WHEEL
    axle = np.array([f.CX + x, y, z])
    wheel(p, axle, f.NOSE_WHEEL_R, 0.064, 0)
    Pant(axle, f.NOSE_WHEEL_R, 0.92, 0.106, 0.215, 0.112, 0.064).build(p, canvas)
    # The fork's arms are in the pant; its crown and the leg stand out of it.
    top = np.array([f.CX, -0.700, -1.555])
    crown = axle + (0, 0.215, 0.004)
    run = unit(top - crown)
    for s in (1, -1):
        p.sweep_tube("fork", [axle + (s * 0.080, 0, 0), axle + (s * 0.078, 0.10, 0), axle + (s * 0.042, 0.168, 0.002), crown], [(0.010, 0.020)] * 4, M("white"), sides=12)
    p.cylinder("fork_axle", axle - (0.095, 0, 0), axle + (0.095, 0, 0), 0.012, M("steel"), sides=16)
    p.revolve("fork_crown", [(0.036, -0.030), (0.038, 0.0), (0.038, 0.034), (0.033, 0.042), (0.024, 0.043)], crown, run, M("white"), sides=32)
    p.cylinder("piston", crown, crown + run * 0.170, 0.0215, M("chrome"), sides=32)
    barrel = crown + run * 0.125
    p.revolve("barrel", [(0.0225, 0.0), (0.033, 0.0), (0.034, 0.004), (0.034, 0.030), (0.0305, 0.034), (0.0305, 0.30)], barrel, run, M("white"), sides=32)
    p.ring("wiper", barrel, run, 0.0216, 0.027, -0.004, 0.001, M("rubber"), sides=32)
    # Torque links behind, folded between crown and barrel.
    aft = unit(np.cross((1, 0, 0), run))
    aft = aft if aft[2] > 0 else -aft
    low, high = crown + run * 0.012 + aft * 0.036, barrel + run * 0.018 + aft * 0.032
    knee = (low + high) / 2 + aft * 0.072
    for q in (low, high):
        for s in (1, -1):
            loop = [q + run * 0.011, q - run * 0.011, knee - run * 0.007, knee + run * 0.007]
            loop = [v + np.array([s * (0.020 if i < 2 else 0.009), 0, 0]) for i, v in enumerate(loop)]
            plate(p, "torque_link", loop, (0.006, 0, 0), M("aluminium"), bevel=0.0015)
        p.cylinder("link_pin", q - (0.030, 0, 0), q + (0.030, 0, 0), 0.0065, M("steel"), sides=14)
    p.cylinder("knee_pin", knee - (0.018, 0, 0), knee + (0.018, 0, 0), 0.0060, M("steel"), sides=14)
    # The shimmy damper across the barrel, and the rods that steer.
    q = barrel + run * 0.052 - aft * 0.052
    p.cylinder("damper", q - (0.058, 0, 0), q + (0.040, 0, 0), 0.0145, M("dark_metal"), sides=20)
    p.cylinder("damper_rod", q + (0.035, 0, 0), q + (0.082, 0, 0), 0.0045, M("chrome"), sides=12)
    p.box("damper_lug", tuple(barrel + run * 0.052 - aft * 0.034), (0.012, 0.014, 0.012), M("aluminium"), bevel=0.003)
    for s in (1, -1):
        a = barrel + run * 0.045 + np.array([s * 0.050, 0, 0.004])
        p.box("steer_arm", tuple(a - (s * 0.012, 0, 0)), (0.022, 0.006, 0.012), M("aluminium"), bevel=0.003)
        p.cylinder("steer_rod", a, a + (s * 0.020, 0.100, 0.230), 0.0065, M("steel"), sides=12)


# --- Position lights -------------------------------------------------------
TAIL_LAMP = (f.CX, 0.060, 5.352)


def tip_lamp(side):
    """The nav light's middle: on the tip's edge, near its front."""
    d = 5.440
    return (WING.point(side, d, 0.012, 1) + WING.point(side, d, 0.012, -1)) / 2 - tip_way(side) * 0.008


def tip_way(side):
    """Where that light looks: ahead and out."""
    return unit((side * 0.62, 0.0, -0.78))


def tip_lights(p, side):
    """The nav light's housing, and the strobe beside it."""
    q, way = tip_lamp(side), tip_way(side)
    p.revolve("nav_housing", [(0.010, -0.045), (0.020, -0.030), (0.0255, -0.010), (0.0262, 0.0), (0.0225, 0.0012)], q, way, M("aluminium"), sides=32)
    s = (WING.point(side, 5.4995, 0.22, 1) + WING.point(side, 5.4995, 0.22, -1)) / 2
    p.revolve("strobe_base", [(0.018, -0.020), (0.020, -0.003), (0.017, 0.001)], s, (side, 0, 0), M("aluminium"), sides=24)
    p.sphere("strobe", s, 0.0155, paint_plain("strobe", "#f2f4f6", 0.10), scale=(0.75, 1, 1.0), segs=20, rings=12)


def nav_light(role, colour, centre, way):
    """A lens: a dome on a short drum, ribbed as glass is."""
    p = Part(role.replace("_", "-"), centre)
    glass = material(role, colour, 0.12, emission=colour, glow=0.5)
    p.revolve("lens", [(0.0215, -0.002), (0.0220, 0.006), (0.0205, 0.014), (0.0165, 0.0205), (0.0100, 0.0248), (0.001, 0.0262)], centre, way, glass, sides=32)
    return p


# --- Propeller -------------------------------------------------------------
BLADE_FROM = 0.074
SPIN_BACK, SPIN_TIP, SPIN_R = 0.020, -0.300, 0.132       # Along Z from the hub.
SHANK = 0.052                                          # Half the hole a blade goes through.


def blade_section(r):
    """At radius `r`: chord, thickness, angle, and how much the shank is oval."""
    t = r / f.PROP_REACH
    chord = float(f.monotone(np.array([0.09, 0.16, 0.26, 0.45, 0.65, 0.85, 1.0]), np.array([0.074, 0.088, 0.122, 0.158, 0.150, 0.126, 0.108]), t))
    thick = float(f.monotone(np.array([0.09, 0.16, 0.26, 0.45, 0.65, 0.85, 1.0]), np.array([0.050, 0.044, 0.030, 0.0185, 0.0125, 0.0085, 0.0060]), t))
    s = max(0.0, (r - (f.PROP_REACH - 0.050)) / 0.050)
    round_ = (1 - min(s, 0.995) ** 3.2) ** (1 / 2.2)
    angle = math.radians(float(f.monotone(np.array([0.09, 0.25, 0.5, 0.75, 1.0]), np.array([41.0, 34.0, 24.0, 18.5, 15.0]), t)))
    return chord * round_, thick * (0.35 + 0.65 * round_), angle, 1 - smoothstep((r - 0.10) / 0.14)


def blade_canvas():
    """From the root out; the front's half above, the back's below, each with
    its leading edge outward from the middle."""
    c = Canvas("propeller-blade", 0.72, 0.36, 1422, "#8f9497", rough=0.34)
    c.fill(box(0, 0.09, 0.36, 0.0899), color="#8d9295", rough=0.36, metal=0.35)
    c.fill(box(0, -0.09, 0.36, 0.0901), color="#1a1b1d", rough=0.78)

    def at(r):
        return r - BLADE_FROM - 0.355
    c.fill(box((at(0.70) + 0.36) / 2, 0, (0.36 - at(0.70)) / 2, 0.18), color="#e6b41c", rough=0.42, metal=0.0)
    # Bare, pitted metal along the leading edge.
    x, y = c.grid()
    speck = noise(1024, 60, 400, 61, 0.3)[:c.h, :c.w]
    r = x + BLADE_FROM + 0.355
    half = np.interp(r, np.linspace(0.08, 0.78, 30), [blade_section(q)[0] / 2 for q in np.linspace(0.08, 0.78, 30)])
    lead = half - (np.abs(y) - 0.09)
    worn = np.clip((0.010 + 0.0025 * speck) * np.clip((r - 0.2) / 0.35, 0, 1) - lead, 0, 0.006) / 0.006
    c.apply(slice(None), slice(None), worn.astype(np.float32), color="#5d6063", rough=0.5, metal=0.7)
    c.relief -= (0.00015 * worn * np.clip(speck, 0, 1)).astype(np.float32)
    x0 = at(0.34)
    c.fill(box(x0, 0.09, 0.034, 0.013, 0.004), color="#c8b06a", rough=0.4)
    c.fill(box(x0, 0.09, 0.0325, 0.0115, 0.003), color="#17233f", rough=0.4)
    c.text("McCAULEY", x0, 0.0935, 0.0080, color="#e8e2cc")
    c.text("PROPELLER SYSTEMS", x0, 0.0835, 0.0036, color="#e8e2cc")
    c.text("1C160 / DTM7557", at(0.235), -0.09, 0.0065, color="#a9abac")
    c.rough = np.clip(c.rough + 0.05 * speck, 0.05, 1)
    return c


def propeller():
    """Two metal blades turning clockwise as the pilot sees them, and the
    spinner. The hub's materials and the blades' are never the same."""
    p = Part("propeller", f.PROP_HUB)
    hub = np.array(f.PROP_HUB)
    canvas = blade_canvas()
    edge_paint = material("propeller-blade-edge", "#55585b", 0.5, 0.6)
    ahead = np.array([0, 0, -1.0])
    radii = [*np.linspace(BLADE_FROM, 0.70, 26), *(f.PROP_REACH - 0.080 + 0.080 * math.sin(math.pi / 2 * k / 14) for k in range(1, 15))]
    share = [0.5 * (1 - math.cos(math.pi * k / 18)) for k in range(19)]
    centre = hub + (0, 0, f.PROP_BLADE_Z)
    for turn in (f.PROP_FIRST_BLADE, f.PROP_FIRST_BLADE + math.pi):
        out, along = np.array([math.cos(turn), math.sin(turn), 0]), np.array([math.sin(turn), -math.cos(turn), 0])
        for face in (1, -1):
            rows, marks, middles = [], [], []
            for r in radii:
                chord, thick, beta, oval = blade_section(r)
                lead = along * math.cos(beta) + ahead * math.sin(beta)
                normal = ahead * math.cos(beta) - along * math.sin(beta)
                row = []
                for u in share:
                    wing = (0.2969 * math.sqrt(u) - 0.1260 * u - 0.3516 * u * u + 0.2843 * u ** 3 - 0.1036 * u ** 4) / 0.1
                    ellipse = 2 * math.sqrt(max(u - u * u, 0))
                    front = wing * (1 - oval) + 0.5 * ellipse * oval
                    back = -(0.10 * ellipse * (1 - oval) + 0.5 * ellipse * oval)
                    row.append(centre + out * r + lead * (0.45 - u) * chord + normal * thick * (front if face > 0 else back))
                    marks.append((r - BLADE_FROM - 0.355, face * (0.09 + (0.5 - u) * chord)))
                rows.append(row)
                middles.append(centre + out * r + normal * thick * 0.2)
            spots = iter(marks)
            sheet(p, "blade", rows, painted(canvas), middles, lambda q: canvas.uv(*next(spots)))
            tip = np.array(rows[-1])
        p.cylinder("blade_butt", centre + out * (BLADE_FROM - 0.004), centre + out * (BLADE_FROM + 0.004), 0.020, edge_paint, sides=20)

    polished = material("spinner", "#d3d6d9", 0.17, 1.0)
    inner = material("spinner-inside", "#3b3d40", 0.6, 0.5)
    screw = material("spinner-screw", "#8a8e92", 0.3, 1.0)

    def ogive(h):
        """The spinner's radius `h` along Z from the hub."""
        t = min(max((h - SPIN_TIP) / (SPIN_BACK - SPIN_TIP), 0), 1)
        return SPIN_R * (1 - (1 - t) ** 2.0) ** 0.64

    def at(turn, h):
        r = ogive(h)
        return hub + (math.cos(turn) * r, math.sin(turn) * r, h)
    low = f.PROP_FIRST_BLADE - math.pi / 2
    holes = []
    for turn in (f.PROP_FIRST_BLADE, f.PROP_FIRST_BLADE + math.pi):
        beta = blade_section(ogive(f.PROP_BLADE_Z))[2]
        hole = []
        for k in range(32):
            a = math.tau * k / 32
            x, y = math.cos(a) * 0.052, math.sin(a) * 0.033       # Along and across the blade's chord.
            hole.append((turn - (x * math.cos(beta) + y * math.sin(beta)) / ogive(f.PROP_BLADE_Z), f.PROP_BLADE_Z - x * math.sin(beta) + y * math.cos(beta)))
        holes.append(hole)
    top = SPIN_TIP + 0.0001
    outline = [(low + math.tau * k / 60, SPIN_BACK) for k in range(61)] + [(low + math.tau, SPIN_BACK + (top - SPIN_BACK) * k / 24) for k in range(1, 24)]
    outline += [(low + math.tau * (1 - k / 60), top) for k in range(61)] + [(low, top + (SPIN_BACK - top) * k / 24) for k in range(1, 24)]
    p.surface("spinner", outline, holes, at, polished, (math.tau / 60, 0.014), thickness=0.0016)
    p.sphere("spinner_nose", hub + (0, 0, SPIN_TIP + 0.0022), 0.0030, polished, scale=(1, 1, 0.8), segs=16, rings=8)
    p.revolve("spinner_plate", [(SPIN_R - 0.002, 0.0), (SPIN_R + 0.0012, 0.0015), (SPIN_R + 0.0012, 0.006), (SPIN_R - 0.002, 0.0075), (0.05, 0.0075)], hub + (0, 0, SPIN_BACK - 0.004), (0, 0, 1), polished, sides=60)
    p.revolve("hub", [(0.070, 0.016), (0.070, -0.090), (0.055, -0.105), (0.001, -0.106)], hub, (0, 0, 1), inner, sides=32)
    for k in range(12):
        turn = low + math.tau * (k + 0.5) / 12
        p.sphere("spinner_screw", at(turn, 0.006), 0.0042, screw, segs=10, rings=6)
    return p


# --- The parts -------------------------------------------------------------
def airframe():
    p = Part("airframe")
    upper, lower, placards = upper_canvas(), lower_canvas(), decal_canvas()
    for side in (-1, 1):
        wing(p, side, upper, lower, placards)
        strut(p, side)
        tip_lights(p, side)
    wing_probes(p)
    fin(p, fin_canvas())
    tailplane(p, stab_canvas())
    tail_fittings(p)
    pants = pant_canvas()
    for side in (-1, 1):
        main_gear(p, side, pants)
    nose_gear(p, pants)
    return p


def parts():
    roles = {"airframe": airframe, "propeller": propeller}
    roles.update({name.replace("-", "_"): lambda name=name: control(name) for name in f.SURFACES})
    for role, colour, side in (("nav_light_l", "#ff1a10", -1), ("nav_light_r", "#12e05a", 1)):
        roles[role] = lambda role=role, colour=colour, side=side: nav_light(role, colour, tuple(tip_lamp(side)), tip_way(side))
    roles["nav_light_tail"] = lambda: nav_light("nav_light_tail", "#fff4e2", TAIL_LAMP, (0, 0, 1))
    return roles
