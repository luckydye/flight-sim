"""The fuselage from outside: the skin and its paint, the cowling, the doors'
seams, the windows' retainers and what is fixed to them.

A place on the skin is (a, v): `v` goes round it as in `frame.skin`, `a` is z
back from the bowl (BOWL_Z), and ahead of it runs on along the nose bowl's
curve, in metres of it, to the hole behind the spinner (FRONT).
"""
import math
from functools import lru_cache

import numpy as np

from . import frame as f
from .materials import ACCENT, NAVY, WHITE, M
from .paint import Canvas, box, circle, line, noise, outlined, polygon, ring as annulus
from .part import Part

# --- The nose bowl ---------------------------------------------------------
BOWL_Z = -1.75                                  # Where it takes over from frame.skin.
HUB = np.array(f.PROP_HUB[:2])
HUB_HOLE = 0.120                                # Round the shaft, behind the spinner.
BOWL_DEPTH = BOWL_Z - (f.PROP_HUB[2] + 0.008)   # Its front clears the spinner's backplate.
BOWL_ROUND = 2.0 / 3.1                          # The exponent of its profile: a full, blunt curve.
turns = np.linspace(0.0, math.pi / 2, 3001)
bowl_in, bowl_ahead = np.cos(turns) ** BOWL_ROUND, np.sin(turns) ** BOWL_ROUND
bowl_run = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(bowl_in) * 0.20, np.diff(bowl_ahead) * BOWL_DEPTH))])
FRONT = BOWL_Z - float(bowl_run[-1])


@lru_cache(maxsize=30000)
def section(z):
    """The right half of frame's section, finer and at exactly `z`, so that
    normals taken from it are smooth: x, y, the share of the girth, the girth."""
    half, top, bottom, up, down = f.station(z)
    th = np.linspace(0.0, math.pi, 1441)
    s, c = np.sin(th), np.cos(th)
    n = np.where(c >= 0, up, down)
    x = half * np.abs(s) ** (2 / n)
    y = 0.5 * (top + bottom) + 0.5 * (top - bottom) * np.sign(c) * np.abs(c) ** (2 / n)
    x[0] = x[-1] = 0.0
    run = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    return x, y, run / run[-1], float(run[-1])


def outline(z, v):
    """x and y of the section at `z`, for an array of `v`."""
    x, y, along, _ = section(z)
    at = np.minimum(np.abs(v), 1.0)
    return np.stack([f.CX + np.copysign(np.interp(at, along, x), v), np.interp(at, along, y)], -1)


def ring(a, v):
    """The skin's points at `a`, for an array of `v`; past the belly's
    centreline, 1, it comes up the other side."""
    v = np.asarray(v, float)
    v = np.where(np.abs(v) > 1, (v + 1) % 2 - 1, v)
    if a >= BOWL_Z:
        return np.column_stack([outline(a, v), np.full(len(v), a)])
    ahead = float(np.interp(BOWL_Z - a, bowl_run, bowl_ahead)) * BOWL_DEPTH
    share = float(np.interp(BOWL_Z - a, bowl_run, bowl_in))
    slope = (outline(BOWL_Z + 1e-3, v) - outline(BOWL_Z - 1e-3, v)) / 2e-3
    rim = outline(BOWL_Z, v) - slope * (ahead - 0.9 * ahead ** 2 / (2 * BOWL_DEPTH))
    out = rim - HUB
    hole = HUB + out / np.linalg.norm(out, axis=1, keepdims=True) * HUB_HOLE
    return np.column_stack([hole + (rim - hole) * share, np.full(len(v), BOWL_Z - ahead)])


def normal(a, v):
    e, g = 2e-4, 2e-4 / girth(a)
    along = ring(a + e, [v])[0] - ring(max(a - e, FRONT), [v])[0]
    n = np.cross(along, np.subtract(ring(a, [v + g])[0], ring(a, [v - g])[0]))
    return n / np.linalg.norm(n)


def skin(a, v, offset=0.0):
    point = ring(a, [v])[0]
    return point + normal(a, v) * offset if offset else point


@lru_cache(maxsize=30000)
def girth(a):
    """Metres round the skin from v = 0 to v = 1."""
    if a >= BOWL_Z:
        return section(a)[3]
    return float(np.linalg.norm(np.diff(ring(a, np.linspace(0, 1, 121)), axis=0), axis=1).sum())


def seen_from_ahead(points):
    """(a, v) of the bowl's places at (x from the centreline, y)."""
    a, v = np.linspace(FRONT + 0.01, BOWL_Z, 60), np.linspace(-1, 1, 241)
    grid = np.array([ring(k, v)[:, :2] for k in a])
    out = []
    for x, y in points:
        goal = np.array([f.CX + x, y])
        i, j = np.unravel_index(np.argmin(np.linalg.norm(grid - goal, axis=2)), grid.shape[:2])
        q = np.array([a[i], v[j]])
        for _ in range(12):
            here = skin(*q)[:2]
            by_a, by_v = (skin(q[0] + 1e-4, q[1])[:2] - here) / 1e-4, (skin(q[0], q[1] + 1e-4)[:2] - here) / 1e-4
            q = q + np.linalg.solve(np.column_stack([by_a, by_v]), goal - here)
        assert np.linalg.norm(skin(*q)[:2] - goal) < 1e-5, (x, y)
        out.append((float(q[0]), float(q[1])))
    return out


def offset(points, by):
    """A closed loop of flat points, `by` larger all round."""
    p = np.array(points, float)
    ahead = np.roll(p, -1, 0) - p
    n = np.column_stack([ahead[:, 1], -ahead[:, 0]]) / np.linalg.norm(ahead, axis=1, keepdims=True)
    before = np.roll(n, 1, 0)
    n = (n + before) / np.maximum(1 + np.sum(n * before, 1, keepdims=True), 0.5)
    x, y = p.T
    turn = 1.0 if np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) > 0 else -1.0
    return p + n * by * turn


def grow(loop, by):
    """The loop of (a, v) `by` metres larger all round, along the skin."""
    scale = np.array([girth(a) for a, _ in loop])
    middle = np.mean([v for _, v in loop])
    p = offset((np.array(loop) - (0, middle)) * np.column_stack([np.ones(len(loop)), scale]), by)
    return [(float(a), float(b / s + middle)) for (a, b), s in zip(p, scale)]


# --- Openings and panels, as loops of (a, v) -------------------------------
def on_side(points, side, radius, step=0.03):
    return f.from_side(f.rounded(points, radius), side, step)


def halved(loop):
    """A loop round the belly's centreline with a point wherever it crosses."""
    out = []
    for p, q in zip(loop, loop[1:] + loop[:1]):
        p = (p[0], 1.0) if abs(p[1] - 1) < 1e-9 else p
        out.append(p)
        if (p[1] - 1) * (q[1] - 1) < -1e-18:
            out.append((p[0] + (q[0] - p[0]) * (1 - p[1]) / (q[1] - p[1]), 1.0))
    return out


def on_belly(points, radius, step=0.02):
    """From (z, metres right of the centreline, along the skin)."""
    loop = f.dense(f.rounded(points, radius), step)
    return halved([(a, 1 - w / girth(a)) for a, w in loop])


def on_bowl(points, radius, step=0.012):
    """From (x off the centreline, y), seen from ahead."""
    return seen_from_ahead(f.dense(f.rounded(points, radius), step))


def intake(side, n=72):
    """A squared oval, its points even along it."""
    x, y, across, up = INTAKE
    t = np.linspace(0, 2 * math.pi, 1441)
    p = np.column_stack([side * (x + across * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.62), y + up * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.62])
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    s = np.arange(n) / n * run[-1]
    return seen_from_ahead(np.column_stack([np.interp(s, run, p[:, 0]), np.interp(s, run, p[:, 1])]))


# The front edge keeps to the middle of the post between the windshield and the
# door's window, and its sill clears the strut's foot.
DOOR = [(-0.592, -0.668), (0.300, -0.668), (0.412, -0.470), (0.412, 0.258), (-0.2130, 0.258), (-0.592, -0.250)]
DOOR_ROUND = [0.028, 0.08, 0.10, 0.05, 0.05, 0.06]
SPLIT_Y = -0.412                # Between the upper and the lower cowl.
INTAKE = (0.237, -0.384, 0.090, 0.072)          # x off the centreline, y, and half its size.
SCOOP = [(-0.112, -0.566), (0.112, -0.566), (0.106, -0.640), (-0.106, -0.640)]
STRUT_HOLE = [(-1.645, 0.0), (-1.62, 0.062), (-1.48, 0.066), (-1.445, 0.0), (-1.48, -0.066), (-1.62, -0.062)]
EXIT = [(-1.190, -0.175), (-1.030, -0.200), (-1.030, 0.200), (-1.190, 0.175)]
OIL_DOOR = (-1.215, 0.155, 0.075, 0.056)        # a, metres right of the top, and half its size.
HANDLE = (0.235, -0.372)                        # z, y of the doors' handles.
STACK = (-1.260, 0.300)                         # The exhaust's: a, metres right of the belly's centreline.


def oil_door():
    a, w, along, across = OIL_DOOR
    return f.dense(f.rounded([(a + p, (w + q) / girth(a)) for p, q in ((-along, -across), (along, -across), (along, across), (-along, across))], 0.014), 0.02)


def places():
    """Every loop, by name."""
    out = dict(windshield=f.windshield(), rear_windshield=f.rear_windshield(), baggage=f.from_side(f.BAGGAGE_DOOR_SIDE, -1),
               scoop=halved([(a, v % 2) for a, v in on_bowl(SCOOP, 0.026)]), strut=on_belly(STRUT_HOLE, 0.05),
               exit=on_belly(EXIT, 0.03), oil_door=oil_door())
    for name, side in (("l", -1), ("r", 1)):
        out |= {f"door_window_{name}": f.door_window(side), f"rear_window_{name}": f.rear_window(side), f"door_{name}": on_side(DOOR, side, DOOR_ROUND),
                f"intake_{name}": intake(side)}
        z, y = HANDLE
        out[f"handle_{name}"] = on_side([(z - 0.074, y - 0.021), (z + 0.074, y - 0.021), (z + 0.074, y + 0.021), (z - 0.074, y + 0.021)], side, 0.0205, 0.02)
    a, w = STACK
    out["stack"] = [(a + 0.062 * math.cos(t), 1 - (w + 0.040 * math.sin(t)) / girth(a)) for t in np.linspace(0, 2 * math.pi, 32, endpoint=False)]
    return out


# --- The paint -------------------------------------------------------------
SQUEEZE = 0.95                  # The girth's scale on the canvas.
MIDDLE = (FRONT + f.TAIL_Z) / 2
LENGTH = f.TAIL_Z - FRONT + 0.012
FRAMES = (1.185, 1.945, 2.45, 2.95, 3.45, 3.95, 4.45, 4.90)     # Lap joints round the tailcone.
STRINGERS = (0.0, 0.20, 0.40, 0.60, 0.80)                       # Rows along it, as |v|.


def reach(a):
    """How far from the canvas's middle line the belly's centreline lies at
    `a`: the widest girth as far as the tailcone, then less along it. With the
    girth itself, lines along the side would cross the texels aslant wherever
    the roof rises or falls."""
    aft = max(a - 1.8, 0.0)
    return (girth(0.50) - 0.46 * aft * aft / (aft + 0.6)) * SQUEEZE


def canvas_place(a, v):
    return a - MIDDLE, v * reach(a)


class Fields:
    """Where every texel of a canvas lies on the aircraft: `x` off the
    centreline, `y`, `z`, its `a` and `v`, metres `round` from the top along
    the skin, and how `steep` the skin stands (1 upright)."""

    def __init__(self, canvas, a, v):
        self.a, self.v = a, v
        around = np.array([girth(float(k)) for k in a[0]])
        points = np.stack([ring(float(k), v[:, i]) for i, k in enumerate(a[0])], 1).astype(np.float32)
        self.x, self.y, self.z = points[..., 0] - f.CX, points[..., 1], points[..., 2]
        self.texel, self.round = canvas.texel, np.abs(v) * around
        row = canvas.texel * around / np.array([reach(float(k)) for k in a[0]])
        self.steep = np.abs(np.gradient(self.y, axis=0)) / row


def level(at, height, slope=0.0):
    """A height above some line on the side, as the distance from it along the
    skin; `slope` is the line's own, against z."""
    return height / np.hypot(np.maximum(at.steep, 0.15), slope)


def share(distance, texel, soft=0.0):
    return np.clip(0.5 - distance / max(1.3 * texel, soft), 0, 1).astype(np.float32)


BAND_TOP = np.array([(-2.0, -0.468), (-1.4, -0.466), (-0.6, -0.480), (0.4, -0.490), (1.3, -0.462), (2.0, -0.398), (2.7, -0.303),
                     (3.3, -0.180), (3.8, -0.040), (4.2, 0.075), (4.6, 0.20), (5.4, 0.40)])
BAND_WIDTH = np.array([(-1.88, 0.0), (-1.4, 0.034), (-0.6, 0.066), (0.4, 0.096), (1.3, 0.125), (2.0, 0.152), (2.7, 0.195), (3.3, 0.27), (4.0, 0.45), (5.4, 0.8)])


def livery(c, at):
    """A navy band, a point at the nose, that widens along the sides and sweeps
    up over the tail; a red pinstripe above it and a fine navy one below."""
    z = np.linspace(-2.1, 5.4, 1500)
    line_top, line_width = f.monotone(*BAND_TOP.T, z), f.monotone(*BAND_WIDTH.T, z)
    width = np.interp(at.z, z, line_width)
    upper_, lower_ = np.interp(at.z, z, np.gradient(line_top, z)), np.interp(at.z, z, np.gradient(line_top - line_width, z))
    over = at.y - np.interp(at.z, z, line_top)
    edge_top, edge_low = level(at, over, upper_), level(at, over + width, lower_)
    band_ = np.maximum(edge_top, -edge_low)
    thin = np.clip(width / 0.06, 0, 1)
    everything = (slice(None), slice(None))
    c.apply(*everything, share(np.where(width > 0, band_, 1.0), at.texel), color=NAVY)
    for middle, half, color in ((0.0205, 0.0055, ACCENT), (-0.0135, 0.0030, NAVY)):
        line_ = np.abs((edge_top if middle > 0 else edge_low) - middle * thin) - half * thin
        c.apply(*everything, share(np.where(width > 0, line_, 1.0), at.texel), color=color)


def stencil(c, at, body, z, y, size, font, color, stretch=1.0):
    """Lettering on both sides, level, as seen square from the side."""
    plate = Canvas("stencil", size * len(body) * stretch, size * 1.6, 1 / at.texel, "#000000")
    plate.text(body, 0, 0, size, font=font, stretch=stretch, color="#ffffff")
    column = ((np.sign(at.v) * (z - at.z)) / plate.width + 0.5) * plate.w - 0.5
    row = (0.5 - (at.y - y) / plate.height) * plate.h - 0.5
    inside = (column > 0) & (column < plate.w - 2) & (row > 0) & (row < plate.h - 2)
    i, j = row[inside], column[inside]
    i0, j0 = i.astype(int), j.astype(int)
    di, dj, ink = i - i0, j - j0, plate.color[..., 0]
    cover = np.zeros(at.y.shape, np.float32)
    cover[inside] = ((ink[i0, j0] * (1 - dj) + ink[i0, j0 + 1] * dj) * (1 - di) + (ink[i0 + 1, j0] * (1 - dj) + ink[i0 + 1, j0 + 1] * dj) * di)
    c.apply(slice(None), slice(None), cover, color=color)


def within(points, loop):
    p, q = np.array(points), np.array(loop)
    r = np.roll(q, -1, 0)
    x, y = p[:, :1], p[:, 1:]
    rise = np.where(r[:, 1] == q[:, 1], 1.0, r[:, 1] - q[:, 1])
    return (np.sum(((q[:, 1] > y) != (r[:, 1] > y)) & (x < q[:, 0] + (y - q[:, 1]) * (r[:, 0] - q[:, 0]) / rise), 1) % 2).astype(bool)


def rivets(c, points, domed, r=0.0027):
    """A row of heads: domed ones stand proud, flush ones only show their rim."""
    for a, v in points:
        x, y = canvas_place(a, v)
        rows, columns = c.window((x - r, y - r, x + r, y + r))
        across = girth(a) / reach(a)            # Metres of skin to one of the canvas.
        px = (np.arange(columns.start, columns.stop) + 0.5) * c.texel - c.width / 2 - x
        py = c.height / 2 - (np.arange(rows.start, rows.stop) + 0.5) * c.texel - y
        py *= across
        d = np.hypot(*np.meshgrid(px, py)) / r
        if domed:
            c.relief[rows, columns] += 0.0008 * np.sqrt(np.clip(1 - (d / 1.25) ** 2, 0, 1))
        else:
            c.relief[rows, columns] -= 0.00022 * np.clip(1 - np.abs(d - 0.9) / 0.6, 0, 1)
        c.apply(rows, columns, np.clip(1 - np.abs(d - 1.15) / 0.8, 0, 1).astype(np.float32) * (0.24 if domed else 0.12), color="#3c3f44")


def along_loop(loop, step):
    """Points of (a, v) every `step` metres of a closed loop."""
    p = np.array(loop + loop[:1])
    scale = np.array([girth(a) for a, _ in p])
    run = np.concatenate([[0], np.cumsum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]) * scale[:-1]))])
    s = np.arange(max(3, round(run[-1] / step))) / max(3, round(run[-1] / step)) * run[-1]
    return list(zip(np.interp(s, run, p[:, 0]), np.interp(s, run, p[:, 1])))


def round_rows(a, step=0.028, v0=-1.0, v1=1.0):
    n = round((v1 - v0) * girth(a) / step)
    return [(a, v0 + (v1 - v0) * (k + 0.5) / n) for k in range(n)]


def long_rows(v, a0, a1, step=0.028):
    n = round((a1 - a0) / step)
    return [(a0 + (a1 - a0) * (k + 0.5) / n, v) for k in range(n)]


def loop_shape(loop, around=0.0):
    return polygon([canvas_place(a, v + around) for a, v in loop])


def skin_paint(loops):
    c = Canvas("skin", LENGTH, LENGTH / 2, 4095 / LENGTH, WHITE, 0.27)
    x, y = c.grid()
    a = x + MIDDLE
    a = a.clip(FRONT, f.TAIL_Z)
    at = Fields(c, a, np.clip(y / [reach(float(k)) for k in a[0]], -1, 1))
    everything = (slice(None), slice(None))
    livery(c, at)
    stencil(c, at, f.REGISTRATION, 2.315, -0.090, 0.240, "Barlow-SemiBold", NAVY, 1.08)

    def seam(d, where, width=0.0024, step=0.0, ink=0.55):
        """A joint where the distance `d` is 0; the sheet beyond it lies `step`
        metres lower."""
        line_ = share(np.abs(d) - width / 2, at.texel, 0.002) * where
        c.apply(*everything, line_ * ink, color="#3a3d42", height=-0.0005, shade=0.6)
        c.apply(*everything, np.exp(-(d / 0.010) ** 2).astype(np.float32) * where * 0.07, color="#57544d", rough=0.5)
        if step:
            c.relief -= (np.clip(0.5 + d / 0.003, 0, 1) * np.exp(-np.maximum(d, 0) / 0.05) * where * step).astype(np.float32)

    ones = np.ones_like(at.y)
    lower = at.y < -0.25
    seam(at.z - f.FIREWALL_Z, ones, 0.0042, ink=0.85)
    seam(level(at, at.y - SPLIT_Y), (at.z < f.FIREWALL_Z) & (at.a > BOWL_Z - 0.12), 0.0034, ink=0.8)
    seam(at.a + 1.712, ones, ink=0.35, step=0.0004)
    seam(at.z + 0.655, lower, step=0.0004)
    for z in (-0.12, 0.445):
        seam(at.z - z, lower & (at.y < -0.80), step=0.0004)
    for z in FRAMES:
        seam(at.z - z, ones, step=0.0005, ink=0.40)
    for v in (0.20, 0.80):
        seam(at.round * (1 - v / np.maximum(np.abs(at.v), 1e-6)), at.z > FRAMES[1], step=0.0004, ink=0.35)
    seam(at.round * (1 - 0.70 / np.maximum(np.abs(at.v), 1e-6)), (at.z > -0.98) & (at.z < FRAMES[1]), step=0.0004, ink=0.35)

    windows = ["windshield", "rear_windshield", "door_window_l", "door_window_r", "rear_window_l", "rear_window_r"]
    doors = ["door_l", "door_r", "baggage"]
    clear = [grow(loops[n], 0.014) for n in windows + doors + ["exit", "stack", "strut"]]

    def rows(points, domed):
        kept = np.array(points)
        for loop in clear:
            kept = kept[~within(kept, loop) & ~within(kept + (0, 2), loop)]
        rivets(c, kept.tolist(), domed)

    for z in FRAMES:
        for side in (-0.011, 0.011):
            rows(round_rows(z + side), z > 1.5)
    for z in (-0.955, -0.930, -0.668, -0.642, 0.435, -0.133, -0.107, 0.80):
        rows(round_rows(z), False)
    for v in STRINGERS:
        for side in {v, -v}:
            rows(long_rows(side, FRAMES[1], 5.2), True)
            rows(long_rows(side, 1.2, FRAMES[1]), False)
    for side in (-0.70, 0.70):
        rows(long_rows(side + 0.007, -0.92, FRAMES[1]), False)
        rows(long_rows(side * 0.53, -0.92, -0.66), False)
    # The cowl's: the bowl's joint, the stiffeners' and the edges'.
    rivets(c, round_rows(-1.700, 0.034), False)
    for z in (-1.40, -1.000):
        rivets(c, [p for p in round_rows(z, 0.034) if abs(p[1]) < 0.8], False)
    for w in (-0.27, 0.27):
        rivets(c, [(a, w / girth(a)) for a in np.arange(-1.67, -1.01, 0.034)], False)
    for name in doors:
        rivets(c, along_loop(grow(loops[name], -0.016), 0.032), False)
    rivets(c, along_loop(grow(loops["oil_door"], -0.010), 0.024), False)
    for name in windows:
        rivets(c, along_loop(grow(loops[name], 0.020), 0.030), False)

    # Grime gathers by every opening's edge.
    for name in windows + doors + ["oil_door", "exit", "stack", "strut"]:
        for around in (0.0, -2.0):
            c.fill(outlined(loop_shape(loops[name], around), 0.008), soft=0.010, rough=0.5, shade=0.72)
    weather(c, at)
    return c


def weather(c, at):
    """Soot behind the exhaust, dirt behind the wheels, a film on the belly."""
    everything = (slice(None), slice(None))
    rng = noise(1024, 1, 40, 21)
    cloud = rng[(at.z * 60).astype(int) % 1024, (at.x * 900).astype(int) % 1024]
    belly = np.clip((-0.45 - (at.y - 0.10 * np.maximum(at.z - 1.2, 0))) / 0.35, 0, 1)
    streak = 0.75 + 0.6 * cloud

    def trail(x, z, spread, length, strength, color, rough):
        aft = np.maximum(at.z - z, 0)
        wide = spread + 0.055 * aft
        s = strength * np.exp(-((at.x - x * (1 - 0.12 * aft)) / wide) ** 2 - aft / length) * np.clip(aft / 0.05, 0, 1) * belly * streak
        c.apply(*everything, np.clip(s, 0, 1).astype(np.float32), color=color, rough=rough)

    trail(0.27, -1.24, 0.045, 1.3, 0.75, "#35302c", 0.62)
    trail(0.0, -1.05, 0.16, 1.2, 0.30, "#4b443b", 0.50)
    for side in (-1, 1):
        trail(side * 0.40, 0.55, 0.06, 0.9, 0.28, "#6d6250", 0.55)
    c.apply(*everything, (belly * np.clip(0.07 + 0.08 * cloud, 0, 1)).astype(np.float32), color="#6e675c", rough=0.5)
    gloss = noise(1024, 2, 30, 22)
    c.rough += 0.035 * gloss[(at.a * 500).astype(int) % 1024, (at.v * 900).astype(int) % 1024]


# --- Small things painted once and shown on many: screws, latches, labels --
CELL = 0.032


def hardware():
    """Four round heads: a screw, a quarter-turn latch, a static port, a lock."""
    c = Canvas("hardware", 2 * CELL, 2 * CELL, 5000, "#9a9da1", 0.38, 1.0)
    r = 0.014
    c.fill(annulus(-CELL / 2, CELL / 2, r * 0.93, r * 1.2), color="#55575a", rough=0.6)
    for turn in (0.5, 0.5 + math.pi / 2):
        s, k = math.sin(turn) * r * 0.55, math.cos(turn) * r * 0.55
        c.fill(line(-CELL / 2 - s, CELL / 2 - k, -CELL / 2 + s, CELL / 2 + k, r * 0.24), color="#18191b", rough=0.7, metal=0.3, height=-0.002, shade=0.5)
    c.fill(annulus(CELL / 2, CELL / 2, r * 0.70, r * 0.80), soft=0.001, color="#3a3b3d", rough=0.7, height=-0.001, shade=0.5)
    c.fill(line(CELL / 2 - r * 0.42, CELL / 2 - r * 0.30, CELL / 2 + r * 0.42, CELL / 2 + r * 0.30, r * 0.22), color="#17181a", rough=0.7, metal=0.3, height=-0.002, shade=0.5)
    c.fill(annulus(-CELL / 2, -CELL / 2, r * 0.55, r * 0.60), color="#6a6c6f", rough=0.5)
    c.fill(circle(-CELL / 2, -CELL / 2, r * 0.16), color="#08090a", rough=0.9, metal=0.0, shade=0.3)
    c.fill(annulus(CELL / 2, -CELL / 2, r * 0.60, r * 0.68), color="#4a4b4d", rough=0.6, height=-0.001)
    c.fill(box(CELL / 2, -CELL / 2, r * 0.07, r * 0.40), color="#08090a", rough=0.9, metal=0.0, height=-0.002, shade=0.4)
    return c


SCREW, LATCH, PORT, LOCK = (-1, 1), (1, 1), (-1, -1), (1, -1)


class Patch:
    """The skin round (a, v) as whoever stands before it sees it: x to their
    right, y up, h out, in metres along the skin."""

    def __init__(self, a, v):
        self.a, self.v, self.side = a, v, math.copysign(1.0, v)

    @staticmethod
    def beside(z, y, side):
        return Patch(z, f.v_at_y(z, y, side))

    def __call__(self, x, y, h=0.0):
        a = self.a - self.side * x
        return skin(a, self.v - self.side * y / girth(a), h)


def heads(p, label, places_, r, cell, c, rise=0.0011, sides=12):
    """Round heads on the skin at each (a, v), showing a cell of the hardware."""
    verts, faces, uvs = [], [], []
    for a, v in places_:
        at, first = Patch(a, v), len(verts)
        for share_, h in ((1.0, -0.0004), (0.96, rise * 0.6), (0.80, rise)):
            for k in range(sides):
                x, y = share_ * math.cos(2 * math.pi * k / sides), share_ * math.sin(2 * math.pi * k / sides)
                verts.append(at(x * r, y * r, h))
                uvs.append(c.uv(cell[0] * CELL / 2 + x * 0.0145, cell[1] * CELL / 2 + y * 0.0145))
        for k in range(sides):
            n = (k + 1) % sides
            faces += [(first + j * sides + k, first + j * sides + n, first + (j + 1) * sides + n, first + (j + 1) * sides + k) for j in (0, 1)]
        faces.append(tuple(first + 2 * sides + k for k in range(sides)))
    p.add_mesh(label, verts, faces, c.material(), uvs=uvs)


# --- Bands and lips along a loop -------------------------------------------
def band(p, label, rings, mat, face=None, closed=False):
    """Quads between closed loops of points. `face`: which way each point of
    the first ring looks. `closed` joins the last ring to the first."""
    g = np.array(rings, float)
    count, n = g.shape[:2]
    faces = [(k * n + i, k * n + (i + 1) % n, (k + 1) % count * n + (i + 1) % n, (k + 1) % count * n + i)
             for k in range(count if closed else count - 1) for i in range(n)]
    if closed:
        return p.add_mesh(label, g.reshape(-1, 3), faces, mat, closed=True)
    around = np.roll(g, -1, 1) - np.roll(g, 1, 1)
    normals = np.cross(around, np.gradient(g, axis=0))
    normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-12)
    if np.sum(normals[0] * face) < 0:
        normals, faces = -normals, [q[::-1] for q in faces]
    normals[0] = face
    return p.add_mesh(label, g.reshape(-1, 3), faces, mat, normals=normals.reshape(-1, 3))


def frame_of(loop):
    """Each point of a loop, the way out of the skin there and the way into
    the opening."""
    points = np.array([skin(*q) for q in loop])
    out = np.array([normal(*q) for q in loop])
    a, v = np.array(loop).T
    turn = math.copysign(1.0, np.sum(a * np.roll(v, -1) - v * np.roll(a, -1)))
    into = np.cross(out, np.roll(points, -1, 0) - np.roll(points, 1, 0)) * turn
    return points, out, into / np.linalg.norm(into, axis=1, keepdims=True)


def retainer(p, label, loop, mat, width, inward=0.003, high=0.0022):
    """The strip round a window: over the skin's edge and down inside it."""
    at, out, into = frame_of(loop)
    r = high * 0.45
    profile = [(-inward, -f.SKIN_THICK), (-inward, high - r), (-inward + r * 0.3, high - r * 0.3), (-inward + r, high), (width - 1.6 * r, high),
               (width - r * 0.4, high - r * 0.5), (width, 0.0), (width, -0.0008), (0.0008, -0.0008), (0.0008, -f.SKIN_THICK)]
    band(p, label, [at - into * b + out * h for b, h in profile], mat, closed=True)


def pocket(p, label, loop, lip, lip_mat, wall_mat, back, spread=1.0, steps=5, cap=None):
    """An opening's rolled lip of radius `lip`, then walls going `back` (a
    vector), `spread` times as wide at the end, and a closed end: black, or
    showing the canvas `cap` as seen from ahead."""
    at, out, into = frame_of(loop)
    rings = [at + (into * math.sin(t) - out * (1 - math.cos(t))) * lip for t in np.linspace(0, math.pi / 2, steps)]
    band(p, label + "_lip", rings, lip_mat, face=out)
    throat, back = rings[-1], np.array(back, float)
    middle = throat.mean(0)
    wide = middle + (throat - middle) * spread + back * 0.25
    end = wide + back * 0.75
    band(p, label + "_wall", [throat, throat + back * 0.2, wide, end], wall_mat, face=into)
    n = len(end)
    end = np.array([*end, end.mean(0)])
    uvs = [cap.uv(*(q[:2] - end[n, :2])) for q in end] if cap else None
    p.add_mesh(label + "_end", end, [(i, (i + 1) % n, n) for i in range(n)], cap.material() if cap else M("black"), smooth=False, uvs=uvs)


def gap(p, label, loop, half=0.0020):
    """The channel between a door and the skin about it."""
    outer, inner = grow(loop, half), grow(loop, -half)
    deep = -f.SKIN_THICK + 0.0003
    rings = [[skin(*q, h) for q in ring_] for ring_, h in ((outer, 0.0), (outer, deep), (inner, deep), (inner, 0.0))]
    band(p, label, rings, M("rubber"), face=np.array([normal(*q) for q in outer]))
    return outer, inner


def slab(p, label, at, shape, low, high, mat, edge=0.001, turn=0.0):
    """A plate with rounded edges on a Patch, from `low` to `high` over the
    skin; `shape` a convex loop of (x, y)."""
    s, c = math.sin(turn), math.cos(turn)
    shape = [(x * c - y * s, x * s + y * c) for x, y in shape]
    levels = [(0.0, low), (0.0, high - edge), (-0.3 * edge, high - 0.3 * edge), (-edge, high)]
    rings = [[at(x, y, h) for x, y in offset(shape, by)] for by, h in levels]
    n = len(shape)
    verts = [q for r in rings for q in r]
    faces = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(3) for i in range(n)]
    faces += [tuple(range(3 * n, 4 * n)), tuple(reversed(range(n)))]
    return p.add_mesh(label, verts, faces, mat, closed=True)


def bar(half_x, half_y, radius):
    return f.rounded([(-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y)], radius, 4)


# --- What it is made of ----------------------------------------------------
# The sheet's rows lie closer where the section changes fast: behind the
# windshield's foot, and under the rear window.
stretch_a = np.array([FRONT, -0.74, -0.70, -0.20, -0.15, 1.00, 1.05, 2.05, 2.10, f.TAIL_Z])
stretch_s = np.concatenate([[0.0], np.cumsum(np.diff(stretch_a) * [1, 2, 3.2, 2, 1, 1.4, 1.8, 1.4, 1])])


def curved(p, label, edge, holes, mat, step, uv, high=0.0):
    """A piece of the skin from its outline and its openings in (a, v)."""
    def spaced(loop):
        return [(float(np.interp(a, stretch_a, stretch_s)), v) for a, v in loop]

    def back(s):
        return float(np.interp(s, stretch_s, stretch_a))
    p.surface(label, spaced(edge), [spaced(h) for h in holes], lambda s, v: skin(back(s), v, high), mat, step, uv=lambda s, v: uv(back(s), v))


def shell(p, loops, paint_):
    """The skin: the bowl, the body, the doors and the oil door."""
    white = paint_.material()

    def uv(a, v):
        return paint_.uv(*canvas_place(a, v))

    def edge(a0, a1, step, notches):
        """The belly's centreline from `a0` to `a1` as the right side has it,
        round the half of every opening it meets."""
        out = [(a, 1.0) for a in np.linspace(a0, a1, math.ceil((a1 - a0) / step) + 1)]
        for loop in notches:
            on = [i for i, q in enumerate(loop) if q[1] == 1.0]
            assert len(on) == 2, on
            first, last = sorted(on, key=lambda i: loop[i][0])
            n = len(loop)
            ways = [[loop[(first + d * k) % n] for k in range((d * (last - first)) % n + 1)] for d in (1, -1)]
            half = min(ways, key=lambda way: sum(q[1] for q in way) / len(way))
            low, high = half[0][0], half[-1][0]
            out = [q for q in out if q[0] < low - 0.004] + half + [q for q in out if q[0] > high + 0.004]
        return out

    def sheet(label, a0, a1, step, notches, holes, step_v):
        right = edge(a0, a1, step[0], notches)
        left = [(a, v_left) for a, v_left in ((q[0], -1.0 if q[1] == 1.0 else -q[1]) for q in right)]
        aft = [(a1, v) for v in np.linspace(-1, 1, step_v[1] + 1)[1:-1]]
        ahead = [(a0, v) for v in np.linspace(1, -1, step_v[0] + 1)[1:-1]]
        curved(p, label, left + aft + right[::-1] + ahead, holes, white, step, uv)

    doors = {name: gap(p, name + "_gap", loops[name]) for name in ("door_l", "door_r", "baggage")}
    sheet("bowl", FRONT, BOWL_Z, (0.018, 0.016), [loops["scoop"]], [loops["intake_l"], loops["intake_r"]], (96, 150))
    sheet("body", BOWL_Z, f.TAIL_Z, (0.06, 0.0145), [loops["strut"], loops["exit"]],
          [loops[n] for n in ("windshield", "rear_windshield", "rear_window_l", "rear_window_r", "stack")] + [outer for outer, _ in doors.values()], (150, 24))
    for name, holes in (("door_l", ["door_window_l", "handle_l"]), ("door_r", ["door_window_r", "handle_r"]), ("baggage", [])):
        curved(p, name, doors[name][1], [loops[h] for h in holes], white, (0.06, 0.0135), uv)
    tail = [skin(f.TAIL_Z, v) for v in np.linspace(-1, 1, 24, endpoint=False)]
    middle = np.mean(tail, 0)
    rounds = [[middle + (np.array(q) - middle) * s + (0, 0, b) for q in tail] for s, b in ((1, 0), (0.92, 0.004), (0.6, 0.008), (0.05, 0.009))]
    band(p, "tail_end", rounds, M("navy"), face=np.array([normal(f.TAIL_Z, v) for v in np.linspace(-1, 1, 24, endpoint=False)]))
    # The oil door, proud of the cowl by its own sheet.
    loop, high = loops["oil_door"], 0.0016
    steps = [(0.0, -0.0005), (0.0, high * 0.6), (-0.0006, high * 0.9), (-0.0014, high)]
    inner = grow(loop, -0.0014)
    band(p, "oil_door_edge", [[skin(*q, h) for q in grow(loop, by)] for by, h in steps], M("white"), face=frame_of(loop)[2] * -1)
    curved(p, "oil_door", inner, [], white, (0.03, 0.012), uv, high)


def windows(p, loops, heads_):
    for name in ("windshield", "rear_windshield"):
        width = 0.013 if name == "rear_windshield" else 0.0105
        retainer(p, name, loops[name], M("white"), width)
        spots = along_loop(grow(loops[name], width * 0.5 - 0.0005), 0.052)
        heads(p, name + "_screws", spots, 0.0031, SCREW, heads_, rise=0.0031, sides=8)
        retainer(p, name + "_seal", grow(loops[name], -0.0032), M("rubber"), 0.0010, inward=0.0045, high=0.0012)
    for name in ("door_window_l", "door_window_r", "rear_window_l", "rear_window_r"):
        retainer(p, name, loops[name], M("rubber"), 0.0055, high=0.0026)


def door_fittings(p, loops, heads_):
    for name, side in (("l", -1), ("r", 1)):
        z, y = HANDLE
        at = Patch.beside(z, y, side)
        pocket(p, f"handle_{name}", loops[f"handle_{name}"], 0.0025, M("white"), M("dark_metal"), -np.array(normal(at.a, at.v)) * 0.010, steps=4)
        slab(p, f"handle_lever_{name}", at, bar(0.0665, 0.0125, 0.012), -0.007, 0.0012, M("aluminium"), 0.0018)
        slab(p, f"handle_boss_{name}", Patch.beside(z + 0.050, y, side), bar(0.009, 0.009, 0.0088), 0.0005, 0.0030, M("steel"), 0.001)
        heads(p, f"handle_lock_{name}", [(z - 0.02, f.v_at_y(z - 0.02, y - 0.052, side))], 0.011, LOCK, heads_, rise=0.0022, sides=24)
        for k, height in enumerate((-0.606, -0.325)):
            hinge = Patch.beside(DOOR[0][0], height, side)
            p.cylinder(f"hinge_pin_{name}{k}", hinge(0, -0.036, 0.0030), hinge(0, 0.036, 0.0030), 0.0042, M("white"), 12)
            for leaf in (-1, 1):
                slab(p, f"hinge_leaf_{name}{k}", Patch(hinge.a + leaf * 0.018, hinge.v), bar(0.0145, 0.032, 0.005), -0.0005, 0.0018, M("white"), 0.0008)
                heads(p, f"hinge_rivets_{name}{k}", [(hinge.a + leaf * 0.021, hinge.v + w / girth(hinge.a)) for w in (-0.022, 0, 0.022)], 0.0032, PORT, heads_, rise=0.0030, sides=8)
    # The baggage door's latch and lock, and the piano hinge at its front.
    latch = Patch.beside(1.575, -0.345, -1)
    slab(p, "baggage_latch", latch, bar(0.026, 0.034, 0.008), -0.0005, 0.0020, M("aluminium"), 0.0012)
    slab(p, "baggage_paddle", latch, bar(0.018, 0.013, 0.004), 0.0015, 0.0042, M("steel"), 0.0014)
    heads(p, "baggage_lock", [(1.575, f.v_at_y(1.575, -0.408, -1))], 0.0100, LOCK, heads_, rise=0.0022, sides=20)
    p.sweep_tube("baggage_hinge", [skin(1.230, f.v_at_y(1.230, y, -1), 0.0022) for y in np.linspace(-0.42, -0.205, 7)], [0.0032] * 7, M("white"), 8)


def cylinders(p, side):
    """What shows behind an intake: a finned barrel, its head and the baffles."""
    x, y, z = f.CX + side * 0.236, -0.392, -1.735
    fins = []
    for k in range(15):
        h = -0.075 + 0.010 * k
        fins += [(0.052, h), (0.070, h + 0.0004), (0.070, h + 0.0020), (0.052, h + 0.0024)]
    barrel = p.revolve(f"barrel_{side}", fins, (x, y, z), (side, 0, 0), M("aluminium"), 16)
    for face in barrel.data.polygons:
        face.use_smooth = False
    lead = [(x + side * (0.11 * t - 0.05), y + 0.030 + 0.028 * math.sin(3 * t) - 0.075 * t * t, z - 0.055 - 0.030 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 12)]
    p.sweep_tube(f"lead_{side}", lead, [0.0036] * 12, M("steel"), 8)
    p.box(f"baffle_{side}", (x, y - 0.066, z - 0.05), (0.085, 0.0012, 0.045), M("aluminium"))


def cowling(p, loops, heads_):
    aft = np.array([0.0, 0.0, 1.0])
    for side in ("l", "r"):
        pocket(p, f"intake_{side}", loops[f"intake_{side}"], 0.013, M("white"), M("rubber"), aft * 0.20, spread=1.16, steps=7)
        cylinders(p, -1 if side == "l" else 1)
    # The engine breathes through the scoop, by a filter: pleated paper behind bars.
    pleats = Canvas("filter", 0.22, 0.10, 1500, "#8b8573", 0.9)
    x, _ = pleats.grid()
    fold = np.abs((x / 0.0055) % 1.0 - 0.5) * 2
    pleats.relief += (fold * 0.002).astype(np.float32)
    pleats.color *= (0.35 + 0.65 * fold[..., None]).astype(np.float32)
    for k in range(1, 5):
        pleats.fill(box(0, -0.05 + 0.02 * k, 0.11, 0.0009), color="#6d7073", rough=0.4, metal=1.0, height=0.002)
    pocket(p, "scoop", loops["scoop"], 0.010, M("white"), M("rubber"), (0.0, 0.012, 0.045), spread=0.97, steps=6, cap=pleats)

    # Behind the spinner, a dark well about the shaft.
    hole = np.array([ring(FRONT, [v])[0] for v in np.linspace(-1, 1, 64, endpoint=False)])
    into = np.array([*HUB, hole[0, 2]]) - hole
    into /= np.linalg.norm(into, axis=1, keepdims=True)
    band(p, "hub_lip", [hole + (into * math.sin(t) + aft * (1 - math.cos(t))) * 0.006 for t in np.linspace(0, math.pi / 2, 4)], M("white"), face=-np.tile(aft, (64, 1)))
    p.cylinder("hub_well", (*HUB, f.PROP_HUB[2] + 0.022), (*HUB, f.PROP_HUB[2] + 0.045), HUB_HOLE + 0.004, M("black"), 48)

    down = np.array([0.0, -1.0, 0.0])
    pocket(p, "strut_hole", loops["strut"], 0.008, M("white"), M("rubber"), -down * 0.10, spread=1.1)
    pocket(p, "exit", loops["exit"], 0.007, M("white"), M("rubber"), -down * 0.12, spread=1.05)
    pocket(p, "stack_hole", loops["stack"], 0.005, M("white"), M("rubber"), -down * 0.06, spread=1.05, steps=4)
    # The lip that draws the cooling air out: a ramp ahead of the exit.
    g = girth(-1.2)
    ramp = [[skin(a, 1 - w / g, h * (1 - (w / 0.18) ** 4) - 0.001 * (abs(w) > 0.179)) for w in np.linspace(-0.18, 0.18, 21)] for a, h in ((-1.300, 0.0004), (-1.255, 0.004), (-1.215, 0.013), (-1.180, 0.026), (-1.178, 0.0235), (-1.215, 0.010), (-1.250, -0.0005))]
    p.loft("exit_ramp", ramp, M("white"), closed_ring=False, caps=False, closed_volume=False)

    # The exhaust: a stainless stack, blued at its end, cut square.
    a, w = STACK
    root = skin(a, 1 - w / girth(a))
    heat = Canvas("exhaust", 0.10, 0.10, 640, "#8d8378", 0.42, 1.0)
    _, y = heat.grid()
    for low, color in ((0.02, "#7a6a5c"), (-0.01, "#5d5560"), (-0.03, "#4d4640")):
        heat.apply(slice(None), slice(None), np.clip((low - y) / 0.02, 0, 1).astype(np.float32) * 0.7, color=color, rough=0.5)
    run = [root + np.array(q) for q in ((-0.008, 0.045, -0.045), (0.0, 0.010, -0.012), (0.004, -0.028, 0.010), (0.007, -0.066, 0.034), (0.009, -0.100, 0.060))]
    tube(p, "stack", run, 0.0255, 0.0015, heat)

    # Quarter-turn latches along the cowl's split and round the firewall.
    split = [(a, f.v_at_y(a, SPLIT_Y + dy, side)) for side in (-1, 1) for dy in (0.014, -0.014) for a in np.arange(-1.62 + (0.06 if dy < 0 else 0), -1.0, 0.125)]
    back = [(f.FIREWALL_Z - 0.016, side * v) for side in (-1, 1) for v in (0.10, 0.24, 0.36, 0.68, 0.80)]
    heads(p, "camlocs", split + back, 0.0075, LATCH, heads_, rise=0.0012, sides=14)
    a, w, along, across = OIL_DOOR
    latches = [(a + s * 0.045, (w + across - 0.016) / girth(a)) for s in (-1, 1)]
    heads(p, "oil_latches", latches, 0.0085, LATCH, heads_, rise=0.0030, sides=18)
    hinge = [skin(k, (w - across - 0.001) / girth(k), 0.0018) for k in np.linspace(a - along + 0.012, a + along - 0.012, 7)]
    p.sweep_tube("oil_hinge", hinge, [0.0026] * 7, M("white"), 10)


def tube(p, label, path, r, wall, c, sides=28):
    """An open pipe along `path`, textured along its length, with a rim."""
    path = np.array(path)
    ahead = np.gradient(path, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    u = np.cross(ahead, (1.0, 0.0, 0.0))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(ahead, u)
    turn = np.linspace(0, 2 * math.pi, sides + 1)
    order = [(i, r) for i in range(len(path))] + [(len(path) - 1, r - wall)] + [(i, r - wall) for i in range(len(path) - 2, -1, -1)]
    verts = [path[i] + (u[i] * math.cos(t) + v[i] * math.sin(t)) * s for i, s in order for t in turn]
    uvs = [(k / sides, 1 - (i + 0.3) / len(path) - (0.0 if s == r else 0.05)) for i, s in order for k in range(sides + 1)]
    n = sides + 1
    faces = [(k * n + i, k * n + i + 1, (k + 1) * n + i + 1, (k + 1) * n + i) for k in range(len(order) - 1) for i in range(sides)]
    p.add_mesh(label, verts, faces, c.material(), uvs=uvs)


def upper(u):
    return float(np.interp(u, *zip(*f.WING_LOOP[:24])))


def lower(u):
    return float(np.interp(u, *zip(*[f.WING_LOOP[0], *reversed(f.WING_LOOP[24:]), f.WING_LOOP[23]])))


def blade(p, label, foot, out, aft, tall, chord, thick, sweep, mat):
    """A blade antenna: a streamlined fin, swept, with a rounded end."""
    foot, out, aft = (np.array(q, float) for q in (foot, out, aft))
    across = np.cross(out, aft)
    rings = []
    for h, size in ((-0.004, 1.0), (0.3, 0.92), (0.7, 0.78), (0.93, 0.62), (0.985, 0.48), (1.0, 0.25)):
        middle = foot + out * h * tall + aft * sweep * max(h, 0)
        rings.append([middle + aft * (u - 0.4) * chord * size + across * w * chord * size * thick / 0.09 for u, w in f.STAB_LOOP])
    p.loft(label, rings, mat)


def antennas(p):
    aft = (0.0, 0.0, 1.0)
    for k, (side, u) in enumerate(((-1, 0.50), (1, 0.62))):
        d = 0.24
        foot = np.array(f.wing_point(side, d, u, upper(u)))
        p.revolve(f"com_base_{k}", [(0.030, -0.006), (0.030, 0.002), (0.026, 0.006), (0.013, 0.012), (0.0085, 0.024), (0.006, 0.030)], foot, (0, 1, 0), M("plastic_ivory"), 28)
        path = [foot + (0, 0.022 + 0.40 * t * (1 - 0.20 * t), 0.24 * t ** 1.7) for t in np.linspace(0, 1, 9)]
        p.sweep_tube(f"com_whip_{k}", path, list(np.linspace(0.0042, 0.0020, 9)), M("plastic_ivory"), 10)
    puck = np.array(f.wing_point(1, 0.0, 0.34, upper(0.34)))
    p.revolve("gps", [(0.046, -0.006), (0.046, 0.008), (0.043, 0.014), (0.034, 0.018), (0.012, 0.020)], puck, (0, 1, 0), M("plastic_ivory"), 36)
    # The emergency transmitter's, behind the rear window.
    foot = skin(2.16, 0.10)
    p.revolve("elt_base", [(0.018, -0.004), (0.018, 0.003), (0.012, 0.008), (0.006, 0.016)], foot, normal(2.16, 0.10), M("plastic_black"), 20)
    p.sweep_tube("elt_whip", [foot + (0.03 * t, 0.012 + 0.27 * t, 0.16 * t ** 1.6) for t in np.linspace(0, 1, 7)], list(np.linspace(0.0028, 0.0014, 7)), M("plastic_black"), 8)
    # Below: the transponder's blade, the DME's stub, and the ADF's fairing.
    down = (0.0, -1.0, 0.0)
    blade(p, "transponder", skin(0.98, 0.93), down, aft, 0.075, 0.060, 0.09, 0.030, M("plastic_black"))
    blade(p, "marker", skin(1.42, -0.95), down, aft, 0.060, 0.050, 0.10, 0.022, M("plastic_ivory"))
    middle = np.array(skin(0.10, 1.0))
    hull = [[middle + (0.075 * s * math.sin(t), 0.004 - 0.036 * s * (1 + math.cos(t)) / 2 - 0.002, z) for t in np.linspace(-math.pi, math.pi, 25)[:-1]]
            for z, s in ((-0.17, 0.05), (-0.165, 0.35), (-0.145, 0.65), (-0.10, 0.90), (-0.04, 1.0), (0.04, 0.97), (0.12, 0.72), (0.18, 0.35), (0.20, 0.05))]
    p.loft("adf", hull, M("plastic_ivory"))


def strut_roots(p):
    """The cuff each wing strut grows out of."""
    for side in (-1, 1):
        x, y, z = f.STRUT_FOOT
        foot = np.array([f.CX + side * x, y, z])
        top = np.array(f.wing_point(side, f.STRUT_TOP_D, f.STRUT_TOP_U, lower(f.STRUT_TOP_U)))
        along = (top - foot) / np.linalg.norm(top - foot)
        aft = np.array([0, 0, 1.0]) - along * along[2]
        aft /= np.linalg.norm(aft)
        across = np.cross(along, aft)
        rings = []
        for t, chord, thick in ((-0.050, 0.236, 0.128), (-0.036, 0.206, 0.106), (-0.018, 0.186, 0.092), (0.004, 0.171, 0.084), (0.024, 0.160, 0.080), (0.0262, 0.1585, 0.078), (0.025, 0.150, 0.070)):
            rings.append([foot + along * t + aft * (u - 0.40) * chord + across * w / 0.09 * thick for u, w in f.STAB_LOOP])
        # Its foot ends just inside the skin, short of the cabin's lining.
        rings = [[(f.CX + side * max(side * (x - f.CX), f.skin_x(z, y, -0.012)), y, z) for x, y, z in ring] for ring in rings]
        p.loft(f"strut_root_{side}", rings, M("white"))


def side_fittings(p, heads_):
    """The static port, the fresh-air scoops, the ground power door."""
    heads(p, "static_port", [(-0.790, f.v_at_y(-0.790, -0.385, -1))], 0.017, PORT, heads_, rise=0.0014, sides=28)
    for side in (-1, 1):
        at = Patch.beside(-0.800, -0.270, side)
        hood = []
        for x, s in ((0.050, 1.0), (0.030, 1.0), (0.0, 0.86), (-0.035, 0.55), (-0.060, 0.12)):
            hood.append([at(x * -side, 0.024 * (0.6 + 0.4 * s) * math.cos(t), -0.0006 + 0.017 * s * math.sin(t)) for t in np.linspace(0, math.pi, 13)])
        inside = [[np.array(q) * 0.93 + np.mean(r, 0) * 0.07 for q in r] for r in hood[:3]]
        p.loft(f"fresh_air_{side}", hood, M("white"), closed_ring=False, caps=False, closed_volume=False)
        p.loft(f"fresh_air_inside_{side}", [hood[0], *inside], M("rubber"), closed_ring=False, caps=False, closed_volume=False)
        p.add_mesh(f"fresh_air_dark_{side}", inside[1], [tuple(range(13))], M("black"), smooth=False)
    power = Patch.beside(-0.855, -0.665, -1)
    slab(p, "ground_power", power, bar(0.052, 0.040, 0.010), -0.0005, 0.0016, M("white"), 0.0008)
    heads(p, "ground_power_latches", [(power.a + s * 0.038, power.v) for s in (-1, 1)], 0.0065, LATCH, heads_, rise=0.0024, sides=14)


def script(p):
    """The type's name on either side of the cowl."""
    c = Canvas("script", 0.46, 0.060, 2400, WHITE, 0.27)
    c.text("SKYHAWK", -0.222, 0.001, 0.036, align="left", font="Barlow-SemiBold", stretch=1.32, color=NAVY)
    c.text("SP", 0.222, 0.001, 0.036, align="right", font="Barlow-SemiBold", stretch=1.32, color=ACCENT)
    for side in (-1, 1):
        at = Patch.beside(-1.36, -0.335, side)
        nx, ny = 24, 6
        grid = [(c.width * (i / nx - 0.5), c.height * (j / ny - 0.5)) for j in range(ny + 1) for i in range(nx + 1)]
        faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)]
        p.add_mesh(f"script_{side}", [at(x, y, 0.0006 if abs(x) < 0.99 * c.width / 2 and abs(y) < 0.99 * c.height / 2 else -0.0006) for x, y in grid], faces, c.material(), uvs=[c.uv(*q) for q in grid],
                   normals=[normal(at.a - side * x, at.v - side * y / girth(at.a)) for x, y in grid])


def exterior():
    p = Part("exterior")
    loops, heads_ = places(), hardware()
    shell(p, loops, skin_paint(loops))
    windows(p, loops, heads_)
    door_fittings(p, loops, heads_)
    cowling(p, loops, heads_)
    side_fittings(p, heads_)
    antennas(p)
    strut_roots(p)
    script(p)
    return p


def parts():
    return {"exterior": exterior}
