"""The Cessna 172's shape: every number two modules have to agree on.

The cockpit frame, in metres: +X the pilot's right, +Y up, +Z aft (the nose is
-Z), the pilot's eye at the origin. The aircraft's centreline is x = CX.

What works the controls (crates/flight-app/src/hands.rs) and the flight model
(crates/flight-core/src/level.rs) know some of these places too: those marked
FIXED cannot move without them.
"""
import math
from functools import lru_cache

import numpy as np

CX = 0.23                     # FIXED: the centreline.
SEAT_X = (0.0, 0.52)          # FIXED: the pilot's and the co-pilot's.
FLOOR_Y = -0.86
CEILING_Y = 0.285             # The headliner, on the centreline.
GROUND_Y = -1.35              # FIXED: where the wheels stand.
REGISTRATION = "OE-KSF"

# --- The panel -------------------------------------------------------------
PANEL_Z = -0.58               # FIXED: its front face; knobs stand aft of it.
PANEL_TOP = -0.14
PANEL_BOTTOM = -0.50
GAUGE_R = 0.040               # A 3 1/8 inch instrument's dial.
SMALL_R = 0.028               # A 2 1/4 inch one's.
GAUGE_X = (-0.095, 0.0, 0.095)
GAUGE_Y = (-0.205, -0.297)
TACH = (-0.095, -0.389)
STACK_X = 0.3225              # The radio stack, a standard 6 1/4 inches wide
STACK_HALF_WIDTH = 0.0875     # in its rails.
STACK_TOP = -0.158
STACK_BOTTOM = -0.412
NAV_X = 0.190                 # The two nav indicators, between six-pack and stack.
ENGINE_X = -0.198             # The column of small twin gauges, left.
ENGINE_Y = (-0.187, -0.251, -0.315, -0.379)

YOKE_Y, YOKE_Z = -0.395, -0.36        # FIXED: the hub, x from SEAT_X.
YOKE_GRIP = (0.165, 0.03, 0.02)       # FIXED: a grip's middle from the hub.
THROTTLE = (0.23, -0.455)             # FIXED
MIXTURE = (0.31, -0.455)              # FIXED
PLUNGER_TRAVEL = 0.085                # FIXED: aft, 0 pushed in.
FLAPS = (0.39, -0.455)                # FIXED: the lever's hinge.
TRIM = (0.19, -0.58, -0.46)           # FIXED: the wheel's axle, along X.
MASTER = (-0.22, -0.465)              # FIXED: the red rocker.
KEY = (-0.15, -0.465)                 # FIXED: the ignition.
PEDAL_Y, PEDAL_Z, PEDAL_TRAVEL = -0.74, -0.62, 0.035
PEDAL_X = 0.09                        # Either side of a seat's middle.
PEDESTAL = (0.150, 0.350, -0.400)     # The pedestal's left, right and aft face.
COMPASS = (0.23, 0.165, -0.335)       # The magnetic compass, hung from the
                                      # windshield's header: the card's middle.

# --- The cabin's lining ----------------------------------------------------
SKIN_THICK = 0.003                    # The skin's sheet, inward of offset 0.
LINING = -0.022                       # The lining's face toward the cabin, as an
                                      # `offset` of the skin. The panel, the
                                      # glareshield and the floor end on it.
# The glareshield over the panel: its aft lip and its front, at the windshield.
GLARE_LIP_Z, GLARE_LIP = -0.500, (-0.104, -0.120)      # top and underside
GLARE_FRONT_Z, GLARE_FRONT_Y = -0.612, -0.122

# --- The fuselage ----------------------------------------------------------
# z, half width, top, bottom, and how square the upper and the lower half are
# (a superellipse's exponent: 2 an ellipse, more a rounder box).
STATIONS = np.array([
    (-1.955, 0.215, -0.222, -0.598, 2.4, 2.4),
    (-1.900, 0.288, -0.204, -0.655, 2.6, 2.5),
    (-1.700, 0.372, -0.186, -0.730, 2.8, 2.6),
    (-1.400, 0.430, -0.172, -0.790, 3.1, 2.8),
    (-1.050, 0.476, -0.160, -0.836, 3.6, 3.0),
    (-0.720, 0.506, -0.150, -0.862, 4.3, 3.2),
    (-0.640, 0.512, -0.140, -0.867, 4.5, 3.3),
    (-0.560, 0.517, -0.072, -0.871, 4.5, 3.4),
    (-0.420, 0.523, 0.098, -0.876, 4.4, 3.5),
    (-0.290, 0.527, 0.252, -0.879, 4.3, 3.6),
    (-0.215, 0.528, 0.316, -0.880, 4.2, 3.6),
    (-0.100, 0.528, 0.333, -0.880, 4.2, 3.6),
    (0.500, 0.528, 0.334, -0.880, 4.2, 3.6),
    (1.080, 0.521, 0.331, -0.866, 4.0, 3.5),
    (1.280, 0.508, 0.312, -0.842, 3.8, 3.4),
    (1.600, 0.474, 0.216, -0.790, 3.4, 3.2),
    (1.930, 0.430, 0.112, -0.722, 3.0, 3.0),
    (2.400, 0.366, 0.098, -0.624, 2.7, 2.7),
    (3.200, 0.262, 0.106, -0.455, 2.4, 2.4),
    (4.000, 0.172, 0.118, -0.292, 2.2, 2.2),
    (4.700, 0.102, 0.126, -0.150, 2.0, 2.0),
    (5.200, 0.056, 0.120, -0.036, 2.0, 2.0),
    (5.330, 0.030, 0.108, 0.012, 2.0, 2.0),
])
NOSE_Z, TAIL_Z = float(STATIONS[0, 0]), float(STATIONS[-1, 0])
FIREWALL_Z = -0.98


def monotone(xs, ys, x):
    """A smooth curve through the points that never overshoots them (PCHIP)."""
    h, d = np.diff(xs), np.diff(ys) / np.diff(xs)
    m = np.empty(len(xs))
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (a + b) / (a / d[i - 1] + b / d[i])
    x = np.clip(x, xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(h) - 1)
    t = (x - xs[i]) / h[i]
    return ((1 + 2 * t) * (1 - t) ** 2 * ys[i] + t * (1 - t) ** 2 * h[i] * m[i]
            + t * t * (3 - 2 * t) * ys[i + 1] + t * t * (t - 1) * h[i] * m[i + 1])


def station(z):
    """(half width, top, bottom, upper exponent, lower exponent) at `z`."""
    return tuple(float(monotone(STATIONS[:, 0], STATIONS[:, k], z)) for k in range(1, 6))


@lru_cache(maxsize=20000)
def _section(z, offset):
    hw, top, bottom, n_up, n_down = station(z)
    cy, hh = 0.5 * (top + bottom), 0.5 * (top - bottom)
    th = np.linspace(0.0, math.pi, 361)       # top centre to bottom centre
    s, c = np.sin(th), np.cos(th)
    n = np.where(c >= 0, n_up, n_down)
    x = hw * np.abs(s) ** (2 / n)
    y = cy + hh * np.sign(c) * np.abs(c) ** (2 / n)
    x[0] = x[-1] = 0.0
    if offset:
        tx, ty = np.gradient(x), np.gradient(y)
        length = np.maximum(np.hypot(tx, ty), 1e-12)
        # Out of the half section, going down its right side.
        x, y = x - ty / length * offset, y + tx / length * offset
        x[0] = x[-1] = 0.0
        x = np.maximum(x, 0.0)
    girth = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    return x, y, girth / girth[-1], float(girth[-1])


def skin(z, v, offset=0.0):
    """The point of the fuselage's skin at `z`, `v` of the way round it: 0 the
    top centreline, positive down the right side and negative down the left,
    +-1 the bottom centreline, even along the girth. `offset` metres out of it
    (negative: inside, for what lines the cabin)."""
    x, y, along, _ = _section(round(float(z), 5), offset)
    a = min(abs(v), 1.0)
    return (CX + math.copysign(float(np.interp(a, along, x)), v), float(np.interp(a, along, y)), float(z))


def half_girth(z, offset=0.0):
    """Metres round the skin from v = 0 to v = 1."""
    return _section(round(float(z), 5), offset)[3]


def v_at_y(z, y, side=1.0, offset=0.0):
    """The `v` at which the skin's `side` (+1 right, -1 left) is `y` high."""
    _, ys, along, _ = _section(round(float(z), 5), offset)
    return side * float(np.interp(-y, -ys, along))


def v_at_x(z, x, offset=0.0):
    """The `v` at which the skin's upper side is `x` metres off the centreline
    (signed), up to its widest."""
    xs, _, along, _ = _section(round(float(z), 5), offset)
    widest = int(np.argmax(xs))
    return math.copysign(float(np.interp(abs(x), xs[:widest + 1], along[:widest + 1])), x)


def skin_x(z, y, offset=0.0):
    """How far off the centreline the skin is, `y` high."""
    return abs(skin(z, v_at_y(z, y, 1.0, offset), offset)[0] - CX)


# --- Openings --------------------------------------------------------------
# Each a loop on the skin, as (z, v). The skin is cut along it and the cabin's
# lining and trim run up to it: both take it from here.
def rounded(corners, radius, steps=7):
    """The polygon's corners rounded, each by `radius` or by its own."""
    radii = radius if isinstance(radius, (list, tuple)) else [radius] * len(corners)
    points = [np.array(c, float) for c in corners]
    out = []
    for i, p in enumerate(points):
        a, b = points[i - 1] - p, points[(i + 1) % len(points)] - p
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        a, b = a / la, b / lb
        half = 0.5 * math.acos(float(np.clip(a @ b, -1, 1)))
        cut = min(radii[i] / math.tan(half), 0.48 * la, 0.48 * lb)
        for k in range(steps + 1):
            t = k / steps
            out.append((1 - t) ** 2 * (p + a * cut) + 2 * t * (1 - t) * p + t * t * (p + b * cut))
    return [tuple(map(float, q)) for q in out]


def dense(loop, step=0.03):
    """The closed loop with points no further apart than `step`."""
    out = []
    for a, b in zip(loop, loop[1:] + loop[:1]):
        n = max(1, math.ceil(math.dist(a, b) / step))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    return out


# Seen from the side, (z, y).
DOOR_WINDOW_SIDE = rounded([(-0.558, -0.292), (0.360, -0.292), (0.360, 0.212), (-0.234, 0.212)], [0.05, 0.05, 0.06, 0.05])
REAR_WINDOW_SIDE = rounded([(0.462, -0.280), (1.130, -0.262), (1.020, 0.198), (0.462, 0.212)], [0.05, 0.07, 0.08, 0.05])
DOOR_SIDE = rounded([(-0.592, -0.790), (0.330, -0.790), (0.412, -0.560), (0.412, 0.262), (-0.258, 0.262), (-0.592, -0.250)],
                    [0.06, 0.08, 0.10, 0.05, 0.05, 0.06])
BAGGAGE_DOOR_SIDE = rounded([(1.230, -0.560), (1.640, -0.540), (1.610, -0.170), (1.230, -0.160)], 0.045)   # left only


def from_side(loop, side, step=0.03):
    return [(z, v_at_y(z, y, side)) for z, y in dense(loop, step)]


def door_window(side):
    return from_side(DOOR_WINDOW_SIDE, side)


def rear_window(side):
    return from_side(REAR_WINDOW_SIDE, side)


def windshield():
    """Wrapped about the front, from the cowl deck to the wing."""
    low = [(-0.545 - 0.085 * (1 - (k / 10) ** 2), k / 10 * v_at_y(-0.545, -0.128)) for k in range(-10, 11)]
    high = [(-0.243, k / 10 * v_at_y(-0.243, 0.232)) for k in range(10, -11, -1)]
    return dense([p for p in low] + [p for p in high], 0.03)


def rear_windshield():
    """Behind the wing, down onto the tailcone."""
    front = [(1.330, k / 8 * v_at_x(1.330, 0.425)) for k in range(-8, 9)]
    back = [(1.900 + 0.03 * (1 - (k / 8) ** 2), k / 8 * v_at_x(1.900, 0.285)) for k in range(8, -9, -1)]
    return dense(front + back, 0.03)


# --- Wing, tailplane and fin -----------------------------------------------
# A section is a closed loop of (share of the chord, height in chords), from
# the leading edge over the top and back below.
def naca4(n=20, m=0.0, p=0.4, t=0.12):
    us = [0.5 * (1.0 - math.cos(math.pi * i / (n - 1))) for i in range(n)]

    def camber(u):
        if m == 0.0:
            return 0.0
        return m / p ** 2 * (2 * p * u - u * u) if u < p else m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * u - u * u)

    def half(u):
        return 5 * t * (0.2969 * math.sqrt(u) - 0.1260 * u - 0.3516 * u * u + 0.2843 * u ** 3 - 0.1036 * u ** 4)

    return [(u, camber(u) + half(u)) for u in us] + [(u, camber(u) - half(u)) for u in reversed(us[1:-1])]


WING_LOOP = naca4(24, 0.024, 0.4, 0.12)        # NACA 2412
STAB_LOOP = naca4(18, 0.0, 0.4, 0.09)
FIN_LOOP = naca4(18, 0.0, 0.4, 0.09)
WING_ALPHA, WING_DIHEDRAL = math.radians(1.5), math.radians(1.73)
WING_Y, WING_LE_Z = 0.36, -0.30                # The leading edge at the root.
WING_TIP = 5.50                                # FIXED: half the span.
WING_BREAK = 2.58                              # The chord is even up to here.
FLAP_HINGE, FLAP_SPAN = 0.72, (0.56, 2.62)     # Share of the chord ahead of it;
AILERON_HINGE, AILERON_SPAN = 0.77, (2.66, 5.02)   # metres from the centreline.
STAB_Y, STAB_TIP = 0.115, 1.72
ELEVATOR_HINGE, ELEVATOR_SPAN = 0.60, (0.10, 1.60)
FIN_LOW, FIN_TOP = 0.09, 1.36
RUDDER_HINGE, RUDDER_SPAN = 0.62, (0.16, 1.28)     # heights
STRUT_FOOT = (0.505, -0.735, -0.460)           # From the centreline, right side.
STRUT_TOP_D, STRUT_TOP_U = 2.48, 0.20          # On the wing's underside.


def wing_chord(d):
    """Without the tip cap's rounding, which is its own."""
    return 1.625 if d <= WING_BREAK else 1.625 + (1.13 - 1.625) * (d - WING_BREAK) / (WING_TIP - WING_BREAK)


def wing_point(side, d, u, v):
    """The point `u`, `v` (in chords) of the section `d` metres out on `side`
    (-1 left). The taper is taken half from either edge."""
    c = wing_chord(d)
    un, vn = u * c, v * c
    dy = vn * math.cos(WING_ALPHA) - un * math.sin(WING_ALPHA)
    dz = un * math.cos(WING_ALPHA) + vn * math.sin(WING_ALPHA)
    return (CX + side * d - side * dy * math.sin(WING_DIHEDRAL),
            WING_Y + math.tan(WING_DIHEDRAL) * d + dy * math.cos(WING_DIHEDRAL),
            WING_LE_Z + 0.35 * (1.625 - c) + dz)


def stab_chord(d):
    return 0.92 - 0.32 * d / STAB_TIP


def stab_point(side, d, u, v):
    c = stab_chord(d)
    return (CX + side * d, STAB_Y + v * c, 4.16 + 0.20 * d / STAB_TIP + u * c)


def fin_point(_side, y, u, v):
    t = (y - FIN_LOW) / (FIN_TOP - FIN_LOW)
    front, back = 4.02 + 0.80 * t, 5.02 + 0.38 * t
    return (CX + v * (back - front), y, front + u * (back - front))


def clip_loop(loop, c, ahead):
    """The section cut at chord share `c`: the part ahead of it, or aft."""
    keep = (lambda q: q[0] <= c) if ahead else (lambda q: q[0] >= c)
    out = []
    for a, b in zip(loop, loop[1:] + loop[:1]):
        if keep(a):
            out.append(a)
        if keep(a) != keep(b):
            t = (c - a[0]) / (b[0] - a[0])
            out.append((c, a[1] + t * (b[1] - a[1])))
    return out


# Each control surface: its section's point, side, span, loop and hinge.
SURFACES = {
    "flap-l": (wing_point, -1.0, FLAP_SPAN, WING_LOOP, FLAP_HINGE),
    "flap-r": (wing_point, 1.0, FLAP_SPAN, WING_LOOP, FLAP_HINGE),
    "aileron-l": (wing_point, -1.0, AILERON_SPAN, WING_LOOP, AILERON_HINGE),
    "aileron-r": (wing_point, 1.0, AILERON_SPAN, WING_LOOP, AILERON_HINGE),
    "elevator-l": (stab_point, -1.0, ELEVATOR_SPAN, STAB_LOOP, ELEVATOR_HINGE),
    "elevator-r": (stab_point, 1.0, ELEVATOR_SPAN, STAB_LOOP, ELEVATOR_HINGE),
    "rudder": (fin_point, 1.0, RUDDER_SPAN, FIN_LOOP, RUDDER_HINGE),
}


def hinge(name):
    """Where a surface turns: a point of its hinge line at its inner end, and
    the line's direction, pointing right (the rudder's up), so that a positive
    turn moves the trailing edge down (right)."""
    point, side, span, loop, c = SURFACES[name]
    cut = [v for u, v in clip_loop(loop, c, True) if abs(u - c) < 1e-9]
    v = sum(cut) / len(cut)
    a, b = (np.array(point(side, s, c, v)) for s in span)
    axis = (b - a) / np.linalg.norm(b - a)
    if axis[1 if name == "rudder" else 0] < 0:
        axis = -axis
    return tuple(map(float, a)), tuple(map(float, axis))


# --- Propeller, wheels and lights ------------------------------------------
PROP_HUB = (CX, -0.405, -1.992)                # FIXED
PROP_BLADE_Z = -0.050                          # FIXED: the blades, from the hub.
PROP_REACH = 0.780                             # FIXED: clear of the ground.
PROP_FIRST_BLADE = math.radians(38.0)          # FIXED: up from the right.
MAIN_WHEEL = (1.25, -1.148, 0.50)              # From the centreline, right side.
MAIN_WHEEL_R = 0.208
NOSE_WHEEL = (0.0, -1.174, -1.60)
NOSE_WHEEL_R = 0.180
