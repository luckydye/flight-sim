"""The instrument panel: its plates, dials, needles, switches and placards, and
the magnetic compass over it.

Everything flat is painted: the plates on one canvas (`plate_canvas`), each big
dial on its own (`DIALS`), small print together on one more (`Sheet`). Radii
and depths are metres; depths are from the plates' front, + toward the pilot.
"""
import math
from functools import lru_cache

import numpy as np
from mathutils import Matrix, Vector

from . import frame as f
from .materials import ARC_GREEN, ARC_RED, ARC_YELLOW, BUG, DIAL, PANEL, PRINT, M
from .paint import (Canvas, arc, box, circle, line, make_image, material, noise, normals_from, outlined, polygon, tick)
from .part import Part, basis_around_axis

Z = f.PANEL_Z
TURN = math.tau
SANS, WIDE = "BarlowCondensed-SemiBold", "Barlow-SemiBold"

# --- Where things are ------------------------------------------------------
# The lining's upper corner cuts into the column frame.py gives: it stands this
# much further in and lower, clear of the corner and of the airspeed's bezel.
ENGINES = [(f.ENGINE_X + 0.022, y - 0.008) for y in f.ENGINE_Y]
ASI, AI, ALT = [(x, f.GAUGE_Y[0]) for x in f.GAUGE_X]
TC, HI, VSI = [(x, f.GAUGE_Y[1]) for x in f.GAUGE_X]
NAVS = [(f.NAV_X, y) for y in f.GAUGE_Y]
CLOCK = (0.095, -0.389)
STACK = (f.STACK_X - f.STACK_HALF_WIDTH, f.STACK_BOTTOM, f.STACK_X + f.STACK_HALF_WIDTH, f.STACK_TOP)

VIEW, SMALL_VIEW = f.GAUGE_R - 0.0007, f.SMALL_R - 0.0005       # What a bezel leaves open.
BEZEL, NAV_BEZEL, SMALL_BEZEL = 0.0445, 0.0430, 0.0315
WALL = 0.0024                                                   # From the opening to the hole in the plate.
DIAL_Z = -0.0085
SPINDLE = 0.004                                                 # A twin gauge's two, off its middle.
BIG = [(ASI, BEZEL), (AI, BEZEL), (ALT, BEZEL), (TC, BEZEL), (HI, BEZEL), (VSI, BEZEL), (f.TACH, BEZEL), *((n, NAV_BEZEL) for n in NAVS)]
SMALL = [*ENGINES, CLOCK]

KNOB_OFF = 0.0335           # A bezel's knob stands in its corner, in a screw's place.
KNOBS = {                   # place: (radius, height, face)
    (ALT[0] - KNOB_OFF, ALT[1] - KNOB_OFF): (0.0062, 0.011, None),
    (HI[0] - KNOB_OFF, HI[1] - KNOB_OFF): (0.0060, 0.011, "push"),
    (AI[0] + KNOB_OFF, AI[1] - KNOB_OFF): (0.0055, 0.010, None),
    **{(x - KNOB_OFF, y - KNOB_OFF): (0.0066, 0.011, "obs") for x, y in NAVS},
}
DIMMERS = {(-0.236, -0.318): "PANEL LT", (-0.236, -0.366): "RADIO LT"}

SWITCH_Y, SWITCH_HALF = -0.4455, (0.0060, 0.0095)
SWITCHES = [(-0.0630 + 0.0178 * i, name, on) for i, (name, on) in enumerate((
    ("FUEL PUMP", False), ("BCN", True), ("LAND", False), ("TAXI", False), ("NAV", True), ("STROBE", True), ("PITOT HT", False)))]
AVIONICS = (0.0800, SWITCH_Y)
MASTER_HALF = (0.0170, 0.0110)
BREAKER_Y = -0.4810
BREAKERS = [(-0.1060 + 0.0180 * i, name, amps) for i, (name, amps) in enumerate((
    ("ALT FLD", 5), ("WARN", 5), ("INST", 5), ("FUEL PUMP", 15), ("BCN", 10), ("LAND LT", 15), ("TAXI LT", 15), ("NAV LT", 10),
    ("STROBE", 10), ("PITOT HT", 10), ("PANEL LT", 5), ("FLAP", 10), ("TURN CO", 5), ("NAV/COM 1", 10), ("NAV/COM 2", 10), ("XPNDR", 5), ("AUDIO", 5)))]
STATIC_AIR = (0.1380, -0.4500)
PULLS = {STATIC_AIR: "ALT STATIC AIR", (0.4500, -0.4600): "CABIN HT", (0.4830, -0.4600): "CABIN AIR"}

VENT, VENT_R = (0.6420, -0.1960), 0.0235
DOOR, DOOR_HALF = (0.5930, -0.2990), (0.1120, 0.0550)
OUTLET = (0.4465, -0.3270)
JACKS = {(0.5900, -0.4520): "PHONE", (0.6150, -0.4520): "MIC"}
PLACARDS = {                # cell: its middle
    "annunciator": (0.1425, -0.1500), "registration": (-0.0475, -0.1500), "limits": (f.NAV_X, -0.3790),
    "hobbs": (0.4480, -0.1880), "elt": (0.4465, -0.2620), "manoeuvres": (0.5450, -0.1880), "no smoking": (0.6550, -0.3990),
}


# ---------------------------------------------------------------------------
# Shapes in metal
# ---------------------------------------------------------------------------
def offset(loop, d):
    """The closed loop moved `d` to its left: inward if it runs anticlockwise."""
    a = np.array(loop, float)
    e0, e1 = a - np.roll(a, 1, 0), np.roll(a, -1, 0) - a
    n0, n1 = (np.stack([-e[:, 1], e[:, 0]], 1) / np.linalg.norm(e, axis=1, keepdims=True) for e in (e0, e1))
    m = n0 + n1
    return a + m * (2 * d / np.sum(m * m, 1, keepdims=True))


def round_loop(x, y, r, sides):
    return [(x + r * math.cos(TURN * i / sides), y + r * math.sin(TURN * i / sides)) for i in range(sides)]


def rect(x, y, hx, hy, r, steps=4):
    return f.rounded([(x - hx, y - hy), (x + hx, y - hy), (x + hx, y + hy), (x - hx, y + hy)], r, steps)


def flat(u, v, w):
    """How a prism stands: on the plates, `w` toward the pilot."""
    return u, v, Z + w


def turned(p, label, profile, center, mat, sides=48, axis=(0, 0, 1), cap=False):
    """A thing off the lathe. `profile` of (radius, height) runs up the outside
    and over the top; edges sharper than 35 degrees stay sharp. `cap` closes
    its end."""
    c = Vector(center)
    a, u, v = basis_around_axis(axis)
    q = np.array(profile, float)
    d = np.diff(q, axis=0)
    n = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)
    around = [u * math.cos(TURN * i / sides) + v * math.sin(TURN * i / sides) for i in range(sides)]
    verts, normals, faces = [], [], []

    def row(point, normal):
        for out in around:
            verts.append(tuple(c + a * point[1] + out * point[0]))
            normals.append(tuple((a * normal[1] + out * normal[0]).normalized()))
        return len(verts) - sides

    def meets(i, j):
        return 0 <= i and j < len(n) and n[i] @ n[j] > math.cos(math.radians(35))

    for k in range(len(d)):
        low = row(q[k], n[k] + n[k - 1] if meets(k - 1, k) else n[k])
        high = row(q[k + 1], n[k] + n[k + 1] if meets(k, k + 1) else n[k])
        faces += [(low + i, low + (i + 1) % sides, high + (i + 1) % sides, high + i) for i in range(sides)]
    if cap:
        end = row(q[-1], (0.0, 1.0))
        faces.append(tuple(range(end, end + sides)))
    return p.add_mesh(label, verts, faces, mat, normals=normals)


def prism(p, label, loop, w0, w1, mat, bevel=0.0, place=flat, hole=None):
    """The loop drawn out from `w0` to `w1`; with a `hole` of as many points,
    a frame."""
    n = len(loop)
    rows = [(loop, w0), (loop, w1)] + ([(hole, w1), (hole, w0)] if hole is not None else [])
    verts = [place(u, v, w) for points, w in rows for u, v in points]
    if hole is None:
        faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
        pairs = [(0, 1)]
    else:
        faces, pairs = [], [(0, 1), (1, 2), (2, 3), (3, 0)]
    faces += [(a * n + i, a * n + (i + 1) % n, b * n + (i + 1) % n, b * n + i) for a, b in pairs for i in range(n)]
    return p.add_mesh(label, verts, faces, mat, smooth=bevel > 0, bevel=bevel, closed=True)


def tube(p, label, path, r, mat, sides=10):
    return p.sweep_tube(label, path, [r] * len(path), mat, sides=sides)


def knob(p, label, place, r, height, mat, flutes=14):
    """A fluted knob on its skirt."""
    x, y = place
    turned(p, label + "_skirt", [(r + 0.0012, 0.0), (r + 0.0012, 0.0010), (r + 0.0006, 0.0016), (r - 0.0008, 0.0016)], (x, y, Z), mat, 40)
    p.revolve(label, [(r, 0.0016), (r, height - 0.0012), (r - 0.0004, height - 0.0004), (r - 0.0012, height)], (x, y, Z), (0, 0, 1), mat,
              sides=flutes * 4, radial_fn=lambda k, th: 1 - 0.035 * (1 + math.cos(flutes * th)) * (k < 2))


# ---------------------------------------------------------------------------
# The sheet of small print
# ---------------------------------------------------------------------------
class Sheet(Canvas):
    """Small faces side by side on one canvas, each a cell painted about its
    own middle and shown wherever it belongs."""
    CELLS = {"annunciator": (0.092, 0.0100), "clock": (0.056, 0.056), "limits": (0.064, 0.040), "hobbs": (0.040, 0.026),
             "elt": (0.028, 0.0375), "manoeuvres": (0.080, 0.038), "registration": (0.034, 0.0085), "no smoking": (0.058, 0.0110),
             "steer": (0.050, 0.0168), "push": (0.012, 0.012), "obs": (0.012, 0.012),
             **{f"amps {a}": (0.0088, 0.0088) for a in (5, 10, 15)}}
    WIDTH, HEIGHT, GAP = 0.208, 0.110, 0.0012

    def __init__(self):
        super().__init__("panel-print", self.WIDTH, self.HEIGHT, 5400, color=DIAL, rough=0.55)
        self.at = {}
        x = y = tall = 0.0
        for name, (w, h) in sorted(self.CELLS.items(), key=lambda c: -c[1][1]):
            if x + w > self.WIDTH:
                x, y, tall = 0.0, y + tall + self.GAP, 0.0
            self.at[name] = (x + w / 2 - self.WIDTH / 2, self.HEIGHT / 2 - y - h / 2)
            x, tall = x + w + self.GAP, max(tall, h)
            assert y + h <= self.HEIGHT + 1e-9, name
        self.paint()

    def write(self, cell, body, x, y, size, color=PRINT, **kw):
        cx, cy = self.at[cell]
        self.text(body, cx + x, cy + y, size, color=color, **kw)

    def block(self, cell, x, y, hx, hy, r=0.0, soft=0.0, **paint):
        cx, cy = self.at[cell]
        self.fill(box(cx + x, cy + y, hx, hy, r), soft, **paint)

    def paint(self):
        lamps = [("L LOW FUEL R", ARC_YELLOW), ("OIL PRESS", ARC_RED), ("L VAC R", ARC_YELLOW), ("VOLTS", ARC_RED)]
        for i, (name, color) in enumerate(lamps):
            x = (i - 1.5) * 0.0225
            self.block("annunciator", x, 0, 0.0106, 0.0040, 0.0006, color="#1b1a19")
            # Unlit: the lens only just shows its colour.
            self.write("annunciator", name, x, 0, 0.0025, color=np.array([0.52, 0.44, 0.27]) if color == ARC_YELLOW else np.array([0.55, 0.25, 0.22]))
        self.write("registration", f.REGISTRATION, 0, 0, 0.0052, font=WIDE)

        for y, h in ((0.0082, 0.0062), (-0.0062, 0.0050)):
            self.block("clock", 0, y, 0.0165, h, 0.001, color="#050506")
            self.block("clock", 0, y, 0.0157, h - 0.0008, 0.0006, color="#8c9484")
        self.write("clock", "15°C", 0, 0.0082, 0.0076, color="#191c18", font=WIDE)
        self.write("clock", "ET 00:00", 0, -0.0062, 0.0050, color="#191c18", font=WIDE)
        self.write("clock", "O.A.T.  VOLTS", 0, 0.0172, 0.0021)
        for x, name in ((-0.009, "SELECT"), (0.009, "CONTROL")):
            self.write("clock", name, x, -0.0136, 0.0018)

        def lines(cell, rows, size, step, top):
            for i, row in enumerate(rows):
                self.write(cell, row, 0, top - i * step, size)
        lines("limits", ("THE MARKINGS AND PLACARDS INSTALLED IN THIS", "AIRPLANE CONTAIN OPERATING LIMITATIONS WHICH",
                         "MUST BE COMPLIED WITH WHEN OPERATING THIS",
                         "AIRPLANE IN THE NORMAL CATEGORY. OTHER", "LIMITATIONS WHICH MUST BE COMPLIED WITH WHEN",
                         "OPERATING THIS AIRPLANE IN THIS CATEGORY OR IN", "THE UTILITY CATEGORY ARE CONTAINED IN THE",
                         "PILOT'S OPERATING HANDBOOK."), 0.0021, 0.0043, 0.0151)
        lines("manoeuvres", ("NORMAL CATEGORY: NO ACROBATIC MANEUVERS,", "INCLUDING SPINS, APPROVED.",
                             "FLIGHT INTO KNOWN ICING CONDITIONS PROHIBITED.", "MANEUVERING SPEED  105 KIAS AT 2550 LBS",
                             "CERTIFIED FOR:  DAY - NIGHT - VFR - IFR"), 0.0026, 0.0068, 0.0136)
        self.write("no smoking", "NO SMOKING", 0, 0, 0.0056, font=WIDE)

        self.write("hobbs", "HOURS", 0, 0.0088, 0.0026)
        self.write("hobbs", "TOTAL FLIGHT TIME", 0, -0.0088, 0.0020)
        digits(self, *self.at["hobbs"], "18427", 0.0052, 0.0072)

        self.block("elt", 0, 0, 0.0132, 0.0180, 0.001, color="#a3231d")
        self.write("elt", "ELT", 0, 0.0152, 0.0036, font=WIDE)
        self.write("elt", "ON", 0, 0.0112, 0.0020)
        self.write("elt", "ARMED", 0, -0.0126, 0.0022)
        self.write("elt", "REMOTE", 0, -0.0160, 0.0020)

        # What the compass really shows for each heading.
        self.block("steer", 0, 0, 0.0246, 0.0081, 0.0004, color="#dcd7c6", rough=0.8)
        heads, steer = ("N", "30", "60", "E", "120", "150", "S", "210", "240", "W", "300", "330"), (1, 29, 58, 88, 119, 151, 181, 212, 242, 271, 300, 330)
        for half in (0, 1):
            y = 0.0055 - half * 0.0078
            for k, name in enumerate(("FOR", "STEER")):
                self.write("steer", name, -0.0236, y - k * 0.0030, 0.0019, color="#1a1a1a", align="left")
            for i in range(6):
                x = -0.0140 + i * 0.0068
                self.write("steer", heads[half * 6 + i], x, y, 0.0021, color="#1a1a1a")
                self.write("steer", f"{steer[half * 6 + i]:03d}", x, y - 0.0030, 0.0021, color="#28407c")
        for name, size in (("push", 0.0029), ("obs", 0.0033)):
            self.write(name, name.upper(), 0, 0, size)
        for a in (5, 10, 15):
            self.write(f"amps {a}", str(a), 0, 0, 0.0040, font=WIDE)

    def show(self, p, cell, center, half=None, rot=None):
        """The cell as a flat face about `center`, toward the pilot or turned."""
        hx, hy = half or [side / 2 for side in self.CELLS[cell]]
        cx, cy = self.at[cell]
        turn = rot or Matrix.Identity(3)
        corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        p.add_mesh(cell, [tuple(Vector(center) + turn @ Vector((u, v, 0))) for u, v in corners], [(0, 1, 2, 3)], self.material(),
                   smooth=False, uvs=[self.uv(cx + u, cy + v) for u, v in corners])

    def show_disc(self, p, cell, center, r, sides=32):
        cx, cy = self.at[cell]
        rim = round_loop(0, 0, r, sides)
        p.add_mesh(cell, [(center[0] + u, center[1] + v, center[2]) for u, v in rim], [tuple(range(sides))], self.material(),
                   smooth=False, uvs=[self.uv(cx + u, cy + v) for u, v in rim])

    def plaque(self, p, cell, center, mat, thick=0.0012):
        """The cell on a plate of its own, its edge chamfered."""
        x, y = center
        w, h = self.CELLS[cell]
        rows = [rect(x, y, w / 2, h / 2, 0.0008, 2), rect(x, y, w / 2, h / 2, 0.0008, 2), rect(x, y, w / 2 - 0.0005, h / 2 - 0.0005, 0.0006, 2)]
        n = len(rows[0])
        verts = [(u, v, Z + z) for row, z in zip(rows, (0.0, thick - 0.0005, thick)) for u, v in row]
        p.add_mesh(cell + "_edge", verts, [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in (0, 1) for i in range(n)], mat, smooth=False)
        cx, cy = self.at[cell]
        p.add_mesh(cell, [(u, v, Z + thick) for u, v in rows[2]], [tuple(range(n))], self.material(), smooth=False,
                   uvs=[self.uv(cx + u - x, cy + v - y) for u, v in rows[2]])


def digits(c, x, y, body, pitch, tall, last="#ece8dc"):
    """A counter's drums behind their window, the tenths on white."""
    n = len(body)
    c.fill(box(x, y, n * pitch / 2 + 0.0006, tall / 2 + 0.0006, 0.0006), color="#3c3e41")
    for i, digit in enumerate(body):
        u, tenth = x + (i - (n - 1) / 2) * pitch, i == n - 1
        c.fill(box(u, y, pitch / 2 - 0.00015, tall / 2), color=last if tenth else "#08090a")
        c.text(digit, u, y, tall * 0.66, color="#101113" if tenth else PRINT, font=WIDE)


# ---------------------------------------------------------------------------
# Dials
# ---------------------------------------------------------------------------
class Dial(Canvas):
    """A dial's face: matt black, darker toward the bezel that shades it."""

    def __init__(self, name, r, density=8200):
        super().__init__(name, 2 * r, 2 * r, density, color=DIAL, rough=0.62)
        self.r = r

    def say(self, body, x, y, size, color=PRINT, **kw):
        self.text(body, x, y, size, color=color, **kw)

    def marks(self, angles, r0, r1, width, color=PRINT, x=0.0):
        for a in angles:
            self.fill(tick(x, 0, a, r0, r1, width), color=color)

    def around(self, labels, r, size, x=0.0, font=WIDE, color=PRINT, upright=True):
        """`labels` of (angle, text), upright or with their feet to the middle."""
        for a, body in labels:
            self.say(body, x + math.sin(a) * r, math.cos(a) * r, size, color, font=font, turn=0.0 if upright else a)

    def done(self):
        x, y = self.grid()
        edge = np.clip((np.hypot(x, y) - self.r + 0.0035) / 0.0035, 0, 1)
        self.color *= (1 - 0.35 * edge ** 2)[..., None]
        return self


def sweep(low, high):
    """A scale's angle, even from -135 to 135 degrees."""
    return lambda v: math.radians(-135 + 270 * (v - low) / (high - low))


def dial_asi():
    c, a = Dial("dial-asi", VIEW), sweep(0, 200)
    for v0, v1, r0, r1, color in ((40, 85, 0.0315, 0.0334, "#f2f2ee"), (48, 129, 0.0337, 0.0362, ARC_GREEN), (129, 163, 0.0337, 0.0362, ARC_YELLOW)):
        c.fill(arc(0, 0, r0, r1, a(v0), a(v1)), color=color)
    c.marks([a(v) for v in range(0, 201, 5)], 0.0291, 0.0313, 0.00045)
    c.marks([a(v) for v in range(0, 201, 10)], 0.0279, 0.0313, 0.0008)
    c.marks([a(163)], 0.0279, 0.0366, 0.0014, ARC_RED)
    c.around([(a(v), str(v)) for v in range(0, 201, 20)], 0.0230, 0.0048)
    c.say("AIRSPEED", 0, 0.0105, 0.0032)
    c.say("KNOTS", 0, -0.0115, 0.0032)
    c.say("KIAS", 0, -0.0330, 0.0022, color="#a9a89f")
    return c.done()


def dial_altimeter():
    c = Dial("dial-altimeter", VIEW)
    c.marks([TURN * i / 50 for i in range(50)], 0.0335, 0.0366, 0.0005)
    c.marks([TURN * i / 10 for i in range(10)], 0.0314, 0.0366, 0.0011)
    c.around([(TURN * i / 10, str(i)) for i in range(10)], 0.0255, 0.0068)
    c.say("ALT", 0, 0.0145, 0.0036)
    c.say("100", -0.0105, 0.0098, 0.0021)
    c.say("FEET", -0.0105, 0.0070, 0.0021)
    c.say("1000 FEET", 0, -0.0125, 0.0022)
    c.say("CALIBRATED TO 20,000 FEET", 0, -0.0160, 0.0015, color="#a9a89f")
    # The Kollsman window: the pressure the scale is set to.
    c.fill(box(0.0190, 0, 0.0098, 0.0036, 0.0006), color="#74777a")
    c.fill(box(0.0190, 0, 0.0092, 0.0030, 0.0003), color="#050506")
    for i, value in enumerate(("29.8", "29.9", "30.0")):
        c.text(value, 0.0177 + (i - 1) * 0.0052, 0.0008, 0.0020, color=PRINT)
    for i in range(-7, 8):
        c.fill(line(0.0177 + i * 0.00104, -0.0030, 0.0177 + i * 0.00104, -0.0030 + (0.0014 if i % 5 == 0 else 0.0009), 0.0002), color=PRINT)
    c.fill(polygon([(0.0281, 0.0013), (0.0281, -0.0009), (0.0264, 0.0002)]), color=PRINT)
    c.say("IN. HG", 0.0177, -0.0052, 0.0015)
    return c.done()


TUBE_Y, MASK_TOP, MASK_Z = -0.0206, -0.0148, -0.0050         # The turn coordinator's lower half.


def dial_turn():
    c = Dial("dial-turn", VIEW)
    for side in (-1, 1):
        for turn in (90, 110):
            c.fill(tick(0, 0, math.radians(turn * side), 0.0290, 0.0374, 0.0024), color=PRINT)
        c.say("LR"[side > 0], 0.0258 * side, -0.0205, 0.0052, font=WIDE)
    c.say("D.C. ELEC.", 0, 0.0268, 0.0026)
    c.say("TURN COORDINATOR", 0, 0.0208, 0.0029)
    # The inclinometer's tube: pale, round, lit from above.
    x, y = c.grid()
    sag = TUBE_Y + x ** 2 / 0.50
    across = (y - sag) / 0.0043
    inside = np.clip(0.5 - (np.maximum(np.abs(y - sag) - 0.0043, np.abs(x) - 0.0172)) / c.texel, 0, 1)[..., None]
    c.fill((lambda u, v: np.maximum(np.abs(v - TUBE_Y - u ** 2 / 0.50) - 0.0048, np.abs(u) - 0.0184), (-0.0190, TUBE_Y - 0.0060, 0.0190, TUBE_Y + 0.0080)), color="#2e3133")
    tone = np.array([0.80, 0.83, 0.72]) * (0.80 - 0.22 * across - 0.26 * across ** 2)[..., None]
    c.color += (tone.astype(np.float32) - c.color) * inside.astype(np.float32)
    c.say("2 MIN.", 0, -0.0287, 0.0028)
    c.say("NO PITCH INFORMATION", 0, -0.0331, 0.0021)
    return c.done()


def dial_vsi():
    c = Dial("dial-vsi", VIEW)

    def a(v):
        return math.radians(-90 + 90 * v / 10)
    c.marks([a(v) for v in range(-20, 20)], 0.0328, 0.0364, 0.0006)
    c.marks([a(v) for v in range(-20, 20, 5)], 0.0306, 0.0364, 0.0012)
    c.around([(a(v), str(abs(v))) for v in (-15, -10, -5, 0, 5, 10, 15, 20)], 0.0255, 0.0062)
    c.say("VERTICAL SPEED", 0.0030, 0.0085, 0.0028)
    c.say("100 FEET PER MINUTE", 0.0030, -0.0088, 0.0022)
    c.say("UP", -0.0175, 0.0088, 0.0028)
    c.say("DN", -0.0175, -0.0088, 0.0028)
    for s in (-1, 1):
        c.fill(polygon([(-0.0193, 0.0117 * s), (-0.0157, 0.0117 * s), (-0.0175, 0.0145 * s)]), color=PRINT)
    return c.done()


def dial_tach():
    c, a = Dial("dial-tach", VIEW), sweep(0, 30)
    c.fill(arc(0, 0, 0.0336, 0.0362, a(21), a(27)), color=ARC_GREEN)
    c.marks([a(v) for v in range(0, 31)], 0.0303, 0.0333, 0.0006)
    c.marks([a(v) for v in range(0, 31, 5)], 0.0286, 0.0333, 0.0011)
    c.marks([a(27)], 0.0286, 0.0366, 0.0015, ARC_RED)
    c.around([(a(v), str(v)) for v in range(0, 31, 5)], 0.0235, 0.0058)
    c.say("RPM", 0, 0.0125, 0.0040)
    c.say("X 100", 0, 0.0075, 0.0028)
    c.say("HOURS", -0.0060, -0.0138, 0.0021)
    c.say("1/10", 0.0095, -0.0138, 0.0019)
    digits(c, 0, -0.0192, "42716", 0.0047, 0.0068)
    c.say("1 HR = 2400 RPM", 0, -0.0330, 0.0019, color="#a9a89f")
    return c.done()


CARD = [("N", 0), ("3", 30), ("6", 60), ("E", 90), ("12", 120), ("15", 150), ("S", 180), ("21", 210), ("24", 240), ("W", 270), ("30", 300), ("33", 330)]
NAV_FACE = 0.0272           # The nav indicators' middle, before their course card.


def dial_nav(name, title, glideslope):
    """A course deviation indicator, its course set to north."""
    c = Dial(name, VIEW)
    c.marks([math.radians(d) for d in range(0, 360, 5)], 0.0279, 0.0296, 0.0004)
    c.marks([math.radians(d) for d in range(0, 360, 10)], 0.0279, 0.0306, 0.0007)
    c.around([(math.radians(d), body) for body, d in CARD], 0.0332, 0.0038, upright=False)
    c.fill(circle(0, 0, NAV_FACE), color="#17191c")
    c.fill(outlined(circle(0, 0, NAV_FACE - 0.0003), 0.0006), color="#5a5d60")
    for s in (1, -1):
        c.fill(polygon([(-0.0021, 0.0222 * s), (0.0021, 0.0222 * s), (0, 0.0262 * s)]), color=ARC_YELLOW if s > 0 else PRINT)
    for i in range(1, 6):
        for s in (-1, 1):
            c.fill(circle(s * (0.0028 + 0.0034 * i), 0, 0.00075), color=PRINT)
            if glideslope:
                c.fill(circle(0, s * (0.0028 + 0.0034 * i), 0.00075), color=PRINT)
    c.fill(outlined(circle(0, 0, 0.0028), 0.0005), color=PRINT)
    windows = [("NAV", -0.0118, 0.0098, ARC_RED, PRINT), ("TO", 0.0118, 0.0098, "#e8e6da", "#15171a")]
    if glideslope:
        windows.append(("GS", -0.0118, -0.0098, ARC_RED, PRINT))
    for body, x, y, back, ink in windows:
        c.fill(box(x, y, 0.0045, 0.0028, 0.0004), color="#050506")
        c.fill(box(x, y, 0.0040, 0.0023), color=back)
        c.text(body, x, y, 0.0029, color=ink)
    c.say(title, 0.0112, -0.0098, 0.0021)
    return c.done()


def dial_attitude():
    """The mask round the attitude indicator's ball, with the bank scale."""
    c = Dial("dial-attitude", VIEW)
    c.fill(circle(0, 0, 0.0385), color="#1b1d20")
    for bank, r1, width in ((10, 0.0330, 0.0008), (20, 0.0330, 0.0008), (30, 0.0358, 0.0015), (60, 0.0358, 0.0015), (90, 0.0358, 0.0015)):
        c.marks([math.radians(bank * s) for s in (-1, 1)], APERTURE + 0.0009, r1, width)
    for s in (-1, 1):
        c.fill(polygon([(s * 0.0233 + dx, 0.0233 + dy) for dx, dy in ((-0.0011 * s, -0.0011), (0.0024 * s, 0.0004), (0.0004 * s, 0.0024))]), color=PRINT)
    c.fill(polygon([(-0.0026, 0.0365), (0.0026, 0.0365), (0, APERTURE + 0.0012)]), color=PRINT)
    return c.done()


APERTURE, MASK, BALL_R = 0.0290, -0.0072, 0.0440
SYMBOL = -0.0026                                 # The orange aircraft, just clear of the ball's front.
BALL_Z = SYMBOL - 0.0010 - BALL_R

# name: two scales of (low, high, small marks, labelled marks, [(from, to, colour)], red lines), then titles (body, x, y, size)
TWINS = {
    "fuel": (((0, 26, [2.5 * i for i in range(11)], {0: "0", 5: "5", 10: "10", 15: "15", 20: "20", 26: "26"}, [], [0]),) * 2,
             [("FUEL QTY", 0, 0.0205, 0.0029), ("L", -0.0060, 0.0135, 0.0034), ("R", 0.0060, 0.0135, 0.0034), ("U.S. GAL", 0, -0.0165, 0.0024), ("USABLE", 0, -0.0200, 0.0019)]),
    "egt": (((0, 12, range(13), {0: "", 3: "", 6: "", 9: "", 12: ""}, [], []), (0, 20, range(0, 21), {0: "0", 5: "5", 10: "10", 15: "15", 20: "20"}, [(0, 12, ARC_GREEN)], [])),
            [("EGT", -0.0068, 0.0185, 0.0029), ("°F", -0.0068, 0.0142, 0.0022), ("FUEL", 0.0062, 0.0195, 0.0024), ("FLOW", 0.0062, 0.0162, 0.0024), ("GPH", 0.0060, -0.0165, 0.0024),
             ("25°F", -0.0062, -0.0155, 0.0021), ("PER DIV", -0.0062, -0.0184, 0.0017)]),
    "oil": (((75, 250, range(75, 251, 25), {75: "", 100: "100", 150: "150", 200: "200", 250: "250"}, [(100, 245, ARC_GREEN)], [245]),
             (0, 115, range(0, 116, 5), {0: "0", 25: "25", 50: "50", 75: "75", 100: "100", 115: ""}, [(50, 90, ARC_GREEN)], [20, 115])),
            [("OIL", 0, 0.0205, 0.0032), ("TEMP", -0.0058, 0.0145, 0.0022), ("PRESS", 0.0060, 0.0145, 0.0022), ("°F", -0.0058, -0.0165, 0.0024), ("PSI", 0.0058, -0.0165, 0.0024)]),
    "vacuum": (((3, 7, [3 + 0.5 * i for i in range(9)], {3: "3", 4: "4", 5: "5", 6: "6", 7: "7"}, [(4.5, 5.5, ARC_GREEN)], []),
                (-60, 60, range(-60, 61, 10), {-60: "60", -30: "30", 0: "0", 30: "30", 60: "60"}, [], [])),
               [("VAC", -0.0068, 0.0185, 0.0029), ("IN. HG", -0.0066, 0.0147, 0.0019), ("AMP", 0.0056, 0.0175, 0.0027), ("+", 0.0070, 0.0122, 0.0030), ("-", 0.0085, -0.0125, 0.0034), ("SUCTION", 0, -0.0185, 0.0020)]),
}


def dial_twin(name):
    """Two scales back to back, each about its own spindle: low at 130 degrees
    from straight up, high at 50."""
    scales, titles = TWINS[name]
    c = Dial(f"dial-{name}", SMALL_VIEW)
    for side, (low, high, small, labelled, bands, reds) in zip((-1, 1), scales):
        def a(v):
            return side * math.radians(130 - 80 * (v - low) / (high - low))
        x = side * SPINDLE
        for v0, v1, color in bands:
            c.fill(arc(x, 0, 0.0166, 0.0186, *sorted((a(v0), a(v1)))), color=color)
        c.fill(arc(x, 0, 0.0187, 0.0190, *sorted((a(low), a(high)))), color=PRINT)
        c.marks([a(v) for v in small], 0.0166, 0.0190, 0.0004, x=x)
        c.marks([a(v) for v in labelled], 0.0154, 0.0192, 0.0008, x=x)
        c.marks([a(v) for v in reds], 0.0150, 0.0196, 0.0013, ARC_RED, x=x)
        c.around([(a(v), body) for v, body in labelled.items() if body], 0.0127, 0.0028, x=x)
    for body, x, y, size in titles:
        c.say(body, x, y, size)
    return c.done()


# ---------------------------------------------------------------------------
# The plates
# ---------------------------------------------------------------------------
def lining(side, low=f.PANEL_BOTTOM, high=f.PANEL_TOP, steps=30):
    """The lining's edge on the panel, from `low` up; closer where it curves."""
    ys = [high - (high - low) * (k / steps) ** 1.6 for k in range(steps, -1, -1)]
    return [(f.CX + side * f.skin_x(Z, y, f.LINING), y) for y in ys]


def outlines():
    """The three plates screwed on side by side: the pilot's, reaching over the
    radios; the pedestal's; the co-pilot's. Anticlockwise."""
    left, low, right, high = STACK
    top, bottom, gap = f.PANEL_TOP, f.PANEL_BOTTOM, 0.001
    seam0, seam1 = 0.1980, 0.4180
    pilot = [(seam0 - gap / 2, bottom), (seam0 - gap / 2, low + gap), (left, low + gap), (left, high), (right - gap, high), (right - gap, top)]
    middle = [(seam0 + gap / 2, bottom), (seam1 - gap / 2, bottom), (seam1 - gap / 2, low), (seam0 + gap / 2, low)]
    copilot = [(right, top), (right, low + gap), (seam1 + gap / 2, low + gap), (seam1 + gap / 2, bottom)]

    def soften(points, curve):
        return points_rounded(points + curve, [0.0012] * len(points) + [0.0] * len(curve))
    return {"pilot": soften(pilot, lining(-1)[::-1]), "middle": soften(middle, []), "copilot": soften(copilot, lining(1))}


def points_rounded(points, radii):
    """Rounds the corners that have a radius and keeps the rest as they are."""
    n, out = len(points), []
    for i, r in enumerate(radii):
        if r:
            out += f.rounded([points[i - 1], points[i], points[(i + 1) % n]], [0.0001, r, 0.0001], 3)[4:8]
        else:
            out.append(points[i])
    return out


def gauge_screws(place, bezel):
    """A gauge's four, less one where its knob is."""
    r = bezel + 0.0036
    spots = [(place[0] + sx * r * 0.7071, place[1] + sy * r * 0.7071) for sx in (-1, 1) for sy in (-1, 1)]
    return [s for s in spots if all(math.dist(s, k) > 0.010 for k in KNOBS)]


# The screws holding the plates themselves.
FASTENERS = [(-0.1330, -0.1490), (0.0475, -0.1490), (0.2200, -0.1490), (0.3225, -0.1490), (-0.2520, -0.2900), (-0.2540, -0.4350), (-0.1850, -0.4860),
             (0.0480, -0.3480), (0.0480, -0.4100), (-0.0470, -0.3480), (0.2050, -0.4180), (0.2700, -0.4190), (0.3450, -0.4190), (0.2050, -0.4900), (0.2700, -0.4920), (0.3500, -0.4920),
             (0.4250, -0.1490), (0.5850, -0.1520), (0.6930, -0.2330), (0.7130, -0.4000), (0.4250, -0.4200), (0.4250, -0.4900), (0.5600, -0.4880), (0.7100, -0.4880)]


SCREW_R, FASTENER_R = 0.0021, 0.0026


def screws():
    return ([(s, SCREW_R) for place, bezel in BIG for s in gauge_screws(place, bezel)]
            + [(s, SCREW_R * 0.85) for place in SMALL for s in gauge_screws(place, SMALL_BEZEL)] + [(s, FASTENER_R) for s in FASTENERS])


KEY_TURNS = (("OFF", -3), ("R", -2), ("L", -1), ("BOTH", 0), ("START", 1))      # In steps of 0.52 rad.


class PlateCanvas(Canvas):
    """All three plates, in the cockpit's own x and y."""

    def __init__(self):
        half = max(f.skin_x(Z, y, f.LINING) for y in (f.PANEL_BOTTOM, -0.45, -0.40)) + 0.002
        self.mid = (f.CX, (f.PANEL_TOP + f.PANEL_BOTTOM) / 2)
        super().__init__("panel-plate", 2 * half, f.PANEL_TOP - f.PANEL_BOTTOM + 0.003, 3040, color=PANEL, rough=0.54)
        self.powder()
        self.surroundings()
        self.lettering()
        for (x, y), r in screws():
            u, v = self.local(x, y)
            self.screw(u, v, r, turn=(x * 971 + y * 577) % 1.5, color="#3b3d40" if r < FASTENER_R else "#85898d")

    def local(self, x, y):
        return x - self.mid[0], y - self.mid[1]

    def powder(self):
        """Powder coat, thinly worn, a few scratches."""
        x, y = self.grid()
        n = 1024

        def tiled(a, tile):
            return a[(y / tile * n).astype(int) % n, (x / tile * n).astype(int) % n]
        peel, cloud = tiled(noise(n, 30, 160, 41, 0.5), 0.16), tiled(noise(n, 2, 18, 42), 0.60)
        self.relief += peel * 1.6e-5
        self.rough += 0.035 * peel + 0.05 * cloud
        self.color *= (1 + 0.018 * peel + 0.030 * cloud)[..., None]
        rng = np.random.default_rng(43)
        for _ in range(45):
            u, v = (rng.random(2) - 0.5) * (self.width, self.height)
            a, length = rng.normal(0.3, 0.7), rng.uniform(0.002, 0.010)
            self.fill(line(u, v, u + math.cos(a) * length, v + math.sin(a) * length, 0.00016), soft=0.0006, color="#5d6063", rough=0.42)

    def surroundings(self):
        """Dust and shade gather round whatever stands on the plates."""
        x, y = self.grid()
        x, y = x + self.mid[0], y + self.mid[1]
        near = np.full(x.shape, 9.0, np.float32)
        rounds = ([(p, r) for p, r in BIG] + [(p, SMALL_BEZEL) for p in SMALL] + [(p, r + 0.001) for p, (r, *_) in KNOBS.items()] + [(p, 0.0095) for p in (*DIMMERS, *PULLS)]
                  + [(VENT, VENT_R + 0.004), (OUTLET, 0.0125), (f.KEY, 0.0115)] + [((u, BREAKER_Y), 0.0050) for u, *_ in BREAKERS]
                  + [((u, f.YOKE_Y), 0.024) for u in f.SEAT_X] + [(f.THROTTLE, 0.024), (f.MIXTURE, 0.024)] + [(p, 0.0070) for p in JACKS])
        for (u, v), r in rounds:
            near = np.minimum(near, np.hypot(x - u, y - v) - r)
        boxes = ([(PLACARDS[c], [s / 2 for s in Sheet.CELLS[c]]) for c in PLACARDS] + [(DOOR, DOOR_HALF), (f.FLAPS, (0.022, 0.050)), (f.MASTER, (0.0195, 0.0135)), (AVIONICS, (0.0155, 0.0120))]
                 + [((u, SWITCH_Y), (0.0083, 0.0120)) for u, *_ in SWITCHES])
        for (u, v), (hx, hy) in boxes:
            near = np.minimum(near, box(u, v, hx, hy, 0.001)[0](x, y))
        near = np.minimum(near, y - f.PANEL_BOTTOM - 0.006)
        dark = np.exp(-np.maximum(near, 0) / 0.0035)
        self.shade *= 1 - 0.55 * dark
        self.color *= (1 - 0.30 * dark)[..., None]
        self.rough += 0.08 * dark
        # Where fingers rub: the key's and the switches' surrounds.
        for (u, v), r in ((f.KEY, 0.017), (f.MASTER, 0.022)):
            rub = np.exp(-((np.hypot(x - u, (y - v) * 1.2) - r) / 0.007) ** 2)
            self.rough -= 0.10 * rub
            self.color *= (1 + 0.05 * rub)[..., None]

    def print(self, body, x, y, size, **kw):
        u, v = self.local(x, y)
        self.text(body, u, v, size, color=PRINT, rough=0.6, **kw)

    def lettering(self):
        for x, name, _ in SWITCHES:
            for i, word in enumerate(reversed(name.split())):
                self.print(word, x, SWITCH_Y + 0.0145 + i * 0.0029, 0.0023)
        x, y = AVIONICS
        self.print("AVIONICS", x, y + 0.0181, 0.0023)
        for s in (-1, 1):
            self.print(f"BUS {(s + 3) // 2}", x + s * 0.0070, y + 0.0149, 0.0020)
        x, y = f.MASTER
        self.print("MASTER", x, y + 0.0162, 0.0028)
        x, y = f.KEY
        for name, step in KEY_TURNS:
            a = step * 0.52
            self.fill(tick(*self.local(x, y), a, 0.0122, 0.0142, 0.0006), color=PRINT)
            self.print(name, x + math.sin(a) * 0.0158, y + math.cos(a) * (0.0168 if step == 0 else 0.0162), 0.0024,
                       align={0: "center", 1: "left"}.get(step, "right"))
        for x, name, _ in BREAKERS:
            self.print(name, x, BREAKER_Y + 0.0084, 0.0020)
        for (x, y), name in DIMMERS.items():
            self.print(name, x, y + 0.0152, 0.0024)
            u, v = self.local(x, y)
            for k in range(-4, 5):
                self.fill(tick(u, v, k * 0.60, 0.0104, 0.0118, 0.0005), color=PRINT)
        for (x, y), name in PULLS.items():
            self.print(name, x, y + 0.0155, 0.0024)
            self.print("PULL ON", x, y + 0.0121, 0.0019)
        for (x, y), name in JACKS.items():
            self.print(name, x, y + 0.0105, 0.0024)
        self.print("12V  10A", OUTLET[0], OUTLET[1] - 0.0165, 0.0022)

    def material(self):
        """The colour at full size; relief and gloss, which hold no lettering,
        at half."""
        if self.made is None:
            def halved(a):
                return a.reshape(self.h // 2, 2, self.w // 2, 2, -1).mean((1, 3))
            ones = np.ones((self.h // 2, self.w // 2, 1), np.float32)
            n = normals_from(halved(self.relief)[..., 0], self.texel * 2, False)
            orm = halved(np.stack([self.shade, self.rough, self.metal], -1))
            self.made = material(
                self.name, base=make_image(self.name, np.concatenate([np.clip(self.color, 0, 1), np.ones((self.h, self.w, 1), np.float32)], -1), True),
                normal=make_image(self.name + "-normal", np.concatenate([n * 0.5 + 0.5, ones], -1), False),
                orm=make_image(self.name + "-orm", np.concatenate([np.clip(orm, 0, 1), ones], -1), False))
        return self.made


def plate(p, name, outline, holes, canvas):
    """A sheet of 3 mm, its edges rounded over into a dark gap."""
    mat = canvas.material()

    def uv(x, y):
        return canvas.uv(*canvas.local(x, y))
    loops = [outline] + holes
    inner = [[tuple(q) for q in offset(loop, 0.0008)] for loop in loops]
    front = inner[0], inner[1:]
    p.surface(name, *front, lambda x, y: (x, y, Z), mat, (0.06, 0.06), uv=uv)
    # In from the edge, down from the front, and where on the canvas.
    rows = [(0.0008, 0.0, 0.0008, 0.0), (0.00023, 0.00023, 0.00023, 0.7071), (0.0, 0.0008, -0.0002, 1.0), (0.0, 0.0030, -0.0012, 1.0)]
    for loop in loops:
        n = len(loop)
        out = np.array(loop) - offset(loop, 0.001)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        verts, uvs, normals = [], [], []
        for d, down, across, lean in rows:
            verts += [(x, y, Z - down) for x, y in offset(loop, d)]
            uvs += [uv(x, y) for x, y in offset(loop, across)]
            normals += [(ox * lean, oy * lean, math.sqrt(max(0.0, 1 - lean * lean))) for ox, oy in out]
        p.add_mesh(name + "_edge", verts, [(k * n + i, (k + 1) * n + i, (k + 1) * n + (i + 1) % n, k * n + (i + 1) % n) for k in range(3) for i in range(n)],
                   [mat, M("black")], uvs=uvs, normals=normals, face_mats=[min(k, 1) for k in range(3) for _ in range(n)])


def screw_head(p, canvas, x, y, r):
    """A pan head over the one painted there."""
    rows, sides = [(r * 1.02, 0.0002), (r * 0.98, 0.0006), (r * 0.55, 0.0011)], 14
    verts = [(x + u, y + v, Z + h) for q, h in rows for u, v in round_loop(0, 0, q, sides)] + [(x, y, Z + 0.0012)]
    faces = [(k * sides + i, k * sides + (i + 1) % sides, (k + 1) * sides + (i + 1) % sides, (k + 1) * sides + i) for k in (0, 1) for i in range(sides)]
    faces += [(2 * sides + i, 2 * sides + (i + 1) % sides, 3 * sides) for i in range(sides)]
    p.add_mesh("screw", verts, faces, canvas.material(), uvs=[canvas.uv(*canvas.local(v[0], v[1])) for v in verts])


def bezel(p, place, view, outer, sides=80):
    """A black ring on the plate, its wall down to the dial, and the bright
    clip that would hold the glass."""
    x, y = place
    hole = view + WALL
    turned(p, "bezel", [(hole, -0.0003), (outer, -0.0003), (outer, 0.0012), (outer - 0.0004, 0.0020), (outer - 0.0012, 0.0024), (view + 0.0024, 0.0024), (view + 0.0010, 0.0012),
                        (view + 0.0010, 0.0002)], (x, y, Z), M("plastic_black"), sides)
    turned(p, "clip", [(view + 0.0011, 0.0002), (view + 0.0009, 0.0006), (view + 0.0002, 0.0006), (view, 0.0002)], (x, y, Z), M("dark_metal"), sides)
    turned(p, "well", [(view, 0.0002), (view, DIAL_Z - 0.0003)], (x, y, Z), M("plastic_black"), sides)


def annulus(p, label, canvas, center, r0, r1, sides=80):
    """A ring of a dial's canvas."""
    x, y, z = center
    points = round_loop(0, 0, r0, sides) + round_loop(0, 0, r1, sides)
    p.add_mesh(label, [(x + u, y + v, z) for u, v in points], [(sides + i, sides + (i + 1) % sides, (i + 1) % sides, i) for i in range(sides)],
               canvas.material(), smooth=False, uvs=[canvas.uv(u, v) for u, v in points])


# ---------------------------------------------------------------------------
# What stands on the plates
# ---------------------------------------------------------------------------
def standing(x, y, z, tilt=0.0):
    """Places a prism drawn in (y, z) and drawn out along x, turned about it."""
    s, c = math.sin(tilt), math.cos(tilt)
    return lambda u, v, w: (x + w, y + u * c - v * s, z + u * s + v * c)


def rocker(p, x, y, z, half, mat, tilt=0.0, depth=0.0075):
    """A rocker switch's rocker, about its pivot; `tilt` presses its top in."""
    hx, hy = half
    loop = [(-hy, -0.0028), (-0.62 * hy, -depth), (0.62 * hy, -depth), (hy, -0.0028), (hy, 0.0022), (0.0, 0.0005), (-hy, 0.0022)]
    prism(p, "rocker", loop, -hx, hx, mat, bevel=0.0005, place=standing(x, y, z, tilt))


def switch_frame(p, place, half, height, wall=0.0022, base=0.0002):
    """A rocker's surround, its dark floor from `base` up."""
    x, y = place
    inner = [side + 0.0010 for side in half]
    prism(p, "switch_frame", rect(x, y, inner[0] + wall, inner[1] + wall, 0.0015), -0.0002, height, M("plastic_black"), bevel=0.0006, hole=rect(x, y, *inner, 0.0004))
    prism(p, "switch_well", rect(x, y, inner[0] + 0.0004, inner[1] + 0.0004, 0.0004), base, base + 0.0006, M("black"))


def switches(p):
    for x, _, on in SWITCHES:
        switch_frame(p, (x, SWITCH_Y), SWITCH_HALF, 0.0046)
        rocker(p, x, SWITCH_Y, Z + 0.0076, SWITCH_HALF, M("plastic_grey"), 0.18 if on else -0.18)
    x, y = AVIONICS
    switch_frame(p, AVIONICS, (0.0132, 0.0095), 0.0046)
    for s in (-1, 1):
        rocker(p, x + s * 0.0067, y, Z + 0.0076, (0.0063, 0.0095), M("plastic_ivory"), 0.18)
    switch_frame(p, f.MASTER, MASTER_HALF, 0.0062)
    # The ignition's collar and its nut.
    x, y = f.KEY
    turned(p, "key_nut", [(0.0112, 0.0), (0.0112, 0.0018), (0.0104, 0.0026), (0.0088, 0.0030), (0.0082, 0.0026), (0.0080, 0.0004)], (x, y, Z), M("steel"), 48)
    turned(p, "key_well", [(0.0081, 0.0005), (0.0079, 0.0005)], (x, y, Z), M("black"), 48, cap=True)


def breakers(p, sheet):
    for x, _, amps in BREAKERS:
        turned(p, "breaker_nut", [(0.0056, 0.0), (0.0056, 0.0012), (0.0052, 0.0017), (0.0045, 0.0017)], (x, BREAKER_Y, Z), M("dark_metal"), 6 * 4)
        turned(p, "breaker", [(0.0044, 0.0), (0.0044, 0.0050), (0.0041, 0.0055), (0.0038, 0.0057)], (x, BREAKER_Y, Z), M("plastic_black"), 24)
        sheet.show_disc(p, f"amps {amps}", (x, BREAKER_Y, Z + 0.0057), 0.0038, 24)


def pull(p, place):
    """A small push-pull control: collar, rod and button."""
    x, y = place
    turned(p, "pull_collar", [(0.0088, 0.0), (0.0088, 0.0014), (0.0080, 0.0022), (0.0056, 0.0022), (0.0050, 0.0034), (0.0032, 0.0034)], (x, y, Z), M("dark_metal"), 40)
    turned(p, "pull_rod", [(0.0026, 0.0030), (0.0026, 0.0075)], (x, y, Z), M("chrome"), 20)
    turned(p, "pull_button", [(0.0040, 0.0070), (0.0068, 0.0080), (0.0074, 0.0092), (0.0074, 0.0125), (0.0068, 0.0138), (0.0052, 0.0146), (0.0024, 0.0149)], (x, y, Z), M("plastic_black"), 40, cap=True)


def air_vent(p):
    """An eyeball air vent, turned a little toward the co-pilot."""
    x, y = VENT
    r = VENT_R
    turned(p, "vent_ring", [(r + 0.0045, 0.0), (r + 0.0045, 0.0020), (r + 0.0034, 0.0040), (r + 0.0014, 0.0046), (r - 0.0008, 0.0040), (r - 0.0020, 0.0020), (r - 0.0020, -0.0025)],
           (x, y, Z), M("plastic_black"), 72)
    aim = Vector((-0.16, 0.20, 1.0)).normalized()
    ball = Vector((x, y, Z - 0.0120))
    around = [((r - 0.0010) * math.sin(a), (r - 0.0010) * math.cos(a)) for a in np.linspace(1.35, 0.72, 8)]
    mouth, lip = around[-1]
    turned(p, "vent_ball", around + [(mouth - 0.0012, lip + 0.0004), (mouth - 0.0020, lip - 0.0010), (mouth - 0.0030, lip - 0.0120)], ball, M("plastic_grey"), 56, axis=aim)
    turned(p, "vent_throat", [(mouth - 0.0029, lip - 0.0118), (mouth - 0.0033, lip - 0.0118)], ball, M("black"), 40, axis=aim, cap=True)
    turn = Vector((0, 0, 1)).rotation_difference(aim).to_matrix()
    for i in range(-2, 3):
        wide = math.sqrt((mouth - 0.0022) ** 2 - (i * 0.0048) ** 2)
        p.box("vent_slat", ball + turn @ Vector((0, i * 0.0048, lip - 0.0045)), (wide, 0.0006, 0.0034), M("plastic_black"), bevel=0.0003, rot=turn @ Matrix.Rotation(0.30, 3, "X"))


def glove_box(p):
    """The door in its gap, with a lock and a finger's pull."""
    x, y = DOOR
    hx, hy = DOOR_HALF
    prism(p, "door_gap", rect(x, y, hx, hy, 0.0070, 6), -0.0004, 0.0006, M("black"))
    prism(p, "door", rect(x, y, hx - 0.0013, hy - 0.0013, 0.0060, 6), 0.0002, 0.0042, M("trim_dark"), bevel=0.0012)
    lx, ly = x, y + hy - 0.0160
    turned(p, "lock", [(0.0098, 0.0040), (0.0098, 0.0056), (0.0088, 0.0066), (0.0070, 0.0066), (0.0066, 0.0058)], (lx, ly, Z), M("steel"), 48, cap=True)
    p.box("lock_slot", (lx, ly, Z + 0.0060), (0.0007, 0.0032, 0.0004), M("black"))
    prism(p, "door_pull", rect(lx, ly - 0.0200, 0.0230, 0.0050, 0.0040, 6), 0.0040, 0.0090, M("trim_dark"), bevel=0.0014)
    for s in (-1, 1):
        p.cylinder("hinge", (x + s * 0.075 - 0.016, y - hy + 0.0002, Z + 0.0022), (x + s * 0.075 + 0.016, y - hy + 0.0002, Z + 0.0022), 0.0022, M("dark_metal"), sides=14)


def right_side(p, sheet):
    air_vent(p)
    glove_box(p)
    x, y = OUTLET
    turned(p, "outlet", [(0.0125, 0.0), (0.0125, 0.0022), (0.0115, 0.0034), (0.0100, 0.0036), (0.0092, 0.0028), (0.0090, 0.0006)], (x, y, Z), M("plastic_black"), 40)
    turned(p, "outlet_well", [(0.0091, 0.0008), (0.0089, 0.0008)], (x, y, Z), M("black"), 40, cap=True)
    turned(p, "outlet_pin", [(0.0018, 0.0006), (0.0018, 0.0022), (0.0012, 0.0026)], (x, y, Z), M("steel"), 16, cap=True)
    for x, y in JACKS:
        turned(p, "jack", [(0.0068, 0.0), (0.0068, 0.0014), (0.0060, 0.0020), (0.0052, 0.0020), (0.0050, 0.0040), (0.0044, 0.0044), (0.0036, 0.0042), (0.0034, 0.0006)], (x, y, Z), M("steel"), 24)
        turned(p, "jack_well", [(0.0035, 0.0010), (0.0033, 0.0010)], (x, y, Z), M("black"), 24, cap=True)
    # The emergency transmitter's switch, armed.
    x, y = PLACARDS["elt"]
    switch_frame(p, (x, y), (0.0042, 0.0068), 0.0050, 0.0014, base=0.0010)
    rocker(p, x, y, Z + 0.0076, (0.0042, 0.0068), M("plastic_black"), -0.22)


def lips(p):
    """The padded roll along the bottom, left open where the pedestal is."""
    spans = [(f.CX - f.skin_x(Z, f.PANEL_BOTTOM, f.LINING) + 0.001, 0.1440), (0.4220, f.CX + f.skin_x(Z, f.PANEL_BOTTOM, f.LINING) - 0.001)]
    for x0, x1 in spans:
        n = max(8, math.ceil((x1 - x0) / 0.05))
        ends = [(0.0, 0.35), (0.0012, 0.70), (0.0035, 0.93), (0.0070, 1.0)]
        stations = [(x0 + d, s) for d, s in ends] + [(x0 + 0.007 + (x1 - x0 - 0.014) * i / n, 1.0) for i in range(1, n)] + [(x1 - d, s) for d, s in reversed(ends)]
        p.sweep_tube("lip", [(x, f.PANEL_BOTTOM - 0.0010, Z - 0.0005) for x, _ in stations], [(0.0078 * s, 0.0070 * s) for _, s in stations], M("glare"), sides=20, ref=(0, 0, 1))


# ---------------------------------------------------------------------------
# The magnetic compass
# ---------------------------------------------------------------------------
DRUM_R, DRUM_HALF = 0.0190, 0.0075


def oval(z, wide, top, low, square, n=56):
    """A round-cornered ring of the compass's case, `z` aft of the card."""
    cx, cy, cz = f.COMPASS
    out = []
    for i in range(n):
        a = TURN * i / n
        c, s = math.cos(a), math.sin(a)
        out.append((cx + wide * math.copysign(abs(c) ** (2 / square), c), cy + (top if s > 0 else low) * math.copysign(abs(s) ** (2 / square), s), cz + z))
    return out


def compass_case(p, sheet):
    """The case, small enough to stay under the windshield's slope, its bracket
    up to the header, and the card of its errors."""
    cx, cy, cz = f.COMPASS
    black = M("plastic_black")
    back = [(-0.0226, 0.0060, 0.0070, 0.0080, 2.0), (-0.0216, 0.0110, 0.0098, 0.0110, 2.2), (-0.0185, 0.0165, 0.0126, 0.0142, 2.5), (-0.0110, 0.0240, 0.0152, 0.0180, 3.0),
            (0.0000, 0.0292, 0.0172, 0.0208, 3.8), (0.0110, 0.0310, 0.0182, 0.0220, 4.6), (0.0215, 0.0312, 0.0184, 0.0222, 5.0), (0.0236, 0.0308, 0.0180, 0.0218, 5.0), (0.0246, 0.0298, 0.0170, 0.0208, 5.0)]
    window = [(0.0246, 0.0212, 0.0106, 0.0106, 7.0), (0.0240, 0.0204, 0.0098, 0.0098, 7.0), (0.0226, 0.0202, 0.0096, 0.0096, 7.0)]
    inside = [(0.0226, 0.0202, 0.0096, 0.0096, 7.0), (0.0222, 0.0250, 0.0106, 0.0106, 7.0), (0.0000, 0.0236, 0.0106, 0.0106, 6.0), (-0.0120, 0.0190, 0.0104, 0.0104, 4.0), (-0.0196, 0.0100, 0.0092, 0.0092, 3.0)]

    def shell(label, rings, mat, smooth=True):
        n = 56
        verts = [q for r in rings for q in oval(*r)]
        faces = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(len(rings) - 1) for i in range(n)]
        p.add_mesh(label, verts, faces, mat, smooth=smooth)
        return verts
    # The case's stations, run through smoothly.
    table = np.array(back)
    back = [tuple(float(f.monotone(table[:, 0], table[:, k], z)) for k in range(5)) for z in sorted({*np.linspace(back[0][0], back[-1][0], 22), *table[:3, 0], *table[-3:, 0]})]
    end = shell("compass_case", back, black)[:56]
    p.add_mesh("compass_back", end, [tuple(reversed(range(56)))], black, smooth=False)
    shell("compass_front", [back[-1], window[0]], black, smooth=False)
    shell("compass_window", window, M("steel"))
    inner = shell("compass_inside", inside, M("black"))[-56:]
    p.add_mesh("compass_inside_back", inner, [tuple(range(56))], M("black"), smooth=False)
    p.box("lubber", (cx, cy, cz + 0.0203), (0.00035, 0.0104, 0.0003), M("print"))
    for s in (-1, 1):
        for y in (0.0138, -0.0162):
            turned(p, "compass_screw", [(0.0015, 0.0), (0.0014, 0.0004), (0.0007, 0.0007)], (cx + s * 0.0215, cy + y, cz + 0.0246), M("steel"), 14, cap=True)

    tilt = Matrix.Rotation(0.30, 3, "X")
    middle = Vector((cx, cy - 0.0345, cz + 0.0170))
    p.box("steer_holder", middle, (0.0262, 0.0096, 0.0009), black, bevel=0.0004, rot=tilt)
    sheet.show(p, "steer", middle + tilt @ Vector((0, 0, 0.0015)), rot=tilt)
    for s in (-1, 1):
        p.box("steer_clip", middle + tilt @ Vector((s * 0.0252, 0, 0.0012)), (0.0010, 0.0096, 0.0010), black, bevel=0.0003, rot=tilt)
    p.box("steer_tab", (cx, cy - 0.0232, cz + 0.0145), (0.0100, 0.0040, 0.0008), black, bevel=0.0003, rot=tilt)

    # Along the slope of the header, a foot; from it the arm.
    z0, z1 = -0.238, -0.212
    low, high = (Vector(f.skin(z, 0.0, f.LINING)) for z in (z0, z1))
    slope = Matrix.Rotation(-math.atan2(high.y - low.y, z1 - z0), 3, "X")
    foot = (low + high) / 2 + slope @ Vector((0, -0.0016, 0))
    p.box("bracket_foot", foot, (0.0200, 0.0014, 0.0135), M("dark_metal"), bevel=0.0008, rot=slope)
    for s in (-1, 1):
        turned(p, "bracket_screw", [(0.0026, 0.0), (0.0024, 0.0008), (0.0012, 0.0013)], foot + slope @ Vector((s * 0.0140, -0.0013, 0)), M("steel"), 16, axis=slope @ Vector((0, -1, 0)), cap=True)
    start, end = Vector((cx, cy + 0.0160, cz + 0.0050)), foot
    bend = (Vector((cx, cy + 0.0360, cz + 0.0260)), Vector((cx, foot.y - 0.0180, foot.z - 0.0200)))

    def along(t):
        return (1 - t) ** 3 * start + 3 * t * (1 - t) ** 2 * bend[0] + 3 * t * t * (1 - t) * bend[1] + t ** 3 * end
    path = [along(k / 14) for k in range(15)]
    p.sweep_tube("bracket_arm", path, [(0.0085, 0.0024)] * 15, M("dark_metal"), sides=16)
    tube(p, "lamp_wire", [q + Vector((0.0098, -0.0010, 0)) for q in path], 0.0011, M("rubber"), 8)


def compass_card():
    p = Part("compass-card", f.COMPASS)
    cx, cy, cz = f.COMPASS
    # A heading stands its angle to the left of north.
    c = Canvas("compass-card", TURN * DRUM_R, 2 * DRUM_HALF, 12000, color=DIAL, rough=0.6)
    for d in range(-180, 180, 5):
        x = -math.radians(d) * DRUM_R
        tall = 0.0042 if d % 30 == 0 else 0.0036 if d % 10 == 0 else 0.0022
        c.fill(box(x, -DRUM_HALF + 0.0008 + tall / 2, 0.00032 if d % 10 == 0 else 0.0002, tall / 2), color=PRINT)
    for body, d in CARD:
        for turn in (d, d - 360):
            c.text(body, -math.radians(turn) * DRUM_R, 0.0024, 0.0056, color=PRINT, font=WIDE)
    c.fill(box(0, DRUM_HALF - 0.0003, 1, 0.0003), color="#5a5d60")
    n = 72
    verts, uvs = [], []
    for i in range(n + 1):
        a = TURN * i / n - math.pi
        for h in (-DRUM_HALF, DRUM_HALF):
            verts.append((cx + math.sin(a) * DRUM_R, cy + h, cz + math.cos(a) * DRUM_R))
            uvs.append(c.uv(a * DRUM_R, h))
    p.add_mesh("card", verts, [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n)], c.material(), uvs=uvs)
    for s in (-1, 1):
        turned(p, "card_end", [(DRUM_R, DRUM_HALF), (DRUM_R - 0.0008, DRUM_HALF + 0.0004), (0.0030, DRUM_HALF + 0.0012)], f.COMPASS, M("plastic_black"), 48, axis=(0, s, 0), cap=True)
    return p


# ---------------------------------------------------------------------------
# The panel
# ---------------------------------------------------------------------------
def turn_coordinator(p):
    """Its dial; its lower half stands forward and holds the slip ball's tube."""
    x, y = TC
    c = dial_turn()
    p.panel_disc("dial", c, (x, y, Z + DIAL_Z), VIEW)
    a = math.acos(-MASK_TOP / VIEW)
    low = [(math.sin(t) * VIEW, -math.cos(t) * VIEW) for t in np.linspace(-a, a, 40)]
    p.add_mesh("tube_mask", [(x + u, y + v, Z + MASK_Z) for u, v in low], [tuple(range(40))], c.material(), smooth=False, uvs=[c.uv(u, v) for u, v in low])
    half = math.sin(a) * VIEW
    p.box("tube_shelf", (x, y + MASK_TOP - 0.0005, Z + (MASK_Z + DIAL_Z) / 2 - 0.0003), (half, 0.0005, (MASK_Z - DIAL_Z) / 2), M("plastic_black"))
    for s in (-1, 1):
        wire = [(x + s * 0.0046, y + TUBE_Y + math.cos(t) * 0.0043, Z + MASK_Z + math.sin(t) * 0.0074) for t in np.linspace(0, math.pi, 13)]
        tube(p, "tube_wire", wire, 0.00035, M("black"), 6)
        p.sphere("tube_end", (x + s * 0.0176, y + TUBE_Y + 0.0010, Z + MASK_Z), 0.0046, M("plastic_black"), scale=(0.35, 1.0, 0.8), segs=16, rings=10)


def attitude_indicator(p):
    x, y = AI
    c = dial_attitude()
    annulus(p, "dial", c, (x, y, Z + MASK), APERTURE, VIEW)
    turned(p, "aperture", [(APERTURE, 0.0), (APERTURE + 0.0004, -0.0068)], (x, y, Z + MASK), M("plastic_black"), 80)
    # The orange aircraft: wings, a dot, and the arc that carries them.
    z = Z + SYMBOL
    orange = marker()
    for s in (-1, 1):
        prism(p, "wing", [(x + s * u, y + v) for u, v in ((0.0076, 0.0008), (0.0076, -0.0008), (0.0215, -0.0008), (0.0215, 0.0008))], SYMBOL, SYMBOL + 0.0008, orange, bevel=0.0002)
    p.arc_band_z("wing_arc", x, y, z, 0.0008, 0.0070, 0.0084, math.pi / 2, 3 * math.pi / 2, orange, segs=24)
    prism(p, "wing_stem", [(x - 0.0005, y - 0.0080), (x - 0.0008, y - 0.0312), (x + 0.0008, y - 0.0312), (x + 0.0005, y - 0.0080)], SYMBOL, SYMBOL + 0.0007, M("plastic_black"), bevel=0.0002)
    prism(p, "stem_foot", rect(x, y - 0.0308, 0.0014, 0.0010, 0.0003, 1), MASK, SYMBOL + 0.0003, M("plastic_black"), bevel=0.0002)
    turned(p, "wing_dot", [(0.0013, 0.0), (0.0012, 0.0007), (0.0006, 0.0010)], (x, y, z), orange, 20, cap=True)
    tube(p, "wing_dot_post", [(x, y, z), (x, y - 0.0040, z + 0.0002), (x, y - 0.0076, z + 0.0003)], 0.0003, orange, 6)
    prism(p, "bank_index", [(x - 0.0024, y + APERTURE + 0.0010), (x, y + APERTURE - 0.0042), (x + 0.0024, y + APERTURE + 0.0010)], MASK + 0.0008, MASK + 0.0016, orange, bevel=0.0002)


@lru_cache(maxsize=None)
def marker():
    """The orange of what stands still before a moving card."""
    return material("panel-orange", BUG, 0.5)


def heading_indicator(p):
    """What stands before its card: a lubber line, marks each 45 degrees, and
    the aircraft seen from above."""
    x, y = HI
    orange = marker()
    turned(p, "card_well", [(VIEW, DIAL_Z), (0.0300, DIAL_Z)], (x, y, Z), M("black"), 64, cap=True)
    for i in range(8):
        a = TURN * i / 8
        s, c = math.sin(a), math.cos(a)
        r0, r1, w = (0.0325, 0.0390, 0.0008) if i == 0 else (0.0355, 0.0390, 0.0005)
        corners = [(x + s * r + c * u, y + c * r - s * u) for r, u in ((r0, -w), (r0, w), (r1, w), (r1, -w))]
        prism(p, "lubber", corners, DIAL_Z + 0.0022, DIAL_Z + 0.0028, orange if i == 0 else M("print"))
    right = [(0.0, 0.0205), (0.0009, 0.0188), (0.0013, 0.0130), (0.0016, 0.0068), (0.0135, 0.0040), (0.0140, 0.0014), (0.0135, 0.0006), (0.0018, 0.0010), (0.0010, -0.0100), (0.0058, -0.0126),
             (0.0060, -0.0146), (0.0009, -0.0140), (0.0, -0.0165)]
    outer = [(x + u, y + v) for u, v in right] + [(x - u, y + v) for u, v in right[-2:0:-1]]
    hole = [tuple(q) for q in offset(outer[::-1], 0.00062)[::-1]]
    prism(p, "aircraft", outer, DIAL_Z + 0.0022, DIAL_Z + 0.0028, orange, hole=hole)


def nav_indicators(p):
    for (x, y), name, title, glideslope in ((NAVS[0], "dial-nav1", "VOR LOC", True), (NAVS[1], "dial-nav2", "VOR", False)):
        c = dial_nav(name, title, glideslope)
        p.panel_disc("card", c, (x, y, Z + DIAL_Z), VIEW)
        p.panel_disc("face", c, (x, y, Z + DIAL_Z + 0.0020), NAV_FACE)
        turned(p, "face_edge", [(NAV_FACE, 0.0), (NAV_FACE, 0.0020)], (x, y, Z + DIAL_Z), M("plastic_black"), 64)
        z = DIAL_Z + 0.0032
        prism(p, "deviation", rect(x, y, 0.0006, 0.0206, 0.0003, 1), z, z + 0.0005, M("print"))
        if glideslope:
            prism(p, "glideslope", rect(x, y, 0.0206, 0.0006, 0.0003, 1), z + 0.0010, z + 0.0015, M("print"))


def panel():
    p = Part("panel")
    canvas, sheet = PlateCanvas(), Sheet()
    holes = {"pilot": [], "middle": [], "copilot": []}
    for place, outer in BIG:
        holes["pilot"].append(round_loop(*place, VIEW + WALL, 72)[::-1])
        bezel(p, place, VIEW, outer)
    for place in SMALL:
        holes["pilot"].append(round_loop(*place, SMALL_VIEW + WALL, 56)[::-1])
        bezel(p, place, SMALL_VIEW, SMALL_BEZEL, 64)
    holes["copilot"].append(round_loop(*VENT, VENT_R + 0.001, 56)[::-1])
    for name, outline in outlines().items():
        plate(p, name, outline, holes[name], canvas)
    left, low, right, high = STACK
    for x0, y0, x1, y1 in ((0.190, f.PANEL_BOTTOM, 0.206, low - 0.001), (0.190, low - 0.007, left - 0.001, low + 0.006), (right - 0.006, high + 0.001, right + 0.006, f.PANEL_TOP - 0.0015),
                           (0.4125, f.PANEL_BOTTOM, 0.4240, low + 0.006)):
        p.box("seam", ((x0 + x1) / 2, (y0 + y1) / 2, Z - 0.0042), ((x1 - x0) / 2, (y1 - y0) / 2, 0.0008), M("black"))
    for (x, y), r in screws():
        screw_head(p, canvas, x, y, r)

    for (x, y), draw in ((ASI, dial_asi), (ALT, dial_altimeter), (VSI, dial_vsi), (f.TACH, dial_tach)):
        p.panel_disc("dial", draw(), (x, y, Z + DIAL_Z), VIEW)
    for place, name in zip(ENGINES, TWINS):
        p.panel_disc("dial", dial_twin(name), (*place, Z + DIAL_Z), SMALL_VIEW)
    turn_coordinator(p)
    attitude_indicator(p)
    heading_indicator(p)
    nav_indicators(p)
    sheet.show_disc(p, "clock", (*CLOCK, Z - 0.0030), SMALL_VIEW, 56)
    for s in (-1, 1):
        turned(p, "clock_button", [(0.0030, 0.0), (0.0030, 0.0020), (0.0024, 0.0026)], (CLOCK[0] + s * 0.009, CLOCK[1] - 0.0186, Z - 0.0030), M("plastic_grey"), 20, cap=True)

    for i, (place, (r, height, face)) in enumerate(KNOBS.items()):
        knob(p, f"knob{i}", place, r, height, M("plastic_black"))
        if face:
            sheet.show_disc(p, face, (*place, Z + height + 0.0005), r - 0.0016)
    for x, y in DIMMERS:
        knob(p, "dimmer", (x, y), 0.0078, 0.0130, M("plastic_black"), 18)
        p.box("dimmer_mark", (x, y + 0.0040, Z + 0.0131), (0.0004, 0.0024, 0.0003), M("print"))
    for place in PULLS:
        pull(p, place)
    for cell, place in PLACARDS.items():
        sheet.plaque(p, cell, place, M("plastic_black") if cell in ("annunciator", "hobbs") else M("aluminium"), 0.0030 if cell in ("annunciator", "hobbs") else 0.0010)
    switches(p)
    breakers(p, sheet)
    right_side(p, sheet)
    lips(p)
    compass_case(p, sheet)
    return p


# ---------------------------------------------------------------------------
# What moves
# ---------------------------------------------------------------------------
def needle(name, place, z, length, tail=0.0085, wide=0.0011, tip=0.00045, hub=0.0042, dark=0.0100, point=0.0030):
    """A hand at rest, pointing up: white, its middle dark, with a turned hub.
    `z` is its back, from the plates' front."""
    def build():
        p = Part(name, (*place, Z + z))
        x, y = place
        t = dark / length
        waist = wide + (tip - wide) * t
        prism(p, "hand", [(x - waist, y + dark), (x + waist, y + dark), (x + tip, y + length - point), (x, y + length), (x - tip, y + length - point)], z, z + 0.0006, M("print"), bevel=0.00015)
        prism(p, "root", [(x - wide * 1.25, y - tail), (x + wide * 1.25, y - tail), (x + waist, y + dark), (x - waist, y + dark)], z, z + 0.0006, M("plastic_black"), bevel=0.00015)
        turned(p, "hub", [(hub, -0.0002), (hub, 0.0008), (hub - 0.0005, 0.0013), (hub * 0.45, 0.0016)], (x, y, Z + z), M("plastic_black"), 32, cap=True)
        turned(p, "pin", [(hub * 0.36, 0.0014), (hub * 0.30, 0.0019)], (x, y, Z + z), M("steel"), 16, cap=True)
        return p
    return build


def thousands():
    """The altimeter's short hand: broad, with an arrow's head."""
    p = Part("needle-alt-thousands", (*ALT, Z + DIAL_Z + 0.0012))
    x, y = ALT
    prism(p, "hand", [(x + u, y + v) for u, v in ((-0.0013, 0.0060), (0.0013, 0.0060), (0.0027, 0.0170), (0.0, 0.0215), (-0.0027, 0.0170))], DIAL_Z + 0.0012, DIAL_Z + 0.0018, M("print"), bevel=0.00015)
    prism(p, "root", [(x + u, y + v) for u, v in ((-0.0020, -0.0075), (0.0020, -0.0075), (0.0013, 0.0060), (-0.0013, 0.0060))], DIAL_Z + 0.0012, DIAL_Z + 0.0018, M("plastic_black"), bevel=0.00015)
    turned(p, "hub", [(0.0052, -0.0002), (0.0052, 0.0008), (0.0048, 0.0011)], (x, y, Z + DIAL_Z + 0.0012), M("plastic_black"), 32, cap=True)
    return p


def twin(name, index, side):
    x, y = ENGINES[index]
    return needle(name, (x + side * SPINDLE, y), DIAL_Z + 0.0017, 0.0178, tail=0.0036, wide=0.0008, tip=0.0004, hub=0.0030, dark=0.0050, point=0.0020)


def heading_card():
    p = Part("needle-hdg", (*HI, Z + DIAL_Z + 0.0004))
    r = 0.0372
    c = Dial("heading-card", r, 10700)
    c.marks([math.radians(d) for d in range(0, 360, 5)], 0.0322, 0.0350, 0.0005)
    c.marks([math.radians(d) for d in range(0, 360, 10)], 0.0304, 0.0350, 0.0009)
    c.around([(math.radians(d), body) for body, d in CARD], 0.0256, 0.0060, upright=False)
    p.panel_disc("card", c.done(), (*HI, Z + DIAL_Z + 0.0014), r, sides=72)
    turned(p, "card_edge", [(r, 0.0001), (r, 0.0010)], (*HI, Z + DIAL_Z + 0.0004), M("plastic_black"), 72)
    return p


def horizon():
    """The attitude indicator's ball, painted all round by angle: a canvas of
    radians, level at its middle."""
    x, y = AI
    center = (x, y, Z + BALL_Z)
    p = Part("horizon", center)
    c = Canvas("horizon", TURN, math.pi, 2048 / TURN, color="#3c82c4", rough=0.6)
    _, up = c.grid()
    sky, ground = (np.array(v, np.float32) for v in ((0.27, 0.54, 0.80), (0.36, 0.22, 0.13)))
    share = np.clip(0.5 + up / c.texel, 0, 1)[..., None]
    fade = np.clip(np.abs(up) / 1.2, 0, 1)[..., None]
    c.color[:] = share * sky * (1.08 - 0.30 * fade) + (1 - share) * ground * (1.05 - 0.35 * fade)
    c.fill(box(0, 0, 4, 0.014), color="#f6f5ee")
    for d in range(5, 90, 5):
        for s in (-1, 1):
            v = math.radians(d) * s
            stretch = 1 / math.cos(v)
            half = (0.07 if d % 10 else 0.15 if d % 20 else 0.20) * stretch
            c.fill(box(0, v, half, 0.0065), color="#f6f5ee")
            if d % 10 == 0:
                for side in (-1, 1):
                    c.text(str(d), side * (half + 0.060 * stretch), v, 0.062, color="#f6f5ee", font=WIDE, stretch=stretch)
    n, m = 72, 36
    verts, uvs = [], []
    for j in range(m + 1):
        lat = math.pi * (j / m - 0.5)
        for i in range(n + 1):
            lon = TURN * (i / n - 0.5)
            verts.append((x + BALL_R * math.cos(lat) * math.sin(lon), y + BALL_R * math.sin(lat), center[2] + BALL_R * math.cos(lat) * math.cos(lon)))
            uvs.append(c.uv(lon, lat))
    w = n + 1
    faces = []
    for j in range(m):
        for i in range(n):
            a, b, d, e = j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i
            faces.append((a, d, e) if j == 0 else (a, b, e) if j == m - 1 else (a, b, d, e))
    normals = [tuple((Vector(v) - Vector(center)).normalized()) for v in verts]
    p.add_mesh("ball", verts, faces, c.material(), uvs=uvs, normals=normals)
    return p


def slip_ball():
    center = (TC[0], TC[1] + TUBE_Y, Z + MASK_Z + 0.0038)
    p = Part("att-ball", center)
    p.sphere("ball", center, 0.0034, M("black"), segs=28, rings=16)
    return p


def turn_plane():
    """The turn coordinator's little aircraft, seen from behind."""
    p = Part("turn-plane", (*TC, Z - 0.0072))
    x, y = TC
    right = [(0.0, 0.0098), (0.0007, 0.0096), (0.0009, 0.0040), (0.0068, 0.0036), (0.0068, 0.0025), (0.0022, 0.0022), (0.0034, 0.0010), (0.0275, 0.0006), (0.0275, -0.0007), (0.0034, -0.0014),
             (0.0024, -0.0030), (0.0, -0.0037)]
    prism(p, "aircraft", [(x + u, y + v) for u, v in right] + [(x - u, y + v) for u, v in right[-2:0:-1]], -0.0072, -0.0064, M("print"), bevel=0.0002)
    turned(p, "hub", [(0.0017, 0.0007), (0.0015, 0.0012), (0.0008, 0.0014)], (x, y, Z - 0.0072), M("plastic_black"), 24, cap=True)
    return p


def master_switch():
    """The split red rocker: alternator and battery."""
    x, y = f.MASTER
    z = Z + 0.0110
    p = Part("master-switch", (x, y, z))
    hx, hy = MASTER_HALF
    lean = -math.atan2(0.0017, hy)
    for s, name in ((-1, "ALT"), (1, "BAT")):
        half = (hx - 0.0004) / 2
        rocker(p, x + s * (half + 0.0004), y, z, (half, hy), M("plastic_red"))
        p.text("name", name, 0.0050, (x + s * (half + 0.0004), y - hy * 0.52, z + 0.0007 + 0.0017 * 0.52), M("print"), extrude=0.00012, rot=Matrix.Rotation(lean, 3, "X"))
    return p


def ignition_key():
    """The key in its lock, at Both."""
    x, y = f.KEY
    p = Part("ignition-key", (x, y, Z))
    turned(p, "plug", [(0.0074, 0.0010), (0.0074, 0.0032), (0.0068, 0.0040)], (x, y, Z), M("steel"), 40, cap=True)
    p.box("mark", (x, y + 0.0054, Z + 0.0041), (0.0005, 0.0011, 0.0003), M("accent"))
    on_edge = standing(x, y, Z)
    prism(p, "blade", [(-0.0042, 0.0030), (0.0042, 0.0030), (0.0042, 0.0125), (-0.0042, 0.0125)], -0.0010, 0.0010, M("steel"), bevel=0.0003, place=on_edge)
    n = 28
    bow = [(math.cos(TURN * i / n) * 0.0112, 0.0205 + math.sin(TURN * i / n) * 0.0098) for i in range(n)]
    hole = [(math.cos(TURN * i / n) * 0.0032, 0.0252 + math.sin(TURN * i / n) * 0.0022) for i in range(n)]
    prism(p, "bow", bow, -0.0017, 0.0017, M("plastic_black"), bevel=0.0006, place=on_edge, hole=hole)
    return p


def parts():
    return {
        "panel": panel,
        "needle_asi": needle("needle-asi", ASI, DIAL_Z + 0.0019, 0.0312),
        "needle_alt": needle("needle-alt", ALT, DIAL_Z + 0.0031, 0.0332, wide=0.0012, tip=0.0006),
        "needle_alt_thousands": thousands,
        "needle_vsi": needle("needle-vsi", VSI, DIAL_Z + 0.0019, 0.0322),
        "needle_tach": needle("needle-tach", f.TACH, DIAL_Z + 0.0019, 0.0305),
        "needle_hdg": heading_card,
        "needle_fuel_l": twin("needle-fuel-l", 0, -1),
        "needle_fuel_r": twin("needle-fuel-r", 0, 1),
        "needle_egt": twin("needle-egt", 1, -1),
        "needle_fuel_flow": twin("needle-fuel-flow", 1, 1),
        "needle_oil_temp": twin("needle-oil-temp", 2, -1),
        "needle_oil_press": twin("needle-oil-press", 2, 1),
        "needle_vacuum": twin("needle-vacuum", 3, -1),
        "needle_amps": twin("needle-amps", 3, 1),
        "horizon": horizon,
        "att_ball": slip_ball,
        "turn_plane": turn_plane,
        "compass_card": compass_card,
        "master_switch": master_switch,
        "ignition_key": ignition_key,
    }
