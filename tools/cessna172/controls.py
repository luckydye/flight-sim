"""What the pilot takes in hand: the yokes, the levers, the trim wheel and the
pedals, and what stands between the seats: the radio stack and the pedestal."""
import math
from functools import lru_cache

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt

from . import frame as f
from . import paint
from .materials import PRINT, SCREEN_AMBER, M
from .paint import Canvas
from .part import Part, basis_around_axis

MM = 0.001
RED_DIGIT = "#ff4a1c"           # A gas-discharge display's.
FACE = "#383b3f"                # A radio's front.
KEYCAP, INK = "#d6d6d0", "#1b1c1e"


# --- Materials -------------------------------------------------------------
@lru_cache(maxsize=None)
def recoloured(source, name, color, normal_scale=1.0):
    """A shared material's grain in another colour."""
    mat = M(source).copy()
    mat.name = name
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    base = bsdf.inputs["Base Color"]
    for link in list(base.links):
        mat.node_tree.links.remove(link)
    base.default_value = (*map(float, paint.linear(color)), 1.0)
    for node in mat.node_tree.nodes:
        if node.type == "NORMAL_MAP":
            node.inputs["Strength"].default_value = normal_scale
    return mat


def casting():
    """The yokes' black moulding, with a shallow leather print."""
    return recoloured("trim_dark", "yoke_casting", "#43464a", 0.35)


def cast():
    """The pedals' dull cast aluminium, and the paint left in its hollows."""
    return recoloured("plastic_black", "pedal_cast", "#6b6e70"), recoloured("plastic_black", "pedal_paint", "#3c3f42")


@lru_cache(maxsize=None)
def plain(name, color, rough, metal=0.0):
    return paint.material(name, color, rough, metal)


# --- Shapes ----------------------------------------------------------------
def at(x, y, z):
    return Matrix.Translation((x, y, z))


INSIDE = 0.0255                   # What stands on the floor keeps this far in from the skin.


@lru_cache(maxsize=None)
def belly(z):
    """The lower half of the section at `z`, INSIDE the skin: its points'
    distance from the centreline, rising, and their heights."""
    points = np.array([f.skin(z, v, -INSIDE)[:2] for v in np.linspace(1.0, 0.4, 400)])
    out = points[:, 0] - f.CX
    widest = int(np.argmax(out))
    return out[:widest + 1], points[:widest + 1, 1]


def ground(x, z):
    """How low something may reach at (x, z)."""
    out, ys = belly(round(z, 3))
    assert abs(x - f.CX) < out[-1], (x, z)
    return max(f.FLOOR_Y, float(np.interp(abs(x - f.CX), out, ys)))


def rectangle(hx, hy, r, cx=0.0, cy=0.0, steps=3):
    corners = [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)]
    return f.rounded(corners, r, steps)


def ellipse(rx, ry, sides=48):
    return [(rx * math.cos(math.tau * i / sides), ry * math.sin(math.tau * i / sides)) for i in range(sides)]


def outward(loop):
    """Each point's direction out of a counter-clockwise loop."""
    p = np.array(loop)
    edge = np.roll(p, -1, 0) - p
    across = np.stack([edge[:, 1], -edge[:, 0]], 1)      # As long as the edge.
    n = across + np.roll(across, 1, 0)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def flat_triangles(loops):
    """The first loop's inside less the others'."""
    points, edges = [], []
    for loop in loops:
        first = len(points)
        points += [Vector(p) for p in loop]
        edges += [(first + i, first + (i + 1) % len(loop)) for i in range(len(loop))]
    out, _, faces, *_ = delaunay_2d_cdt(points, edges, [], 0, 1e-9)

    def inside(x, y, loop):
        crossed = False
        for (ax, ay), (bx, by) in zip(loop, loop[1:] + loop[:1]):
            if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
                crossed = not crossed
        return crossed

    kept = []
    for face in faces:
        x, y = (sum(out[i][k] for i in face) / len(face) for k in (0, 1))
        if inside(x, y, loops[0]) and not any(inside(x, y, hole) for hole in loops[1:]):
            a, b, c = (out[i] for i in face)
            kept.append(tuple(face) if (b - a).cross(c - a) > 0 else tuple(reversed(face)))
    return [tuple(p) for p in out], kept


def slab(p, label, loop, z0, z1, mat, place, edge=0.0008, steps=2, face=None, uv=None, holes=(), depth=0.0, wall=None, floor=None):
    """A plate of the outline `loop`, from `z0` to its front at `z1`, the
    front's rim rounded by `edge`, set down by the matrix `place`. Its front
    can be of another material `face`, laid by `uv(x, y)`, and have `holes`
    in it, `depth` deep, with a `wall` and a `floor` of their own."""
    turn = place.to_3x3()
    n2 = outward(loop)
    pts = np.array(loop)
    rings = [(0.0, z0, 0.0)] + [(edge * (1 - math.cos(a)), z1 - edge * (1 - math.sin(a)), a)
                                for a in (math.pi / 2 * k / steps for k in range(steps + 1))]
    verts, normals = [], []
    for inset, z, a in rings:
        for (x, y), (nx, ny) in zip(pts - n2 * inset, n2):
            verts.append(place @ Vector((x, y, z)))
            normals.append(turn @ Vector((nx * math.cos(a), ny * math.cos(a), math.sin(a))))
    n = len(loop)
    faces = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(len(rings) - 1) for i in range(n)]
    p.add_mesh(label, verts, faces, mat, normals=normals)
    front, triangles = flat_triangles([[tuple(q) for q in pts - n2 * edge], *holes])
    ahead = turn @ Vector((0, 0, 1))
    p.add_mesh(label + "_face", [place @ Vector((x, y, z1)) for x, y in front], triangles, face or mat,
               normals=[ahead] * len(front), uvs=None if uv is None else [uv(x, y) for x, y in front])
    for hole in holes:
        m, inward = len(hole), -outward(hole)
        verts = [place @ Vector((x, y, z)) for z in (z1, z1 - depth) for x, y in hole]
        normals = [turn @ Vector((x, y, 0)) for _ in range(2) for x, y in inward]
        p.add_mesh(label + "_wall", verts, [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)], wall or mat, normals=normals)
        if floor is not None:
            p.add_mesh(label + "_floor", verts[m:], [tuple(range(m))], floor, smooth=False)


def turned(p, label, profile, center, axis, mat, sides=48, flutes=None, face=None):
    """A piece off the lathe: `profile` runs up its outside as (radius,
    height), its corners crisp where they are sharp, its top closed. `flutes`
    = (how many, how deep, from and up to which height)."""
    c = Vector(center)
    a, u, v = basis_around_axis(axis)
    q = np.array(profile, float)
    way = np.diff(q, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    theta = np.arange(sides) * math.tau / sides
    radial = np.cos(theta)[:, None] * np.array(u) + np.sin(theta)[:, None] * np.array(v)
    round_ = -np.sin(theta)[:, None] * np.array(u) + np.cos(theta)[:, None] * np.array(v)

    def ring(k, tangent):
        r, h = q[k]
        radius, slope = np.full(sides, r), np.zeros(sides)
        if flutes and flutes[2] <= h <= flutes[3]:
            count, deep = flutes[0], flutes[1]
            radius = r - deep * (0.5 - 0.5 * np.cos(count * theta))
            slope = -deep * 0.5 * count * np.sin(count * theta)
        where = np.array(c) + np.array(a) * h + radial * radius[:, None]
        n = np.array(a) * -tangent[0] + (radial - round_ * (slope / radius)[:, None]) * tangent[1]
        return where, n / np.linalg.norm(n, axis=1, keepdims=True)

    verts, normals, faces = [], [], []
    for k in range(len(way)):
        ends = []
        for end, other in ((k, k - 1), (k + 1, k + 1)):
            blend = 0 <= other < len(way) and way[k] @ way[other] > 0.80
            ends.append(ring(end, way[k] + way[other] if blend else way[k]))
        first = len(verts)
        for where, n in ends:
            verts += list(where)
            normals += list(n)
        faces += [(first + i, first + (i + 1) % sides, first + sides + (i + 1) % sides, first + sides + i) for i in range(sides)]
    p.add_mesh(label, verts, faces, mat, normals=normals)
    top = ring(len(q) - 1, (-1.0, 0.0))[0]
    p.add_mesh(label + "_top", top, [tuple(range(sides))], face or mat, normals=[a] * sides)


def ribbon(p, label, path, thick, half, mat, x=0.0, edge=0.0004, origin=(0, 0, 0)):
    """A bent strip: `path` of (z, y), `half` its half width along X."""
    q = np.array(path, float)
    way = np.gradient(q, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    side = np.stack([way[:, 1], -way[:, 0]], 1) * thick / 2
    loop = [tuple(v) for v in np.concatenate([q + side, (q - side)[::-1]])]
    place = Matrix(((0, 0, 1, origin[0] + x), (0, 1, 0, origin[1]), (1, 0, 0, origin[2]), (0, 0, 0, 1)))
    prism(p, label, loop, -half, half, mat, place, edge)


def prism(p, label, loop, z0, z1, mat, place, edge=0.0008):
    """A closed bar of the outline `loop`, both its ends rounded."""
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(loop, loop[1:] + loop[:1]))
    loop = loop if area > 0 else loop[::-1]
    n2, pts = outward(loop), np.array(loop)
    n = len(loop)
    turn, verts, normals = place.to_3x3(), [], []
    quarter = (0.0, math.pi / 4, math.pi / 2)
    rings = [(edge * (1 - math.sin(a)), z0 + edge * (1 - math.cos(a)), math.sin(a), -math.cos(a)) for a in quarter]
    rings += [(edge * (1 - math.cos(a)), z1 - edge * (1 - math.sin(a)), math.cos(a), math.sin(a)) for a in quarter]
    for inset, z, out, up in rings:
        for (x, y), (nx, ny) in zip(pts - n2 * inset, n2):
            verts.append(place @ Vector((x, y, z)))
            normals.append(turn @ Vector((nx * out, ny * out, up)))
    faces = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(len(rings) - 1) for i in range(n)]
    faces += [tuple(reversed(range(n))), tuple(range((len(rings) - 1) * n, len(rings) * n))]
    if turn.determinant() < 0:
        faces = [face[::-1] for face in faces]
    p.add_mesh(label, verts, faces, mat, normals=normals)


def screw(p, x, y, z, r=0.0028, mat=None, place=None, turn=0.5):
    """A pan-head cross screw."""
    place = place or at(x, y, z)
    c, axis = place.translation, place.to_3x3() @ Vector((0, 0, 1))
    turned(p, "screw", [(r, -0.0004), (r, r * 0.25), (r * 0.8, r * 0.52), (r * 0.45, r * 0.66)], c, axis, mat or M("steel"), 16)
    for a in (turn, turn + math.pi / 2):
        slab(p, "slot", rectangle(r * 0.5, r * 0.09, r * 0.05, steps=1), r * 0.5, r * 0.70, M("black"), place @ Matrix.Rotation(a, 4, "Z"), edge=r * 0.02, steps=1)


# --- Bodies without edges, from a distance field ---------------------------
def smooth_min(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def field_box(q, half, r):
    """A box of the half sizes `half` (each a number or one a point)."""
    d = [np.abs(q[:, k]) - half[k] + r for k in range(3)]
    return np.sqrt(sum(np.maximum(v, 0) ** 2 for v in d)) + np.minimum(np.maximum(np.maximum(d[0], d[1]), d[2]), 0) - r


def field_tube(q, path, radii, across, power=2.4):
    """A tube along `path`; `radii` = (along `across`, the other way) at each
    of its points; `power` 2 an oval, more a squarer one."""
    path, radii = np.array(path, float), np.array(radii, float)
    best, out = np.full(len(q), np.inf), np.zeros(len(q))
    for a, b, ra, rb in zip(path, path[1:], radii, radii[1:]):
        way = b - a
        t = np.clip((q - a) @ way / (way @ way), 0, 1)[:, None]
        off = q - a - way * t
        far = np.linalg.norm(off, axis=1)
        way = way / np.linalg.norm(way)
        u = np.array(across, float) - way * (way @ np.array(across, float))
        u /= np.linalg.norm(u)
        v = np.cross(way, u)
        r = ra + (rb - ra) * t
        end = off @ way
        s = (np.abs(off @ u / r[:, 0]) ** power + np.abs(off @ v / r[:, 1]) ** power + np.abs(end / r.min(1)) ** power) ** (1 / power)
        nearer = far < best
        out = np.where(nearer, (s - 1) * r.min(1), out)
        best = np.minimum(best, far)
    return out


def slope(field, q, e=2e-4):
    g = np.stack([field(q + d) - field(q - d) for d in np.eye(3) * e], 1) / (2 * e)
    return g


def settle(field, q, steps=4):
    """Moves points onto the surface."""
    for _ in range(steps):
        g = slope(field, q)
        q = q - g * (np.clip(field(q), -0.002, 0.002) / np.maximum((g * g).sum(1), 1e-3))[:, None]
    return q


def reach(field, start, way, far=0.08):
    """Where a ray from inside the body leaves it, and the surface's normal."""
    t = np.linspace(0, far, 1601)
    q = np.array(start, float) + t[:, None] * np.array(way, float) / np.linalg.norm(way)
    outside = np.nonzero(field(q) > 0)[0]
    assert len(outside) and outside[0] > 0, (start, way)
    hit = q[outside[0]][None]
    n = slope(field, hit)[0]
    return Vector(hit[0]), Vector(n / np.linalg.norm(n))


def body(p, label, field, low, high, cell, triangles, mat, origin):
    """The surface of `field` within a box, in at most so many triangles, its
    normals the field's own."""
    axes = [np.arange(low[k], high[k] + cell, cell) for k in range(3)]
    shape = tuple(len(a) for a in axes)
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    values = np.concatenate([field(points[i:i + 200000]) for i in range(0, len(points), 200000)]).reshape(shape)
    inside = values < 0
    count, total = np.zeros([n - 1 for n in shape]), np.zeros([n - 1 for n in shape] + [3])
    corner = np.stack(np.meshgrid(*[a[:-1] for a in axes], indexing="ij"), -1)
    cut = lambda k, lo, hi: tuple(slice(lo, hi) if j == k else slice(None) for j in range(3))
    for k in range(3):
        a, b = values[cut(k, 0, -1)], values[cut(k, 1, None)]
        cross = (a < 0) != (b < 0)
        t = np.where(cross, a / np.where(cross, a - b, 1.0), 0.0)
        i, j = [n for n in range(3) if n != k]
        for di in (0, 1):
            for dj in (0, 1):
                part = [slice(None)] * 3
                part[i], part[j] = slice(di, shape[i] - 1 + di), slice(dj, shape[j] - 1 + dj)
                here = cross[tuple(part)]
                offset = np.zeros(here.shape + (3,))
                offset[..., k], offset[..., i], offset[..., j] = t[tuple(part)] * cell, di * cell, dj * cell
                count += here
                total += (corner + offset) * here[..., None]
    number = np.full(count.shape, -1)
    used = count > 0
    number[used] = np.arange(used.sum())
    verts = settle(field, total[used] / count[used][:, None], 2)
    faces = []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        cross = np.argwhere(inside[cut(k, 0, -1)] != inside[cut(k, 1, None)])
        assert (cross[:, [i, j]] > 0).all() and (cross[:, i] < shape[i] - 1).all() and (cross[:, j] < shape[j] - 1).all(), f"{label} leaves its box"
        ring = []
        for di, dj in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            cellwise = cross.copy()
            cellwise[:, i] += di
            cellwise[:, j] += dj
            ring.append(number[tuple(cellwise.T)])
        quads = np.stack(ring, 1)
        leaves = inside[tuple(cross.T)]
        faces += np.where(leaves[:, None], quads, quads[:, ::-1]).tolist()
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata(verts.tolist(), [], faces)
    ob = bpy.data.objects.new(label, mesh)
    bpy.context.collection.objects.link(ob)
    thin = ob.modifiers.new("thin", "DECIMATE")
    thin.ratio = min(1.0, triangles / (2 * len(faces)))
    done = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    verts = np.array([v.co for v in done.vertices])
    faces = [tuple(face.vertices) for face in done.polygons]
    ob.to_mesh_clear()
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    verts = settle(field, verts, 2)
    normals = slope(field, verts)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    p.add_mesh(label, verts + np.array(origin), faces, mat, normals=normals)


# --- The radio stack -------------------------------------------------------
# Every unit's front in millimetres from its middle, taken off the real ones.
# print: (text, x, y, height, align); keys: (label, x, y, width, height, kind);
# knobs: (kind, x, y, where its pointer looks); screws: the locking screws.
KX155A = dict(
    height=47.0,
    glass=(-75.5, 1.0, 75.5, 18.6),
    print=[("COMM", -65, -3.6, 1.9, "center"), ("STBY", -34, -3.6, 1.8, "center"), ("PULL", -72.8, -11.0, 1.5, "center"), ("TEST", -72.8, -13.4, 1.5, "center"),
           ("OFF", -73.2, -18.6, 1.4, "center"), ("CHAN", -40.2, -18.6, 1.6, "left"), ("PULL 25K", -6.4, -21.0, 1.4, "center"),
           ("NAV", 17.5, -3.6, 1.9, "center"), ("STBY", 47.5, -3.6, 1.8, "center"), ("PULL", 9.4, -11.0, 1.5, "center"), ("IDENT", 9.4, -13.4, 1.5, "center"),
           ("TIMER", 36.5, -14.6, 1.5, "center"), ("MODE", 40.4, -18.6, 1.6, "left"), ("PULL OBS", 53.0, -21.0, 1.4, "center")],
    keys=[("swap", -44.5, -9.8, 9.6, 5.6, "cap"), ("", -44.5, -18.6, 4.0, 4.0, "dot"), ("swap", 36.5, -9.8, 9.6, 5.6, "cap"), ("", 36.5, -18.6, 4.0, 4.0, "dot")],
    knobs=[("small", -65, -13.8, -0.9), ("dual", -20, -12.2, None), ("small", 18, -13.8, 0.0), ("dual", 65, -12.2, None)],
    screws=[(-1.0, -17.5)],
)
UNITS = [
    dict(model="KMA 26 TSO", height=33.0, glass=None,
         print=[("MKR", -64.6, 10.6, 1.7, "center"), ("MKR", -64.6, -8.6, 1.3, "center"), ("MUTE", -64.6, -10.8, 1.3, "center"),
                ("HI SENS", -53, 11.0, 1.4, "left"), ("LO SENS", -53, 8.2, 1.4, "left"), ("TEST", -53, 5.4, 1.4, "left"),
                ("PILOT", -53, -2.9, 1.4, "left"), ("CREW", -53, -5.7, 1.4, "left"), ("ALL", -53, -8.5, 1.4, "left"),
                ("INTERCOM", -35, 12.6, 1.9, "center"), ("PUSH VOX", -35, 9.6, 1.4, "center"), ("VOL", -35, -9.4, 1.5, "center"),
                ("CREW", -39.4, -12.4, 1.4, "center"), ("PASS", -30.6, -12.4, 1.4, "center"),
                ("MIC", 49.4, 10.2, 1.7, "center"), ("EMG", 50.4, 0.6, 1.5, "center"), ("C1", 55.2, 7.0, 1.5, "center"), ("C2", 62.8, 9.3, 1.5, "center"), ("C3", 70.4, 7.0, 1.5, "center"),
                ("PUSH SPKR", 62.8, -13.6, 1.4, "center")],
         keys=[(label, -17.6 + 13.8 * i, y, 11.0, 10.2, "lamp") for y, row in ((7.2, ("COM1", "COM2", "COM3", "NAV1", "NAV2")), (-6.6, ("MKR", "DME", "ADF", "AUX", "MONI"))) for i, label in enumerate(row)]
         + [("", -64.6, 6.0, 3.2, 3.2, "dot"), ("", -64.6, -4.4, 3.2, 3.2, "dot")],
         knobs=[("volume", -35, 0.4, None), ("toggle", -56.6, 8.2, 0.35), ("toggle", -56.6, -5.7, -0.35), ("mode", 62.8, -2.4, -0.75)],
         screws=[(3.1, 0.3)]),
    dict(model="KLN 94 TSO", height=50.5, glass=(-53.0, -7.2, 51.0, 20.2),
         print=[("GPS", 64.5, 17.6, 2.3, "center"), ("OFF", -64.6, -8.0, 1.4, "center"), ("ON", -58.4, -8.0, 1.4, "center"), ("PULL SCAN", 64.5, -21.4, 1.4, "center")]
         + [(label, -45.5 + 10.1 * i, -10.6, 1.6, "center") for i, label in enumerate(("APT", "VOR", "NDB", "INT", "USR", "ACT", "NAV", "FPL", "SET", "AUX"))],
         keys=[(label, -44.0 + 14.6 * i, -18.6, 9.8, 5.6, "cap") for i, label in enumerate(("MSG", "OBS", "ALT", "NRST", "direct", "CLR", "ENT"))]
         + [("CRSR", 58.8, 9.6, 9.4, 5.2, "cap"), ("PROC", 70.4, 9.6, 9.4, 5.2, "cap")],
         knobs=[("small", -61.5, -15.2, 0.6), ("dual", 64.5, -6.8, None)],
         screws=[(7.0, -14.4)]),
    dict(KX155A, model="KX 155A TSO"),
    dict(KX155A, model="KX 155A TSO"),
    dict(model="KT 76C TSO", height=36.5, glass=(-61.0, -2.2, 36.0, 13.0),
         print=[("XPDR", 48, 12.0, 1.7, "center"), ("OFF", 51.0, -4.4, 1.4, "center"), ("SBY", 50.6, 1.6, 1.4, "center"), ("TST", 54.8, 7.6, 1.4, "center"), ("ON", 63.8, 10.6, 1.4, "center"), ("ALT", 73.4, 7.4, 1.4, "center")],
         keys=[("IDT", -70.2, 4.6, 10.0, 6.0, "cap")] + [(str(i), -70.6 + 14.4 * i, -11.8, 9.8, 5.8, "cap") for i in range(8)]
         + [("CLR", 48.6, -11.8, 9.8, 5.8, "cap"), ("VFR", 72.0, -11.8, 9.0, 5.8, "cap")],
         knobs=[("mode", 63.8, 0.6, 0.75)],
         screws=[(-5.8, -7.0)]),
    dict(model="KAP 140", height=33.5, glass=(-61.0, -3.2, 36.0, 12.2),
         print=[("PULL ROTATE", 64.4, -13.0, 1.2, "center")],
         keys=[(label, x, -9.8, 9.8, 5.8, "cap") for label, x in (("AP", -70.2), ("HDG", -40), ("NAV", -24.6), ("APR", -9.2), ("REV", 6.2), ("ALT", 21.6))]
         + [("UP", 44.6, 0.8, 8.6, 5.4, "cap"), ("DN", 44.6, -7.0, 8.6, 5.4, "cap"), ("ARM", 52.6, 8.8, 9.0, 5.0, "cap"), ("BARO", 65.4, 8.8, 9.8, 5.0, "cap"), ("", -70.2, 0.6, 2.6, 2.6, "eye")],
         knobs=[("dual", 65.4, -2.8, None)],
         screws=[(44.0, 12.6)]),
]
STACK_Y = (f.STACK_TOP + f.STACK_BOTTOM) / 2
STACK_HEIGHT = f.STACK_TOP - f.STACK_BOTTOM
UNIT_HALF = 0.0792
UNIT_GAP = (STACK_HEIGHT - sum(u["height"] for u in UNITS) * MM) / (len(UNITS) - 1)
RADIO_Z = f.PANEL_Z + 0.002        # The units' faces.
GLASS_DEEP = 0.0016
LIT_AHEAD = 0.0006                 # The lit characters, off the unlit glass.


def unit_middles():
    """Each unit's middle, up from the stack's."""
    y, out = STACK_HEIGHT / 2, []
    for unit in UNITS:
        out.append(y - unit["height"] * MM / 2)
        y -= unit["height"] * MM + UNIT_GAP
    return out


def arrow(c, x, y, length, size, way, ink):
    """An arrow's shaft and head, its tip at (x, y)."""
    c.fill(paint.line(x - way * length, y, x - way * size * 0.5, y, size * 0.28), **ink)
    c.fill(paint.polygon([(x, y), (x - way * size, y + size * 0.55), (x - way * size, y - size * 0.55)]), **ink)


def paint_key(c, x, y, w, h, label, kind):
    black = dict(color=INK, rough=0.5)
    c.fill(paint.box(x, y, w / 2 + 0.0009, h / 2 + 0.0009, 0.001), soft=0.0008, color="#08090a", shade=0.35)
    if kind == "cap":
        c.fill(paint.box(x, y, w / 2, h / 2), color=KEYCAP, rough=0.42)
        if label == "swap":
            for way in (1, -1):
                arrow(c, x + way * 0.0034, y, 0.0034, 0.0021, way, black)
        elif label == "direct":
            c.text("D", x - 0.0005, y, 0.0026, **black)
            arrow(c, x + 0.0035, y, 0.0068, 0.0017, 1, black)
        else:
            c.text(label, x, y, 0.0024 if len(label) < 4 else 0.0021, **black)
    elif kind == "lamp":
        c.fill(paint.box(x, y, w / 2, h / 2), color="#4b5054", rough=0.32)
        c.fill(paint.outlined(paint.box(x, y, w / 2 - 0.0009, h / 2 - 0.0009, 0.0006), 0.0003), color="#5e6468")
        c.text(label, x, y + 0.0014, 0.0019, color="#f2f1ea", rough=0.5)
        c.fill(paint.box(x, y - 0.0026, 0.0030, 0.0006, 0.0003), color="#23382a", rough=0.2)
    elif kind == "dot":
        c.fill(paint.circle(x, y, w / 2), color=KEYCAP, rough=0.42)
    else:
        assert kind == "eye", kind
        c.fill(paint.circle(x, y, w / 2), color="#57514c", rough=0.15)


@lru_cache(maxsize=None)
def stack_canvas():
    """All the units' fronts: their print, keys and lamps."""
    c = Canvas("radios", 2 * UNIT_HALF, STACK_HEIGHT, 7900, FACE, rough=0.46)
    white = dict(color=PRINT, rough=0.55)
    x, y = c.grid()
    cloud = np.sin(x * 61 + 2.1 * np.sin(y * 47)) * np.sin(y * 83 + 1.7 * np.sin(x * 39))
    c.rough += 0.035 * cloud.astype(np.float32)
    for unit, middle in zip(UNITS, unit_middles()):
        half = unit["height"] * MM / 2
        c.fill(paint.outlined(paint.box(0, middle, UNIT_HALF, half, 0.0015), 0.0030), soft=0.0024, shade=0.72)
        for kind, kx, ky, _ in unit["knobs"]:
            r = {"dual": 0.0102, "mode": 0.0092, "small": 0.0048, "volume": 0.0068, "toggle": 0.0026}[kind]
            c.fill(paint.circle(kx * MM, middle + ky * MM, r), soft=0.0040, shade=0.30, color="#1a1b1d")
        c.fill(paint.outlined(paint.box(0, middle, UNIT_HALF - 0.0012, half - 0.0010, 0.0010), 0.00032), **white)
        name = (-UNIT_HALF + 0.0040, middle + half - 0.0024)
        c.text("BENDIX/KING", *name, 0.00135, align="left", **white)
        c.text(unit["model"], UNIT_HALF - 0.0040, name[1], 0.00135, align="right", **white)
        if unit["glass"]:
            x0, y0, x1, y1 = (v * MM for v in unit["glass"])
            c.fill(paint.outlined(paint.box((x0 + x1) / 2, middle + (y0 + y1) / 2, (x1 - x0) / 2 + 0.0008, (y1 - y0) / 2 + 0.0008, 0.0010), 0.0014), soft=0.0006, color="#17181a", rough=0.35)
        for body_, tx, ty, size, align in unit["print"]:
            c.text(body_, tx * MM, middle + ty * MM, size * MM, align=align, **white)
        for label, kx, ky, w, h, kind in unit["keys"]:
            paint_key(c, kx * MM, middle + ky * MM, w * MM, h * MM, label, kind)
        for sx, sy in unit["screws"]:
            sx, sy = sx * MM, middle + sy * MM
            c.fill(paint.circle(sx, sy, 0.0017), soft=0.0004, color="#0b0c0d", shade=0.4)
            c.fill(paint.circle(sx, sy, 0.0013), color="#8a8d90", rough=0.35, metal=1.0)
            c.fill(paint.polygon([(sx + 0.0008 * math.cos(k * math.pi / 3), sy + 0.0008 * math.sin(k * math.pi / 3)) for k in range(6)]), color="#050506", rough=0.8, metal=0.0, shade=0.3)
    for letter, dy, lamp in (("O", 7.6, "#2456b8"), ("M", 0.4, "#d79a1c"), ("I", -6.8, "#d9dad6")):
        cx, cy = -0.0722, unit_middles()[0] + dy * MM
        c.fill(paint.box(cx, cy, 0.0034, 0.0034, 0.0004), color="#0a0b0c", shade=0.4)
        c.fill(paint.box(cx, cy, 0.0029, 0.0030, 0.0004), color=lamp, rough=0.22)
        c.text(letter, cx, cy, 0.0036, color=INK)
    c.fill(paint.box(-0.0722, unit_middles()[1] - 0.0008, 0.0028, 0.0200, 0.0008), color="#0c0d0e", shade=0.5)   # The GPS's data card.
    c.fill(paint.box(-0.0722, unit_middles()[1] + 0.0100, 0.0024, 0.0050, 0.0006), color="#3d4044", rough=0.4)
    return c


def knob(p, kind, x, y, z, pointer):
    """A radio's knob on its face at `z`; `pointer` clockwise from the top."""
    black, axis = M("plastic_black"), (0, 0, 1)

    def barrel(label, r, low, high, count, deep=0.0005, face=None):
        turned(p, label, [(r, low), (r, low + 0.0006), (r - 0.0001, high - 0.0010), (r - 0.0004, high - 0.0004), (r - 0.0012, high)],
               (x, y, z), axis, black, count * 4, (count, deep, low + 0.0005, high - 0.0009), face)

    if kind == "dual":
        barrel("knob_outer", 0.0096, 0.0010, 0.0088, 36)
        barrel("knob_inner", 0.0064, 0.0086, 0.0190, 26)
    elif kind == "volume":
        barrel("knob_outer", 0.0066, 0.0010, 0.0070, 26)
        barrel("knob_inner", 0.0044, 0.0068, 0.0150, 18, face=M("dark_metal"))
    elif kind == "toggle":
        turned(p, "nut", [(0.0024, 0.0), (0.0024, 0.0010), (0.0019, 0.0014)], (x, y, z), axis, M("steel"), 12)
        way = Vector((0, math.sin(pointer), math.cos(pointer)))
        turned(p, "bat", [(0.0007, 0.0), (0.0012, 0.0062), (0.0011, 0.0068), (0.0006, 0.0072)], (x, y, z), way, M("chrome"), 12)
    else:
        assert kind in ("small", "mode"), kind
        if kind == "mode":
            turned(p, "skirt", [(0.0088, 0.0008), (0.0088, 0.0030), (0.0080, 0.0042), (0.0066, 0.0046)], (x, y, z), axis, black, 48)
            barrel("knob", 0.0064, 0.0044, 0.0170, 24)
            low, high, top, wide = 0.0055, 0.0085, 0.00462, 0.0007
        else:
            barrel("knob", 0.0042, 0.0010, 0.0118, 18, 0.0004)
            low, high, top, wide = 0.0004, 0.0029, 0.0118, 0.00035
        slab(p, "pointer", rectangle(wide, (high - low) / 2, wide * 0.4, 0, (high + low) / 2, 1), top - 0.0004, top + 0.0002, M("print"),
             at(x, y, z) @ Matrix.Rotation(-pointer, 4, "Z"), 0.0001, 1)


def radio_stack(p):
    c = stack_canvas()
    front = c.material()
    glass = plain("display_glass", "#120908", 0.07)
    black = M("plastic_black")
    for unit, middle in zip(UNITS, unit_middles()):
        cy = STACK_Y + middle
        half = unit["height"] * MM / 2
        holes = []
        if unit["glass"]:
            x0, y0, x1, y1 = (v * MM for v in unit["glass"])
            holes = [rectangle((x1 - x0) / 2, (y1 - y0) / 2, 0.0010, (x0 + x1) / 2, (y0 + y1) / 2)]
        slab(p, "unit", rectangle(UNIT_HALF, half, 0.0014), -0.016, 0, black, at(f.STACK_X, cy, RADIO_Z), 0.0007, 2,
             front, lambda x, y: c.uv(x, y + middle), holes, GLASS_DEEP, black, glass)
        for _, kx, ky, w, h, kind in unit["keys"]:
            w, h, kx, ky = w * MM / 2, h * MM / 2, kx * MM, ky * MM
            loop = rectangle(w, h, 0.0007) if kind in ("cap", "lamp") else ellipse(w, h, 16)
            high = {"cap": 0.0024, "lamp": 0.0014, "dot": 0.0020, "eye": 0.0006}[kind]
            slab(p, "key", loop, -0.0002, high, M("plastic_ivory") if kind in ("cap", "dot") else M("plastic_grey"), at(f.STACK_X + kx, cy + ky, RADIO_Z), 0.0004, 2,
                 front, lambda x, y: c.uv(x + kx, y + ky + middle))
        for kind, kx, ky, pointer in unit["knobs"]:
            knob(p, kind, f.STACK_X + kx * MM, cy + ky * MM, RADIO_Z, pointer)
    middle = unit_middles()[1] + 0.0100
    slab(p, "card", rectangle(0.0024, 0.0050, 0.0005), -0.0002, 0.0028, M("plastic_grey"), at(f.STACK_X - 0.0722, STACK_Y + middle, RADIO_Z), 0.0004)
    # The rails the trays hang in, and the dark behind it all.
    rail = (f.STACK_HALF_WIDTH - UNIT_HALF - 0.0008) / 2
    for side in (1, -1):
        x = f.STACK_X + side * (f.STACK_HALF_WIDTH - rail)
        slab(p, "rail", rectangle(rail - 0.0002, STACK_HEIGHT / 2 - 0.0004, 0.0006), -0.013, 0, M("plastic_black"), at(x, STACK_Y, f.PANEL_Z - 0.0012), 0.0005)
    p.box("stack_back", (f.STACK_X, STACK_Y, f.PANEL_Z - 0.022), (f.STACK_HALF_WIDTH + 0.004, STACK_HEIGHT / 2 + 0.004, 0.006), M("black"))


# --- What the radios show --------------------------------------------------
SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg", " ": "", "-": "g"}


def digits(c, text, x, y, height, color=RED_DIGIT):
    """Leaning seven-segment figures from `x` on, their middle at `y`; the
    segments that are off show faintly."""
    w, h, thick, lean = height * 0.50, height / 2, height * 0.105, 0.14
    ends = dict(a=(0, 1, 1, 1), b=(1, 1, 1, 0), c=(1, 0, 1, -1), d=(0, -1, 1, -1), e=(0, 0, 0, -1), f=(0, 1, 0, 0), g=(0, 0, 1, 0))
    faint = paint.rgb(color) * 0.10
    for figure in text:
        if figure == ".":
            c.fill(paint.circle(x - height * 0.17, y - h, thick * 0.70), glow=color)
            x += height * 0.10
            continue
        for name, (x0, y0, x1, y1) in ends.items():
            px, py, qx, qy = x + x0 * w + y0 * h * lean, y + y0 * h, x + x1 * w + y1 * h * lean, y + y1 * h
            along = np.array((qx - px, qy - py)) / math.hypot(qx - px, qy - py) * thick * 0.62
            c.fill(paint.line(px + along[0], py + along[1], qx - along[0], qy - along[1], thick), glow=color if name in SEGMENTS[figure] else faint)
        x += height * 0.80


def lit(name, unit):
    x0, y0, x1, y1 = (v * MM for v in unit["glass"])
    return Canvas(name, x1 - x0 - 0.0004, y1 - y0 - 0.0004, 7800, "#050404", rough=0.12)


def navcom_screen(name, comm, nav):
    c = lit(name, KX155A)
    for x, text in ((-0.0700, comm[0]), (-0.0335, comm[1]), (0.0045, nav[0]), (0.0395, nav[1])):
        digits(c, text, x, 0.0030, 0.0072)
    c.fill(paint.box(-0.0010, 0.0006, 0.0003, 0.0066, 0.0002), glow=RED_DIGIT)
    return c


def gps_screen():
    """The KLN 94's map page: the Inn valley, track up, on the way in."""
    c = lit("gps", UNITS[1])
    w, h = c.width / 2, c.height / 2
    cyan, magenta, white, green = "#46d8ff", "#ff4fd8", "#f2f4f4", "#58f07c"
    left = -w + 0.0300
    c.fill(paint.box((left + w) / 2, 0, (w - left) / 2, h), glow="#04101f")

    def road(points, width, color):
        for a, b in zip(points, points[1:]):
            c.fill(paint.line(*a, *b, width, square=False), glow=color)

    # High ground either side of the valley, the river, and the frontier.
    def slopes(edge, side, color):
        """What is higher than a contour line, out to the screen's edge."""
        xs = np.linspace(left, w, 70)
        line = f.monotone(np.linspace(left, w, len(edge)), np.array(edge) * MM, xs) + 0.00025 * np.sin(xs * 2900) + 0.0002 * np.sin(xs * 5300 + 1)
        c.fill(paint.polygon([*zip(xs, line), (w, side * h), (left, side * h)]), glow=color)

    slopes((5.6, 7.4, 5.0, 7.6, 5.2, 6.4, 8.0), 1, "#2b2410")
    slopes((8.6, 10.2, 7.6, 10.4, 8.0, 9.2, 10.8), 1, "#54380f")
    slopes((-5.0, -4.2, -7.0, -4.6, -6.6, -5.2, -4.0), -1, "#2b2410")
    slopes((-8.4, -6.8, -9.6, -7.2, -9.4, -8.0, -6.6), -1, "#54380f")
    xs = np.linspace(left, w, 60)
    river = f.monotone(np.linspace(left, w, 7), np.array((-1.4, 0.6, -0.8, 1.2, 0.2, 1.8, 1.2)) * MM, xs) + 0.0002 * np.sin(xs * 3100)
    road(list(zip(xs, river)), 0.0004, "#2f6bff")
    border = f.monotone(np.linspace(left, w, 5), np.array((11.0, 11.8, 10.9, 12.0, 11.4)) * MM, xs)
    road(list(zip(xs[::2], border[::2])), 0.0002, "#8a8f94")
    field, beacon = (-0.0060, -0.0016), (0.0380, 0.0060)
    road([field, beacon], 0.0006, magenta)
    for (x, y), name in ((field, "LOWI"), (beacon, "RTT")):
        c.fill(paint.ring(x, y, 0.0009, 0.0014), glow=cyan)
        c.fill(paint.line(x - 0.0019, y - 0.0005, x + 0.0019, y + 0.0005, 0.0004), glow=cyan)
        c.text(name, x, y + 0.0030, 0.0019, glow=white)
    way = np.subtract(field, beacon) / math.dist(field, beacon)
    nose, side = np.add(field, -way * 0.0230), np.array((-way[1], way[0]))
    c.fill(paint.polygon([tuple(nose), tuple(nose - way * 0.0034 + side * 0.0016), tuple(nose - way * 0.0025), tuple(nose - way * 0.0034 - side * 0.0016)]), glow=white)
    c.text("5nm", w - 0.0010, -h + 0.0018, 0.0017, align="right", glow=green)
    c.fill(paint.line(left, -h, left, h, 0.0003), glow="#6d7478")
    for i, (text, color) in enumerate((("LOWI", cyan), ("5.4nm", white), ("108kt", white), ("DTK 257°", green), ("TK  256°", green))):
        c.text(text, -w + 0.0014, h - 0.0026 - i * 0.0044, 0.0024, align="left", glow=color)
    c.text("NAV 4", -w + 0.0014, -h + 0.0016, 0.0018, align="left", glow=SCREEN_AMBER)
    c.text("enr-leg", left - 0.0010, -h + 0.0016, 0.0018, align="right", glow=SCREEN_AMBER)
    return c


def transponder_screen():
    c = lit("transponder", UNITS[4])
    c.text("FL", -0.0385, -0.0005, 0.0026, glow=RED_DIGIT)
    digits(c, "042", -0.0350, 0.0016, 0.0062)
    c.text("ALT", -0.0060, 0.0036, 0.0026, glow=RED_DIGIT)
    c.text("R", -0.0060, -0.0030, 0.0026, glow=RED_DIGIT)
    digits(c, "7000", 0.0200, 0.0016, 0.0062)
    return c


def autopilot_screen():
    c = lit("autopilot", UNITS[5])
    for text, x, y, size in (("ROL", -0.0400, 0.0034, 0.0036), ("ALT", -0.0180, 0.0034, 0.0036), ("NAV", -0.0400, -0.0036, 0.0025), ("FT", 0.0415, -0.0002, 0.0024)):
        c.text(text, x, y, size, glow=RED_DIGIT)
    c.text("AP", -0.0290, 0.0034, 0.0028, glow=RED_DIGIT)
    c.fill(paint.outlined(paint.box(-0.0290, 0.0034, 0.0027, 0.0022, 0.0004), 0.0003), glow=RED_DIGIT)
    c.text("ARM", -0.0325, -0.0036, 0.0016, glow=RED_DIGIT)
    digits(c, "4500", 0.0170, 0.0008, 0.0064)
    return c


def displays():
    p = Part("displays", (f.STACK_X, STACK_Y, f.PANEL_Z))
    screens = [gps_screen(), navcom_screen("navcom-1", ("120.10", "119.27"), ("111.10", "113.10")),
               navcom_screen("navcom-2", ("119.27", "121.50"), ("113.10", "111.10")), transponder_screen(), autopilot_screen()]
    for c, unit, middle in zip(screens, UNITS[1:], unit_middles()[1:]):
        x0, y0, x1, y1 = (v * MM for v in unit["glass"])
        p.panel_quad(c.name, c, (f.STACK_X + (x0 + x1) / 2, STACK_Y + middle + (y0 + y1) / 2, RADIO_Z - GLASS_DEEP + LIT_AHEAD), c.material(glow=0.14))
    return p


# --- What is fixed to the panel round the controls -------------------------
def placard(p, label, lines, center, half, size, place=None, density=6000, color="#1f2123"):
    """A small engraved plate; `lines` of white capitals."""
    c = Canvas(f"placard-{label}", 2 * half[0], 2 * half[1], density, color, rough=0.45)
    for i, line in enumerate(lines):
        c.text(line, 0, ((len(lines) - 1) / 2 - i) * size * 1.55, size, color=PRINT)
    slab(p, label, rectangle(*half, 0.0012), -0.0003, 0.0010, M("plastic_black"), place or at(*center), 0.0004, 2, c.material(), c.uv)


def shaft_collars(p):
    for x in f.SEAT_X:
        centre = (x, f.YOKE_Y, f.PANEL_Z)
        turned(p, "escutcheon", [(0.0345, 0.0), (0.0345, 0.0016), (0.0338, 0.0024), (0.0290, 0.0030), (0.0262, 0.0052), (0.0232, 0.0095), (0.0200, 0.0122), (0.0190, 0.0126)],
               centre, (0, 0, 1), M("plastic_black"), 64)
        turned(p, "collar", [(0.0178, 0.0120), (0.0178, 0.0165), (0.0170, 0.0174), (0.0136, 0.0174)], centre, (0, 0, 1), M("dark_metal"), 48, face=M("black"))
        for k in range(4):
            a = math.pi / 4 + k * math.pi / 2
            screw(p, x + 0.0300 * math.cos(a), f.YOKE_Y + 0.0300 * math.sin(a), f.PANEL_Z + 0.0027, 0.0021, turn=a)


def plunger_collars(p):
    x, y = f.THROTTLE
    centre = (x, y, f.PANEL_Z)
    hexagon = f.rounded([(0.0215 * math.cos(k * math.pi / 3), 0.0215 * math.sin(k * math.pi / 3)) for k in range(6)], 0.0012, 2)
    slab(p, "throttle_nut", hexagon, 0, 0.0034, M("steel"), at(*centre), 0.0007)
    turned(p, "friction_lock", [(0.0168, 0.0032), (0.0168, 0.0040), (0.0166, 0.0088), (0.0158, 0.0096), (0.0072, 0.0096)], centre, (0, 0, 1), M("steel"), 144, (36, 0.0006, 0.0039, 0.0089), face=M("black"))
    x, y = f.MIXTURE
    centre = (x, y, f.PANEL_Z)
    turned(p, "mixture_base", [(0.0195, 0.0), (0.0195, 0.0016), (0.0188, 0.0024), (0.0150, 0.0026)], centre, (0, 0, 1), M("plastic_black"), 48)
    hexagon = f.rounded([(0.0140 * math.cos(k * math.pi / 3), 0.0140 * math.sin(k * math.pi / 3)) for k in range(6)], 0.0010, 2)
    slab(p, "mixture_nut", hexagon, 0.0024, 0.0070, M("dark_metal"), at(*centre), 0.0006)
    turned(p, "mixture_bush", [(0.0092, 0.0068), (0.0092, 0.0092), (0.0084, 0.0100), (0.0062, 0.0100)], centre, (0, 0, 1), M("steel"), 32, face=M("black"))
    for label, lines, (x, y) in (("throttle", ("THROTTLE", "PUSH OPEN"), f.THROTTLE), ("mixture", ("MIXTURE", "PULL LEAN"), f.MIXTURE)):
        placard(p, label, lines, (x, y + 0.0312, f.PANEL_Z + 0.0003), (0.0170, 0.0052), 0.0026)


FLAP_HANDLE = (0.030, 0.082)       # FIXED: up from and aft of the hinge, at rest.
FLAP_DETENT = 0.24                 # FIXED: radians down a detent.
FLAP_PLATE = (0.0205, 0.0390)      # Half its width and height.


def flap_marks():
    """How high the handle stands at each detent, from the hinge."""
    up, aft = FLAP_HANDLE
    return [math.hypot(up, aft) * math.sin(math.atan2(up, aft) - k * FLAP_DETENT) for k in range(4)]


def flap_plate(p):
    hx, hy = FLAP_PLATE
    c = Canvas("flap-plate", 2 * hx, 2 * hy, 8000, "#232527", rough=0.45)
    white = dict(color=PRINT, rough=0.55)
    c.fill(paint.outlined(paint.box(0, 0, hx - 0.0014, hy - 0.0014, 0.0016), 0.0003), **white)
    marks = flap_marks()
    # The speeds each setting may be flown at, blue up to 110, white up to 85.
    strip = -0.0040
    c.fill(paint.box(strip, (marks[0] + marks[1]) / 2 - 0.0012, 0.0016, (marks[0] - marks[1]) / 2 + 0.0012), color="#5db7de")
    c.fill(paint.box(strip, (marks[1] + marks[3]) / 2 - 0.0012, 0.0016, (marks[1] - marks[3]) / 2 - 0.0012), color="#ececea")
    for y, label in zip(marks, ("UP", "10°", "20°", "FULL")):
        c.fill(paint.line(strip - 0.0016, y, strip + 0.0046, y, 0.0006), **white)
        c.text(label, strip - 0.0028, y, 0.0028, align="right", **white)
    for y, speed in (((marks[0] + marks[1]) / 2, "110"), ((marks[1] + marks[3]) / 2, "85")):
        c.text(speed, 0.0132, y + 0.0018, 0.0030, **white)
        c.text("KIAS", 0.0132, y - 0.0022, 0.0020, **white)
    c.text("WING FLAPS", 0, hy - 0.0044, 0.0024, **white)
    slot = 0.0062, 0.0240
    c.fill(paint.box(0.0045, 0, 0.0034, slot[1] + 0.0012, 0.0030), soft=0.0014, color="#0d0e0f", shade=0.4)
    slab(p, "flap_plate", rectangle(hx, hy, 0.0030), 0, 0.0016, M("plastic_black"), at(f.FLAPS[0], f.FLAPS[1] - 0.0010, f.PANEL_Z), 0.0006, 2, c.material(),
         c.uv, [rectangle(0.0026, slot[1], 0.0024)], 0.0014, M("black"), M("black"))
    for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        screw(p, f.FLAPS[0] + x * (hx - 0.0040), f.FLAPS[1] - 0.0010 + y * (hy - 0.0040), f.PANEL_Z + 0.0018, 0.0018, M("dark_metal"), turn=0.4 + x)


# --- The pedestal ----------------------------------------------------------
PED_LEFT, PED_RIGHT, PED_AFT = f.PEDESTAL
PED_FRONT, PED_TOP, PED_FOOT = -0.620, f.PANEL_BOTTOM - 0.002, -0.836
PED_ROUND, PED_LIP = 0.012, 0.006          # Its upright edges' radius and the top's.
PED_CORNER, PED_SIDE = 0.030, 0.150       # How much of `u` a corner and a side take.
# Its aft face from the floor up: upright, a ramp for the fuel selector, and
# a back that leaves half the trim wheel standing out.
PED_PROFILE = np.array([(PED_FOOT, PED_AFT), (-0.728, PED_AFT), (-0.652, -0.455), (PED_TOP, -0.478)])


def pedestal_z(y):
    """The aft face, its bends eased."""
    return float(np.mean(np.interp(y + np.linspace(-0.008, 0.008, 17), PED_PROFILE[:, 0], PED_PROFILE[:, 1])))


def on_pedestal(x, y, off=0.0):
    """A frame on the aft face: x right, y up along it, z out of it."""
    up = Vector((0, 0.002, pedestal_z(y + 0.001) - pedestal_z(y - 0.001))).normalized()
    out = Vector((1, 0, 0)).cross(up)
    c = Vector((x, y, pedestal_z(y))) + out * off
    return Matrix(((1, up.x, out.x, c.x), (0, up.y, out.y, c.y), (0, up.z, out.z, c.z), (0, 0, 0, 1)))


def pedestal_at(u, v):
    """Its sheet: `u` is x on the aft face and runs on round either corner
    and forward along the side; `v` is y, and runs on over the top's edge."""
    r, over = PED_ROUND, 0.0
    if v > PED_TOP - PED_LIP:
        a = (v - PED_TOP + PED_LIP) / 0.02 * math.pi / 2
        over, v = PED_LIP * (1 - math.cos(a)), PED_TOP - PED_LIP + PED_LIP * math.sin(a)
    z = pedestal_z(v) - over
    low, high = PED_LEFT + r, PED_RIGHT - r
    if low <= u <= high:
        return (u, v, z)
    side, past = (1, u - high) if u > high else (-1, low - u)
    edge = high if side > 0 else low
    if past <= PED_CORNER:
        a = past / PED_CORNER * math.pi / 2
        return (edge + side * (r - over) * math.sin(a), v, z - (r - over) * (1 - math.cos(a)))
    back = z - (r - over)
    return (edge + side * (r - over), v, back + (PED_FRONT - back) * (past - PED_CORNER) / PED_SIDE)


TRIM_PLATE = (0.1845, f.TRIM[1], 0.0280, 0.0675)      # x, y, half width and height.


def trim_loops():
    """The wheel's slot and the pointer's, from the trim plate's middle."""
    return rectangle(0.0112, 0.0580, 0.0108, f.TRIM[0] - TRIM_PLATE[0] + 0.0050, 0), rectangle(0.0021, 0.0230, 0.0020, -0.0148, -0.0020)


def pedestal(p):
    ends = PED_LEFT + PED_ROUND - PED_CORNER - PED_SIDE, PED_RIGHT - PED_ROUND + PED_CORNER + PED_SIDE
    top = PED_TOP - PED_LIP + 0.02
    outline = f.dense([(ends[0], PED_FOOT), (ends[1], PED_FOOT), (ends[1], top), (ends[0], top)], 0.012)
    tx, ty, hx, hy = TRIM_PLATE
    window = [(tx + x, ty + y) for x, y in rectangle(hx - 0.004, hy - 0.004, 0.003)]
    p.surface("pedestal", outline, [window], pedestal_at, M("trim_dark"), (0.0075, 0.010))
    turn = np.linspace(0, PED_CORNER, 9)
    rim = [ends[0], *(PED_LEFT + PED_ROUND - turn[::-1]), *(PED_RIGHT - PED_ROUND + turn), ends[1]]
    p.add_mesh("pedestal_top", [pedestal_at(u, top) for u in rim], [tuple(range(len(rim)))], M("trim_dark"), normals=[(0, 1, 0)] * len(rim))
    # A kick strip that follows the floor.
    foot = f.rounded([(PED_LEFT - 0.003, -PED_FRONT), (PED_LEFT - 0.003, -PED_AFT - 0.003), (PED_RIGHT + 0.003, -PED_AFT - 0.003), (PED_RIGHT + 0.003, -PED_FRONT)],
                     [0.001, 0.014, 0.014, 0.001], 6)
    foot = np.array(f.dense(foot, 0.03))
    n2, n = outward([tuple(q) for q in foot]), len(foot)
    verts, normals = [], []
    for inset, up, a in ((0.0, 0.0, 0.0), (0.0, 0.0220, 0.0), (0.0006, 0.0234, math.pi / 4), (0.0020, 0.0240, math.pi / 2), (0.0060, 0.0240, math.pi / 2)):
        for (x, z), (nx, nz) in zip(foot - n2 * inset, n2):
            verts.append((x, ground(x, -z) + up, -z))
            normals.append((nx * math.cos(a), math.sin(a), -nz * math.cos(a)))
    p.add_mesh("kick_strip", verts, [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(4) for i in range(n)], M("plastic_black"), normals=normals)
    for x in (PED_LEFT, PED_RIGHT):
        side = 1 if x == PED_RIGHT else -1
        turn = Matrix.Rotation(side * math.pi / 2, 4, "Y")
        for y, z in ((-0.545, -0.560), (-0.690, -0.560), (-0.800, -0.560), (-0.800, -0.430)):
            screw(p, 0, 0, 0, 0.0034, place=at(x + side * 0.0004, y, z) @ turn, turn=y * 40)


def trim_plate(p):
    """The bezel the trim wheel stands in, with its take-off pointer."""
    x, y, hx, hy = TRIM_PLATE
    c = Canvas("trim-plate", 2 * hx, 2 * hy, 6000, "#2b2d30", rough=0.5)
    white = dict(color=PRINT, rough=0.6)
    wheel, pointer = trim_loops()
    for loop in (wheel, pointer):
        c.fill(paint.outlined(paint.polygon(loop), 0.0012), soft=0.0012, color="#121314", shade=0.55)
    for i, word in enumerate(("NOSE", "DOWN")):
        c.text(word, -0.0160, 0.0560 - i * 0.0052, 0.0032, **white)
    for i, word in enumerate(("NOSE", "UP")):
        c.text(word, -0.0160, -0.0508 - i * 0.0052, 0.0032, **white)
    for y0, way in ((0.0375, 1), (-0.0395, -1)):
        c.fill(paint.polygon([(-0.0160, y0 + way * 0.0050), (-0.0182, y0), (-0.0138, y0)][::way]), **white)
    c.text("TAKE-OFF", -0.0222, -0.0020, 0.0030, turn=-math.pi / 2, **white)
    c.fill(paint.line(-0.0200, -0.0020, -0.0172, -0.0020, 0.0008), **white)
    place = on_pedestal(x, y)
    slab(p, "trim_plate", rectangle(hx, hy, 0.0060, steps=5), -0.001, 0.0032, M("plastic_black"), place, 0.0014, 3, c.material(), c.uv,
         [wheel, pointer], 0.058, M("plastic_black"), M("black"))
    slab(p, "pointer", rectangle(0.0019, 0.0009, 0.0004, -0.0148, -0.0020, 1), -0.0060, 0.0026, M("print"), place, 0.0003, 1)


def fuel_selector(p):
    x, y = 0.2230, -0.6900
    place = on_pedestal(x, y)
    c = Canvas("fuel-selector", 0.104, 0.080, 5600, "#26282a", rough=0.48)
    white = dict(color=PRINT, rough=0.6)
    c.fill(paint.outlined(paint.box(0, 0, 0.0498, 0.0378, 0.0030), 0.0004), **white)
    centre = -0.0050
    c.fill(paint.arc(0, centre, 0.0262, 0.0274, -math.pi / 2, math.pi / 2), color="#3da35a")
    c.fill(paint.circle(0, centre, 0.0190), soft=0.010, shade=0.55)
    for angle, name, gallons in ((-math.pi / 2, "LEFT", "26.5 GAL"), (0.0, "BOTH", "53.0 GAL"), (math.pi / 2, "RIGHT", "26.5 GAL")):
        c.fill(paint.tick(0, centre, angle, 0.0230, 0.0300, 0.0012), **white)
        tx, ty = (0.0, centre + 0.0355) if angle == 0 else (math.copysign(0.0395, angle), centre + 0.0010)
        c.text(name, tx, ty + 0.0024, 0.0040, **white)
        c.text(gallons, tx, ty - 0.0024, 0.0025, **white)
    c.text("TAKEOFF", -0.0385, 0.0232, 0.0024, **white)
    c.text("LANDING", -0.0385, 0.0196, 0.0024, **white)
    c.text("ALL FLIGHT", 0.0378, 0.0232, 0.0024, **white)
    c.text("ATTITUDES", 0.0378, 0.0196, 0.0024, **white)
    c.text("FUEL", -0.0250, -0.0300, 0.0030, **white)
    c.text("SELECTOR", 0.0250, -0.0300, 0.0030, **white)
    slab(p, "fuel_plate", rectangle(0.0520, 0.0400, 0.0040, steps=4), -0.003, 0.0016, M("plastic_black"), place, 0.0007, 2, c.material(), c.uv)
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        screw(p, 0, 0, 0, 0.0022, place=place @ at(sx * 0.0465, sy * 0.0345, 0.0018), turn=sx + sy * 0.4)
    # A pointed handle, straight up at BOTH.
    hub = place @ at(0, centre, 0)
    out = hub.to_3x3() @ Vector((0, 0, 1))
    turned(p, "fuel_hub", [(0.0165, 0.0014), (0.0165, 0.0060), (0.0155, 0.0072), (0.0110, 0.0076)], hub.translation, out, M("plastic_red"), 40)
    handle = f.rounded([(-0.0062, -0.0210), (0.0062, -0.0210), (0.0078, 0.0040), (0.0018, 0.0245), (-0.0018, 0.0245), (-0.0078, 0.0040)], [0.004, 0.004, 0.01, 0.0015, 0.0015, 0.01], 4)
    slab(p, "fuel_handle", handle, 0.0070, 0.0230, M("plastic_red"), hub, 0.0022, 4)
    slab(p, "fuel_mark", rectangle(0.0008, 0.0070, 0.0004, 0, 0.0145, 1), 0.0226, 0.0233, M("print"), hub, 0.0002, 1)
    # Low down: the shut-off, pulled to close.
    x, y = 0.2620, -0.7850
    face = pedestal_z(y)
    placard(p, "shutoff", ("FUEL SHUT-OFF", "PULL OFF"), (x, y + 0.0265, face + 0.0003), (0.0215, 0.0056), 0.0027, color="#8e1d19")
    turned(p, "shutoff_base", [(0.0130, -0.001), (0.0130, 0.0022), (0.0120, 0.0032), (0.0070, 0.0034)], (x, y, face), (0, 0, 1), M("steel"), 32)
    turned(p, "shutoff_knob", [(0.0060, 0.0030), (0.0060, 0.0090), (0.0074, 0.0120), (0.0140, 0.0136), (0.0150, 0.0148), (0.0150, 0.0206), (0.0140, 0.0220), (0.0115, 0.0226)],
           (x, y, face), (0, 0, 1), M("plastic_red"), 96, (24, 0.0009, 0.0147, 0.0207))


def power_socket(p):
    x, y = 0.1960, -0.7850
    face = pedestal_z(y)
    placard(p, "socket", ("CABIN PWR 12V",), (x, y + 0.0265, face + 0.0003), (0.0190, 0.0036), 0.0027)
    p.ring("socket_rim", (x, y, face), (0, 0, 1), 0.0105, 0.0150, -0.001, 0.0032, M("plastic_black"), 48, 0.0010)
    p.ring("socket_lining", (x, y, face), (0, 0, 1), 0.0100, 0.0106, -0.001, 0.0022, M("steel"), 40, 0.0002)
    p.cylinder("socket_floor", (x, y, face + 0.0002), (x, y, face + 0.0006), 0.0104, M("black"), 40)
    turned(p, "socket_pin", [(0.0019, 0.0004), (0.0019, 0.0014), (0.0012, 0.0020)], (x, y, face), (0, 0, 1), M("steel"), 16)


def bezier(points, n):
    q = np.array(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * q[0] + 3 * t * (1 - t) ** 2 * q[1] + 3 * t * t * (1 - t) * q[2] + t ** 3 * q[3]


def coil(path, radius, turns, per_turn):
    """A helix wound about `path`, opening out of it at either end."""
    n = turns * per_turn + 1
    along = np.linspace(0, len(path) - 1, n)
    centre = np.stack([np.interp(along, np.arange(len(path)), path[:, k]) for k in range(3)], 1)
    way = np.gradient(centre, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    side = np.cross(way, (0.0, 0.0, 1.0))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    over = np.cross(way, side)
    a = np.arange(n) / per_turn * math.tau
    grow = radius * np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) / per_turn, 0, 1)
    return centre + (side * np.cos(a)[:, None] + over * np.sin(a)[:, None]) * grow[:, None]


def microphone(p):
    """The hand microphone on its clip, and its coiled lead to the jack."""
    place = on_pedestal(0.2930, -0.5800)
    black = M("plastic_black")
    shape = f.rounded([(-0.0100, -0.0540), (0.0100, -0.0540), (0.0165, 0.0380), (0.0110, 0.0500), (-0.0110, 0.0500), (-0.0165, 0.0380)], [0.004, 0.004, 0.02, 0.014, 0.014, 0.02], 5)
    slab(p, "mic_back", [(x * 0.96, y * 0.98) for x, y in shape], 0.0060, 0.0170, M("plastic_grey"), place, 0.0010)
    slab(p, "mic", shape, 0.0165, 0.0310, black, place, 0.0036, 4)
    front = place @ at(0, 0, 0.0310)
    for k in range(6):
        slab(p, "mic_grille", rectangle(0.0088 - 0.0008 * k, 0.0006, 0.0005, 0, 0.0330 + 0.0022 * k, 1), -0.0004, 0.0004, M("black"), front, 0.0002, 1)
    c = Canvas("microphone", 0.016, 0.006, 9000, "#232527", rough=0.4)
    c.text("Cessna", 0, 0.0002, 0.0032, font="Barlow-SemiBold", color="#e4e4de")
    slab(p, "mic_name", rectangle(0.0080, 0.0030, 0.0008, steps=2), -0.0002, 0.0005, black, front @ at(0, 0.0258, 0), 0.0002, 1, c.material(), c.uv)
    slab(p, "mic_switch", rectangle(0.0062, 0.0130, 0.0014, 0, 0.0075), -0.0004, 0.0028, M("plastic_grey"), front, 0.0010)
    for k in range(7):
        slab(p, "mic_rib", rectangle(0.0052, 0.0005, 0.0004, 0, 0.0005 + 0.0023 * k, 1), 0.0024, 0.0034, black, front, 0.0002, 1)
    inlay = f.rounded([(-0.0048, -0.0460), (0.0048, -0.0460), (0.0072, -0.0090), (-0.0072, -0.0090)], 0.0012, 3)
    slab(p, "mic_inlay", inlay, -0.0002, 0.0005, M("aluminium"), front, 0.0002, 1)
    # The clip's two jaws, on their plate.
    slab(p, "mic_clip", rectangle(0.0190, 0.0110, 0.0020, 0, -0.0270), -0.001, 0.0050, black, place, 0.0010)
    for side in (1, -1):
        slab(p, "mic_jaw", rectangle(0.0018, 0.0100, 0.0012, side * 0.0172, -0.0270), 0.0040, 0.0215, black, place, 0.0010)
    # The lead: straight out of its boot, coiled down, and up to the jack.
    boot, down = place @ Vector((0, -0.0530, 0.0220)), place.to_3x3() @ Vector((0, -1, 0))
    turned(p, "mic_boot", [(0.0046, -0.002), (0.0042, 0.0040), (0.0034, 0.0120), (0.0030, 0.0128)], boot, down, M("rubber"), 20)
    jack = Vector((PED_RIGHT, -0.5450, -0.5080))
    turned(p, "jack_nut", [(0.0075, -0.0005), (0.0075, 0.0018), (0.0068, 0.0026), (0.0052, 0.0028)], jack, (1, 0, 0), M("steel"), 24)
    turned(p, "jack_plug", [(0.0054, 0.0026), (0.0054, 0.0170), (0.0046, 0.0190), (0.0030, 0.0200)], jack, (1, 0, 0), black, 24)
    start, end = np.array(boot + down * 0.0120), np.array(jack + Vector((0.0190, 0, 0)))
    low = np.array((0.3420, -0.7950, -0.3790))
    first = bezier([start, start + (0.004, -0.050, 0.030), (0.306, -0.700, -0.378), (0.3230, -0.7600, -0.3790)], 14)
    loop = bezier([first[-1], (0.334, -0.7850, -0.3790), low + (0.026, -0.012, 0.0), (0.3700, -0.7560, -0.3850)], 12)
    rise = bezier([loop[-1], (0.3730, -0.7200, -0.3900), (0.3800, -0.6600, -0.4200), (0.3790, -0.6250, -0.4520)], 24)
    last = bezier([rise[-1], (0.3785, -0.5900, -0.4840), end + (0.010, -0.018, 0.004), end], 12)
    lead = M("rubber")
    p.sweep_tube("lead_first", first, [0.0019] * len(first), lead, 8)
    wound = coil(np.concatenate([loop, rise[1:]]), 0.0058, 40, 14)
    p.sweep_tube("lead_coil", wound, [0.0019] * len(wound), lead, 6)
    p.sweep_tube("lead_last", last, [0.0019] * len(last), lead, 8)
    placard(p, "mic_jack", ("MIC JACK",), None, (0.0120, 0.0032), 0.0026, on_pedestal(0.3240, -0.5170, 0.0003))


def avionics():
    p = Part("avionics")
    radio_stack(p)
    shaft_collars(p)
    plunger_collars(p)
    flap_plate(p)
    pedestal(p)
    trim_plate(p)
    fuel_selector(p)
    power_socket(p)
    microphone(p)
    return p


# --- The yokes -------------------------------------------------------------
# All from the hub: a bar low down, a horn up from either end of it through
# YOKE_GRIP, a head for the thumb, and a column in the middle for the pad.
GX, GY, GZ = f.YOKE_GRIP
YOKE_BAR = [(0.000, -0.083, 0.000), (0.060, -0.084, 0.000), (0.120, -0.081, 0.002), (0.162, -0.075, 0.005), (0.184, -0.064, 0.008)]
BAR_RADII = [(0.0165, 0.0165), (0.0160, 0.0160), (0.0155, 0.0160), (0.0152, 0.0165), (0.0155, 0.0172)]
YOKE_HORN = [(0.184, -0.064, 0.008), (0.1795, -0.030, 0.012), (0.1725, 0.000, 0.016), (GX, GY, GZ), (0.1575, 0.058, 0.0225), (0.151, 0.082, 0.0235)]
HORN_RADII = [(0.0160, 0.0175), (0.0160, 0.0195), (0.0168, 0.0212), (0.0163, 0.0200), (0.0158, 0.0190), (0.0170, 0.0210)]
HEAD = np.array((0.1480, 0.0900, 0.0165))
CAP_NORMAL = np.array((-0.16, 0.77, 0.62)) / np.linalg.norm((-0.16, 0.77, 0.62))
CAP = HEAD + CAP_NORMAL * 0.0190


def eased(points, n=5):
    """A smooth way through the points, `n` steps from each to the next."""
    q = np.array(points, float)
    q = np.concatenate([[2 * q[0] - q[1]], q, [2 * q[-1] - q[-2]]])
    t = (np.arange(n) / n)[:, None]
    out = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(q, q[1:], q[2:], q[3:])]
    return np.concatenate([*out, q[-2:-1]])


def yoke_field(q):
    q = np.concatenate([np.abs(q[:, :1]), q[:, 1:]], 1)      # Both halves alike.
    bar = field_tube(q, eased(YOKE_BAR), eased(BAR_RADII), (0, 1, 0), 2.6)
    horn = field_tube(q, eased(YOKE_HORN), eased(HORN_RADII), (1, 0, 0), 2.4)
    wide = 0.0510 - 0.0850 * np.clip(q[:, 1] + 0.090, 0, 0.150)
    column = field_box(q - (0, -0.0180, -0.0080), (wide, 0.0770, 0.0250), 0.011)
    # The head leans with the horn and reaches forward for the finger.
    head = field_box((q - HEAD) @ np.array(((0.98, 0.0, 0.0), (0.0, 0.94, 0.34), (0.0, -0.34, 0.94))).T, (0.0178, 0.0230, 0.0270), 0.0125)
    trigger = field_box(q - (0.1430, 0.0740, -0.0060), (0.0130, 0.0130, 0.0130), 0.0115)
    out = smooth_min(bar, horn, 0.016)
    out = smooth_min(out, smooth_min(head, trigger, 0.014), 0.020)
    out = smooth_min(out, column, 0.026)
    top = (q - CAP) @ CAP_NORMAL
    top = np.where(q[:, 1] > 0.045, top, -0.05)
    return -smooth_min(-out, -top, 0.0035)


def pad_field(q):
    """The padded cover: down the column's front and over its top."""
    wide = 0.0440 - 0.0850 * np.clip(q[:, 1] + 0.060, 0, 0.130) - 0.55 * np.maximum(-0.076 - q[:, 1], 0)
    front = field_box(q - (0, -0.0190, 0.0205), (wide, 0.0880, 0.0075), 0.0055)
    over = field_box(q - (0, 0.0640, -0.0040), (wide, 0.0060, 0.0300), 0.0050)
    return smooth_min(front, over, 0.008)


@lru_cache(maxsize=None)
def yoke_canvas(name):
    """The badge on the left; what little print there is on the right."""
    c = Canvas(f"{name}-marks", 0.096, 0.036, 8000, "#1d1e20", rough=0.4)
    x = -0.018
    c.fill(paint.box(x, 0, 0.0270, 0.018), color="#b9bcc0", rough=0.24, metal=1.0)
    c.fill(paint.box(x, -0.0165, 0.0270, 0.0075), color="#17181b", rough=0.25, metal=0.0)
    c.fill(paint.line(x - 0.027, -0.0090, x + 0.027, -0.0090, 0.0004), color="#4b4e52", metal=0.0)
    c.text("Sky", x - 0.0013, 0.0018, 0.0094, align="right", stretch=0.92, color="#1d2f57", rough=0.3, metal=0.0)
    c.text("Hawk", x - 0.0007, 0.0018, 0.0094, align="left", stretch=0.92, color="#17181b", rough=0.3, metal=0.0)
    for k in range(3):       # The maker's flag.
        c.fill(paint.polygon([(x - 0.0032 + 0.0020 * k, -0.0146), (x - 0.0020 + 0.0020 * k, -0.0146), (x - 0.0004 + 0.0016 * k, -0.0106), (x - 0.0016 + 0.0016 * k, -0.0106)]), color="#e5e6e6", metal=0.0)
    white = dict(color=PRINT, rough=0.55)
    for y, text, size in ((0.0125, "MAP LIGHT DIM", 0.0028), (0.0050, "A/P DISC", 0.0024), (-0.0025, "DN", 0.0024), (-0.0095, "UP", 0.0024)):
        c.text(text, 0.0300, y, size, **white)
    arrow(c, 0.0118, 0.0125, 0.0055, 0.0022, -1, white)
    return c


def facing(point, normal, up=(0, 1, 0)):
    """A frame at `point` that looks along `normal`."""
    z = Vector(normal).normalized()
    x = Vector(up).cross(z).normalized()
    y = z.cross(x)
    return Matrix(((x.x, y.x, z.x, point[0]), (x.y, y.y, z.y, point[1]), (x.z, y.z, z.z, point[2]), (0, 0, 0, 1)))


def yoke(name, seat, pilot):
    hub = Vector((seat, f.YOKE_Y, f.YOKE_Z))
    p = Part(name, hub)
    root = at(*hub)
    black, axis = M("plastic_black"), (0, 0, -1)
    body(p, "casting", yoke_field, (-0.216, -0.118, -0.050), (0.216, 0.128, 0.060), 0.0030, 15000, casting(), hub)
    body(p, "pad", pad_field, (-0.056, -0.118, -0.044), (0.056, 0.080, 0.038), 0.0025, 3600, M("leather_black"), hub)
    c = yoke_canvas(name)
    marks = c.material()

    # The badge, low on the pad.
    badge = root @ at(0, -0.0560, 0.0278)
    slab(p, "badge_rim", ellipse(0.0280, 0.0172), -0.002, 0.0014, M("chrome"), badge, 0.0008, 3)
    slab(p, "badge", ellipse(0.0262, 0.0154), 0.0010, 0.0020, M("dark_metal"), badge, 0.0003, 1, marks, lambda x, y: c.uv(x - 0.018, y))
    if pilot:
        point, normal = reach(yoke_field, (0.108, -0.0820, 0.0), (0, 0.10, 1))
        slab(p, "light_label", rectangle(0.0170, 0.0026, 0.0006, steps=2), -0.0008, 0.0004, black, at(*hub) @ facing(point, normal) @ at(0, 0, 0.0002), 0.0002, 1,
             marks, lambda x, y: c.uv(x + 0.0265, y + 0.0125))

    # The shaft, its boss and the bolt that holds the wheel on it.
    turned(p, "boss", [(0.0235, 0.020), (0.0235, 0.048), (0.0222, 0.0520), (0.0170, 0.0535)], hub, axis, M("dark_metal"), 40)
    turned(p, "shaft", [(0.0120, 0.050), (0.0120, 0.3385), (0.0112, 0.3400)], hub, axis, M("steel"), 40)
    for side in (1, -1):
        centre = hub + Vector((side * 0.0228, 0, -0.0425))
        turned(p, "bolt", [(0.0056, 0.0), (0.0056, 0.0042), (0.0048, 0.0052)], centre, (side, 0, 0), M("steel"), 6)

    # The clip for a chart, sprung against the pad's top.
    ribbon(p, "clip_strap", [(-0.030, 0.0705), (-0.022, 0.0715), (-0.012, 0.0740), (-0.006, 0.0800), (-0.0062, 0.0900), (-0.0080, 0.1080)], 0.0016, 0.0160, M("dark_metal"), origin=hub)
    leaf = root @ facing((0, 0.1010, -0.0030), (0, 0.10, 1))
    slab(p, "clip_leaf", rectangle(0.0215, 0.0185, 0.0060, steps=5), -0.0010, 0.0008, M("dark_metal"), leaf, 0.0006)
    slab(p, "clip_grip", rectangle(0.0190, 0.0050, 0.0030, 0, -0.0110, 4), 0.0004, 0.0024, M("rubber"), leaf, 0.0009)
    prism(p, "clip_pivot", ellipse(0.0024, 0.0024, 16), -0.0215, 0.0215, M("steel"), Matrix(((0, 0, 1, hub.x), (1, 0, 0, hub.y + 0.0880), (0, 1, 0, hub.z - 0.0040), (0, 0, 0, 1))), 0.0004)
    for x in (-0.009, 0.009):
        screw(p, 0, 0, 0, 0.0024, M("steel"), root @ facing((x, 0.0722, -0.0235), (0, 1, 0.12), (0, 0, -1)), x * 90)

    # The heads: a cap on each, the pilot's left one with his switches.
    for side in (1, -1):
        normal = CAP_NORMAL * (side, 1, 1)
        cap = root @ facing(CAP * (side, 1, 1), normal, (0, 0.62, -0.77))
        if pilot and side < 0:
            slab(p, "switch_plate", rectangle(0.0128, 0.0172, 0.0040, steps=4), -0.004, 0.0012, black, cap, 0.0007)
            for k in (-1, 1):
                rocker = cap @ at(k * 0.0051, -0.0040, 0.0008)
                loop = [(-0.0095, 0.0), (0.0095, 0.0), (0.0095, 0.0038), (0.0050, 0.0052), (0.0, 0.0042), (-0.0050, 0.0052), (-0.0095, 0.0038)]
                turn = Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
                prism(p, "trim_rocker", loop, -0.0046, 0.0046, M("plastic_grey"), rocker @ turn, 0.0005)
                for n in range(9):
                    y = -0.0080 + 0.0020 * n
                    slab(p, "rocker_rib", rectangle(0.0040, 0.00035, 0.0002, 0, y, 1), 0.0030, 0.0030 + 0.0022 - 0.12 * abs(abs(y) - 0.0050), M("aluminium"), rocker, 0.0001, 1)
            button = cap @ at(0, 0.0117, 0.0010)
            out = button.to_3x3() @ Vector((0, 0, 1))
            turned(p, "disc_collar", [(0.0042, 0.0), (0.0042, 0.0012), (0.0036, 0.0018)], button.translation, out, M("steel"), 28)
            turned(p, "disc_button", [(0.0032, 0.0016), (0.0032, 0.0040), (0.0027, 0.0047), (0.0014, 0.0050)], button.translation, out, M("plastic_red"), 28)
            for x, y, v in ((-0.0088, 0.0117, -0.0025), (0.0088, 0.0117, -0.0025)):
                slab(p, "trim_mark", rectangle(0.0026, 0.0017, 0.0004, x, y, 1), 0.0010, 0.0015, black, cap, 0.0001, 1, marks, lambda u, w, x=x, y=y, v=v: c.uv(u - x + 0.0300, w - y + v))
        else:
            slab(p, "cap", rectangle(0.0122, 0.0168, 0.0036, steps=4), -0.004, 0.0016, black, cap, 0.0010, 3)
        # A parting line down the horn's outer side.
        line = []
        for t in np.linspace(0.35, len(YOKE_HORN) - 1.35, 26):
            centre = [np.interp(t, np.arange(len(YOKE_HORN)), np.array(YOKE_HORN)[:, k]) for k in range(3)]
            point, normal = reach(yoke_field, centre, (1, 0.2, 0))
            line.append(hub + Vector((side * point.x, point.y, point.z)))
        p.sweep_tube("seam", line, [0.00045] * len(line), casting(), 6)

    # Push to talk, under the left forefinger.
    point, normal = reach(yoke_field, (-0.1430, 0.0740, -0.0060), (0.55, 0.05, -1))
    button = hub + point
    turned(p, "talk_collar", [(0.0066, -0.002), (0.0066, 0.0012), (0.0056, 0.0020)], button, normal, M("steel"), 28)
    turned(p, "talk_button", [(0.0050, 0.0018), (0.0050, 0.0046), (0.0042, 0.0056), (0.0020, 0.0060)], button, normal, black, 28)
    return p


# --- Levers ----------------------------------------------------------------
def throttle():
    x, y = f.THROTTLE
    p = Part("throttle", (x, y, f.PANEL_Z))
    aft = (0, 0, 1)
    turned(p, "rod", [(0.0044, -0.100), (0.0044, 0.0160)], p.pivot, aft, M("chrome"), 24)
    turned(p, "neck", [(0.0066, 0.0112), (0.0076, 0.0120), (0.0088, 0.0150), (0.0120, 0.0172)], p.pivot, aft, M("plastic_black"), 40)
    turned(p, "knob", [(0.0112, 0.0166), (0.0165, 0.0172), (0.0192, 0.0186), (0.0204, 0.0204), (0.0208, 0.0226), (0.0208, 0.0296), (0.0202, 0.0316), (0.0188, 0.0332), (0.0166, 0.0342), (0.0130, 0.0347), (0.0070, 0.0349)],
           p.pivot, aft, M("plastic_black"), 192, (48, 0.0008, 0.0220, 0.0300))
    return p


def mixture():
    x, y = f.MIXTURE
    p = Part("mixture", (x, y, f.PANEL_Z))
    aft, red = (0, 0, 1), M("plastic_red")
    turned(p, "rod", [(0.0050, -0.100), (0.0050, 0.0140)], p.pivot, aft, recoloured("aluminium", "brass", "#a98a4e"), 24)
    turned(p, "sleeve", [(0.0076, 0.0112), (0.0084, 0.0118), (0.0086, 0.0170), (0.0102, 0.0184)], p.pivot, aft, red, 40)
    turned(p, "vernier", [(0.0100, 0.0180), (0.0160, 0.0186), (0.0174, 0.0198), (0.0178, 0.0214), (0.0178, 0.0276), (0.0172, 0.0292), (0.0158, 0.0302), (0.0102, 0.0306)],
           p.pivot, aft, red, 192, (16, 0.0020, 0.0205, 0.0284))
    turned(p, "button", [(0.0094, 0.0300), (0.0094, 0.0372), (0.0088, 0.0384), (0.0074, 0.0392), (0.0040, 0.0395)], p.pivot, aft, red, 40)
    return p


def flaps():
    hinge = Vector((*f.FLAPS, f.PANEL_Z + 0.002))
    p = Part("flaps", hinge)
    up, aft = FLAP_HANDLE
    reach_ = math.hypot(up, aft)
    lean = math.atan2(up, aft)
    # Along the arm, across it, and along the hinge.
    along, over = Vector((0, math.sin(lean), math.cos(lean))), Vector((0, math.cos(lean), -math.sin(lean)))
    place = Matrix(((0, 0, 1, hinge.x), (along.y, over.y, 0, hinge.y), (along.z, over.z, 0, hinge.z), (0, 0, 0, 1)))
    arm = f.rounded([(-0.0050, -0.0045), (reach_ - 0.010, -0.0035), (reach_ - 0.010, 0.0035), (-0.0050, 0.0045)], [0.0042, 0.001, 0.001, 0.0042], 4)
    prism(p, "arm", arm, -0.0012, 0.0012, M("chrome"), place, 0.0005)
    # The knob is a wing: blunt toward the panel, thin toward the hand.
    middle = np.array(along * (reach_ + 0.0010))
    axes = np.stack([(1, 0, 0), np.array(over), np.array(along)], 1)

    def wing(q):
        q = (q - middle) @ axes
        aft = np.clip(q[:, 2] / 0.036 + 0.5, 0, 1)
        return field_box(q, (0.0190 - 0.0025 * aft, 0.0064 - 0.0034 * aft ** 1.6, 0.0180), 0.0029)

    body(p, "handle", wing, middle - 0.026, middle + 0.026, 0.0013, 3200, M("plastic_ivory"), hinge)
    return p


# --- The trim wheel --------------------------------------------------------
def trim_wheel():
    p = Part("trim-wheel", f.TRIM)
    axle, rubber = (1, 0, 0), M("plastic_black")
    rim, beads, steps, sides = 0.0455, 20, 12, 14
    middle = np.array(f.TRIM)

    def tube(a, b):
        """The rim's surface, `a` round the wheel and `b` round the rim."""
        off = ((a * beads / math.tau) % 1.0 - 0.5) * math.tau / beads * rim
        bead = np.sqrt(np.maximum(0.0065 ** 2 - off ** 2, 0.0))
        r = -smooth_min(-np.full_like(bead, 0.0046), -bead, 0.0009)
        out = rim + r * np.cos(b)
        return middle + np.stack([1.1 * r * np.sin(b), out * np.cos(a), out * np.sin(a)], -1)

    a, b = (v.ravel() for v in np.meshgrid(np.arange(beads * steps) / (beads * steps) * math.tau, np.arange(sides) / sides * math.tau, indexing="ij"))
    e = 1e-3
    normals = np.cross(tube(a, b + e) - tube(a, b - e), tube(a + e, b) - tube(a - e, b))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals *= np.sign(((tube(a, b) - middle - np.stack([0 * a, rim * np.cos(a), rim * np.sin(a)], -1)) * normals).sum(1))[:, None]
    faces, white, n = [], [], beads * steps
    for k in range(n):
        for m in range(sides):
            faces.append((k * sides + m, ((k + 1) % n) * sides + m, ((k + 1) % n) * sides + (m + 1) % sides, k * sides + (m + 1) % sides))
            # One neck between two beads is white, to show the wheel turning.
            white.append(int(k in (n // 4 - 2, n // 4 - 1, n // 4, n // 4 + 1)))
    p.add_mesh("rim", tube(a, b), faces, [rubber, M("print")], normals=normals, face_mats=white)
    # The web, turned with rings on either side, and its hub.
    side = [(0.0420, 0.0030), (0.0385, 0.0030), (0.0378, 0.0042), (0.0352, 0.0042), (0.0345, 0.0030), (0.0315, 0.0030), (0.0308, 0.0042), (0.0282, 0.0042), (0.0275, 0.0030), (0.0125, 0.0030)]
    for way in (1, -1):
        turned(p, "web", side, f.TRIM, (way, 0, 0), rubber, 64)
        turned(p, "hub", [(0.0100, 0.0020), (0.0100, 0.0062), (0.0090, 0.0072), (0.0050, 0.0074)], f.TRIM, (way, 0, 0), M("dark_metal"), 32)
    return p


# --- Pedals ----------------------------------------------------------------
def pedal(p, x):
    """One pedal: a waffled plate that tips forward for the brake, hinged on
    the foot bar, which stands on the arm that comes up through the floor."""
    lean = math.radians(24)
    (coat, hollow), bare = cast(), M("aluminium")
    place = at(x, f.PEDAL_Y + 0.0430, f.PEDAL_Z + 0.012) @ Matrix.Rotation(-lean, 4, "X")
    low, high, height = 0.0455, 0.0360, 0.0900
    wide = lambda y: low + (high - low) * y / height
    plate = f.rounded([(-low, 0), (low, 0), (high, height), (-high, height)], [0.004, 0.004, 0.012, 0.012], 5)
    cells = []
    for row in range(3):
        y0, y1 = 0.0055 + row * 0.0272, 0.0055 + row * 0.0272 + 0.0242
        for column in range(4):
            left, right = (-1 + column / 2), (-1 + (column + 1) / 2)
            corners = [((wide(y) - 0.0042) * s + g, y) for y, s, g in ((y0, left, 0.0016), (y0, right, -0.0016), (y1, right, -0.0016), (y1, left, 0.0016))]
            cells.append(f.rounded(corners, 0.0036, 2))
    slab(p, "plate", plate, -0.0070, 0.0030, coat, place, 0.0014, 3, None, None, cells, 0.0026, coat, hollow)
    slab(p, "plate_back", [(a * 0.97, b * 0.98 + 0.001) for a, b in plate], -0.0080, -0.0060, coat, place)
    # The foot bar: a curved tread with three ridges, across the whole pedal.
    tread = [(-0.0060, 0.0010), (-0.0130, 0.0010), (-0.0150, -0.0100), (-0.0130, -0.0400), (-0.0050, -0.0530), (0.0040, -0.0550), (0.0100, -0.0530),
             (0.0122, -0.0500), (0.0122, -0.0465), (0.0092, -0.0445), (0.0086, -0.0395), (0.0112, -0.0375), (0.0112, -0.0340), (0.0080, -0.0320), (0.0072, -0.0270),
             (0.0096, -0.0250), (0.0092, -0.0215), (0.0056, -0.0195), (0.0020, -0.0100), (0.0004, -0.0030)]
    across = place @ Matrix(((0, 0, 1, 0), (0, 1, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1)))
    prism(p, "tread", f.rounded(tread, 0.0010, 1), -0.0470, 0.0470, coat, across, 0.0014)
    # The brake's hinge.
    hinge = place @ Vector((0, 0.0, -0.0085))
    right = Vector((1, 0, 0))
    turned(p, "hinge", [(0.0036, -0.0470), (0.0036, 0.0470), (0.0030, 0.0478)], hinge, right, bare, 16)
    for side in (1, -1):
        turned(p, "hinge_nut", [(0.0062, 0.0385), (0.0062, 0.0425), (0.0052, 0.0435)], hinge, right * side, M("steel"), 6)
    # Down to the floor, on the side of the aircraft's middle: the arm, and
    # the brake cylinder with its rod.
    inboard = 1 if x < f.CX else -1

    def floor(px, z):
        return max(ground(px, z + slide * f.PEDAL_TRAVEL) for slide in (-1, 0, 1))

    ax, az = x + inboard * 0.012, f.PEDAL_Z - 0.044
    foot = Vector((ax, floor(ax, az) + 0.0060, az))
    top = place @ Vector((inboard * 0.012, -0.0300, -0.0110))
    p.sweep_tube("arm", [top, top + Vector((0, -0.020, -0.008)), foot + Vector((0, 0.030, 0)), foot], [(0.0110, 0.0060)] * 4, coat, 16)
    turned(p, "arm_bolt", [(0.0052, -0.0125), (0.0052, 0.0125), (0.0044, 0.0135)], foot + Vector((0, 0.016, 0)), right, M("steel"), 6)
    bx, bz = x + inboard * 0.032, f.PEDAL_Z - 0.054
    link_top, link_low = place @ Vector((inboard * 0.032, 0.0320, -0.0140)), Vector((bx, floor(bx, bz) + 0.0080, bz))
    way = link_low - link_top
    far = way.length
    turned(p, "brake_rod", [(0.0028, 0.0), (0.0028, far * 0.5)], link_top, way, M("steel"), 12)
    turned(p, "brake_cylinder", [(0.0070, far * 0.42), (0.0098, far * 0.44), (0.0098, far * 0.97), (0.0080, far)], link_top, way, bare, 24)
    lug = f.rounded([(-0.0200, 0.0240), (-0.0060, 0.0180), (-0.0060, 0.0440), (-0.0200, 0.0400)], 0.004, 3)
    prism(p, "brake_lug", lug, inboard * 0.032 - 0.0040, inboard * 0.032 + 0.0040, coat, across, 0.0008)


def pedals(name, side):
    p = Part(name, (f.SEAT_X[0] + side * f.PEDAL_X, f.PEDAL_Y, f.PEDAL_Z))
    for seat in f.SEAT_X:
        pedal(p, seat + side * f.PEDAL_X)
    return p


def parts():
    return {
        "avionics": avionics,
        "displays": displays,
        "yoke_l": lambda: yoke("yoke-l", f.SEAT_X[0], True),
        "yoke_r": lambda: yoke("yoke-r", f.SEAT_X[1], False),
        "throttle": throttle,
        "mixture": mixture,
        "flaps": flaps,
        "trim_wheel": trim_wheel,
        "pedals_l": lambda: pedals("pedals-l", -1),
        "pedals_r": lambda: pedals("pedals-r", 1),
    }
