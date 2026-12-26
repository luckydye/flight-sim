"""Builds detailed Cessna 172S Skyhawk cockpit and exterior parts for flight-sim.

Run headless:
    /Applications/Blender.app/Contents/MacOS/Blender --background --python tools/build_cessna172.py

All geometry is authored in the cockpit-local engine frame:
    +X pilot right, +Y up, +Z aft (nose is -Z), pilot eye at (0, 0, 0), 1 m units.
Blender coordinates are (x, -z, y); cheet_export's BASIS turns those back into
engine Y-up coordinates on export.
"""
import bpy
import bmesh
import gzip
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "assets" / "cessna-172"
CHEET_EXPORT_PATH = Path("/Users/tihav/source/cheet/tools/blender/cheet_export.py")

spec = importlib.util.spec_from_file_location("cheet_export", CHEET_EXPORT_PATH)
cheet_export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cheet_export)

# ---------------------------------------------------------------------------
# Cockpit constants (matching crates/flight-cockpit/src/geometry.rs)
# ---------------------------------------------------------------------------
CABIN_CX = 0.23
CABIN_HW = 0.51
SIDE_WALL_L = -0.28
SIDE_WALL_R = 0.74
FLOOR_Y = -0.86
ROOF_Y = 0.28
PANEL_Z = -0.58
PANEL_TOP = -0.14
PANEL_BOTTOM = -0.50
PANEL_HW = 0.50
GLARE_T = 0.025
GLARE_OVERHANG = 0.06

GAUGE_R = 0.040
GAUGE_COLS = (-0.095, 0.0, 0.095)
GAUGE_ROW_TOP = -0.205
GAUGE_ROW_BOTTOM = -0.297
TACH_POS = (-0.095, -0.389)
VOR_POS = (0.57, -0.44)
COPILOT_GAUGE_L = (0.46, -0.34)
COPILOT_GAUGE_R = (0.62, -0.34)

YOKE_X_L = 0.0
YOKE_X_R = 0.52
YOKE_Y = -0.395
YOKE_Z = -0.36
THROTTLE_XY = (0.23, -0.455)
MIXTURE_XY = (0.31, -0.455)
FLAP_XY = (0.39, -0.455)
TRIM_CENTER = (0.19, -0.58, -0.46)
RUDDER_Y = -0.74
RUDDER_Z = -0.62
RUDDER_PEDAL_TRAVEL = 0.035

# Local gauge depth constants (engine +Z toward the pilot, measured from PANEL_Z).
DIAL_Z = 0.010
MARK_Z = 0.0107
NEEDLE_Z_LOCAL = 0.018
HDG_CARD_Z_LOCAL = 0.0125
BALL_Z_LOCAL = 0.017
TURN_PLANE_Z_LOCAL = 0.020
BEZEL_FRONT_Z = 0.024

NEEDLE_Z = PANEL_Z + NEEDLE_Z_LOCAL
HDG_Z = PANEL_Z + HDG_CARD_Z_LOCAL
BALL_Z = PANEL_Z + BALL_Z_LOCAL
TURN_PLANE_Z = PANEL_Z + TURN_PLANE_Z_LOCAL

# ---------------------------------------------------------------------------
# Materials (linear RGB, Principled BSDF, compatible with cheet_export)
# ---------------------------------------------------------------------------
MATERIALS = {}


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_lin(h):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))


def make_mat(name, color, rough=0.5, metal=0.0, emissive=None, emit_strength=0.0):
    if name in MATERIALS:
        return MATERIALS[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Emission Strength"].default_value = emit_strength
    if emissive is not None:
        bsdf.inputs["Emission Color"].default_value = (*emissive, 1.0)
    else:
        bsdf.inputs["Emission Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    mat.diffuse_color = (*color, 1.0)
    mat.roughness = rough
    mat.metallic = metal
    mat.use_backface_culling = False
    MATERIALS[name] = mat
    return mat


def init_materials():
    MATERIALS.clear()
    # Interior
    make_mat("panel_dark", hex_lin("#24272B"), 0.58, 0.05)
    make_mat("panel_light", hex_lin("#34383E"), 0.55, 0.05)
    make_mat("plastic_black", hex_lin("#17181B"), 0.44, 0.0)
    make_mat("plastic_satin", hex_lin("#222428"), 0.36, 0.0)
    make_mat("rubber_black", hex_lin("#121214"), 0.82, 0.0)
    make_mat("leather_black", hex_lin("#1E1B19"), 0.64, 0.0)
    make_mat("leather_seat", hex_lin("#6B4A33"), 0.58, 0.0)
    make_mat("leather_seat_light", hex_lin("#7E5B42"), 0.56, 0.0)
    make_mat("seat_trim", hex_lin("#3A2A1F"), 0.68, 0.0)
    make_mat("wall_vinyl", hex_lin("#8A8275"), 0.78, 0.0)
    make_mat("headliner", hex_lin("#9C968B"), 0.86, 0.0)
    make_mat("carpet", hex_lin("#342F2A"), 0.96, 0.0)
    make_mat("floor_mat", hex_lin("#24211E"), 0.9, 0.0)
    make_mat("chrome", hex_lin("#D9DDE2"), 0.10, 1.0)
    make_mat("chrome_dull", hex_lin("#B3B9C0"), 0.26, 1.0)
    make_mat("steel", hex_lin("#9AA0A7"), 0.32, 1.0)
    make_mat("aluminum", hex_lin("#B7BCC3"), 0.42, 1.0)
    make_mat("dark_metal", hex_lin("#43474D"), 0.38, 0.9)
    make_mat("bezel_metal", hex_lin("#2A2C30"), 0.30, 0.85)
    make_mat("bezel_inner", hex_lin("#101113"), 0.52, 0.4)
    make_mat("dial_black", hex_lin("#0B0D10"), 0.62, 0.0)
    make_mat("marking_white", hex_lin("#EFEDE5"), 0.45, 0.0)
    make_mat("marking_dim", hex_lin("#B8B7B2"), 0.5, 0.0)
    make_mat("gauge_green", hex_lin("#1C8B3B"), 0.48, 0.0)
    make_mat("gauge_yellow", hex_lin("#D9AA1E"), 0.48, 0.0)
    make_mat("gauge_red", hex_lin("#BC1E1C"), 0.48, 0.0)
    make_mat("gauge_orange", hex_lin("#E37412"), 0.45, 0.0)
    # Backlit displays: about a hundredth of the light a sunlit white page
    # sends, which a day's sun washes out and a night's eye reads by.
    make_mat("screen_glow", hex_lin("#07140F"), 0.18, 0.0,
             emissive=hex_lin("#2C9C72"), emit_strength=0.012)
    make_mat("screen_blue", hex_lin("#071019"), 0.16, 0.0,
             emissive=hex_lin("#3F86C8"), emit_strength=0.01)
    make_mat("button_red", hex_lin("#B4231E"), 0.42, 0.0)
    make_mat("button_white", hex_lin("#DDDAD2"), 0.45, 0.0)
    make_mat("compass_face", hex_lin("#CFC7B4"), 0.52, 0.0)
    make_mat("compass_dark", hex_lin("#18191B"), 0.42, 0.0)
    make_mat("knob_white", hex_lin("#E4E2DB"), 0.42, 0.0)
    make_mat("badge_plate", hex_lin("#122544"), 0.24, 0.35)
    make_mat("att_ground", hex_lin("#7A4B22"), 0.60, 0.0)
    # Exterior
    make_mat("paint_white", hex_lin("#E4E6E9"), 0.34, 0.05)
    make_mat("paint_blue", hex_lin("#1C3F7D"), 0.34, 0.08)
    make_mat("paint_gold", hex_lin("#B99535"), 0.36, 0.15)
    make_mat("glass_dark", hex_lin("#091018"), 0.10, 0.0)
    make_mat("prop_black", hex_lin("#141518"), 0.36, 0.25)
    make_mat("prop_yellow", hex_lin("#D7B21A"), 0.42, 0.0)
    make_mat("tire_rubber", hex_lin("#131314"), 0.92, 0.0)
    make_mat("magnesium", hex_lin("#8B8D91"), 0.40, 0.85)
    make_mat("intake_dark", hex_lin("#08090A"), 0.75, 0.0)
    make_mat("nav_red", hex_lin("#C41716"), 0.25, 0.0,
             emissive=hex_lin("#FF2018"), emit_strength=0.5)
    make_mat("nav_green", hex_lin("#109A3C"), 0.25, 0.0,
             emissive=hex_lin("#1CFF58"), emit_strength=0.5)
    make_mat("nav_white", hex_lin("#EFEFE8"), 0.25, 0.0,
             emissive=hex_lin("#FFF8E0"), emit_strength=0.35)


def M(name):
    return MATERIALS[name]


# ---------------------------------------------------------------------------
# Small geometry utilities
# ---------------------------------------------------------------------------
def V(x, y, z):
    return Vector((x, y, z))


def signed_volume(verts, faces):
    vol = 0.0
    for f in faces:
        ax, ay, az = verts[f[0]]
        for i in range(1, len(f) - 1):
            bx, by, bz = verts[f[i]]
            cx, cy, cz = verts[f[i + 1]]
            vol += (ax * (by * cz - bz * cy)
                    + ay * (bz * cx - bx * cz)
                    + az * (bx * cy - by * cx)) / 6.0
    return vol


def face_center(verts, face):
    n = len(face)
    sx = sum(verts[i][0] for i in face) / n
    sy = sum(verts[i][1] for i in face) / n
    sz = sum(verts[i][2] for i in face) / n
    return (sx, sy, sz)


def basis_around_axis(axis):
    a = Vector(axis).normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(a.x) < 0.9 else Vector((0.0, 0.0, 1.0))
    u = (ref - a * ref.dot(a)).normalized()
    v = a.cross(u).normalized()
    return a, u, v


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


class Part:
    def __init__(self, name, origin=(0.0, 0.0, 0.0)):
        self.name = name
        self.objects = []
        self._count = 0
        # Geometry is given in cockpit-local metres and stored relative to
        # `origin`: a hinged part is modelled where it sits and exported
        # around its pivot.
        self.origin = tuple(float(c) for c in origin)

    def _obj_name(self, label):
        self._count += 1
        return f"{self.name}_{label}_{self._count:04d}"

    # -- core mesh creation -------------------------------------------------
    def add_mesh(self, label, verts, faces, mat, smooth=True, face_smooth=None,
                 face_mats=None, bevel=0.0, bevel_segments=2, weighted=None,
                 closed=False):
        ox, oy, oz = self.origin
        verts = [(float(v[0]) - ox, float(v[1]) - oy, float(v[2]) - oz) for v in verts]
        faces = [tuple(int(i) for i in f) for f in faces]
        if closed:
            vol = signed_volume(verts, faces)
            if vol < 0.0:
                faces = [tuple(reversed(f)) for f in faces]
        bverts = [(x, -z, y) for (x, y, z) in verts]
        mesh = bpy.data.meshes.new(self._obj_name(label))
        mesh.from_pydata(bverts, [], faces)
        mesh.update(calc_edges=True)
        obj = bpy.data.objects.new(mesh.name, mesh)
        bpy.context.collection.objects.link(obj)
        mats = list(mat) if isinstance(mat, (list, tuple)) else [mat]
        for m in mats:
            mesh.materials.append(m)
        n = len(mesh.polygons)
        if face_mats is not None:
            assert len(face_mats) == n, (len(face_mats), n)
            for p, mi in zip(mesh.polygons, face_mats):
                p.material_index = mi
        if face_smooth is not None:
            assert len(face_smooth) == n, (len(face_smooth), n)
            for p, s in zip(mesh.polygons, face_smooth):
                p.use_smooth = bool(s)
        else:
            for p in mesh.polygons:
                p.use_smooth = bool(smooth)
        if bevel > 0.0:
            mod = obj.modifiers.new("Bevel", "BEVEL")
            mod.width = bevel
            mod.segments = bevel_segments
            mod.limit_method = "ANGLE"
            mod.angle_limit = math.radians(35.0)
            mod.use_clamp_overlap = True
            if weighted is None or weighted:
                wn = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
                wn.keep_sharp = True
        self.objects.append(obj)
        return obj

    # -- primitives ---------------------------------------------------------
    def box(self, label, center, half, mat, bevel=0.0, rot=None,
            bevel_segments=2, weighted=True, smooth=True, **kw):
        cx, cy, cz = center
        hx, hy, hz = half
        local = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                 (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
        if rot is not None:
            local = [tuple(rot @ Vector(p)) for p in local]
        verts = [(cx + p[0], cy + p[1], cz + p[2]) for p in local]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                 (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5)]
        if bevel > 0.0:
            bevel = min(bevel, min(hx, hy, hz) * 0.42)
        return self.add_mesh(label, verts, faces, mat, smooth=smooth,
                             bevel=bevel, bevel_segments=bevel_segments,
                             weighted=weighted, closed=True, **kw)

    def cylinder(self, label, a, b, r, mat, sides=24, r2=None, caps=True):
        a = Vector(a)
        b = Vector(b)
        axis, u, v = basis_around_axis(b - a)
        if r2 is None:
            r2 = r
        verts = []
        for center, radius in ((a, r), (b, r2)):
            for i in range(sides):
                th = 2.0 * math.pi * i / sides
                verts.append(tuple(center + u * (math.cos(th) * radius)
                                   + v * (math.sin(th) * radius)))
        faces = []
        face_smooth = []
        for i in range(sides):
            i1 = (i + 1) % sides
            faces.append((i, i1, sides + i1, sides + i))
            face_smooth.append(True)
        if caps:
            faces.append(tuple(reversed(range(sides))))
            face_smooth.append(False)
            faces.append(tuple(range(sides, 2 * sides)))
            face_smooth.append(False)
        return self.add_mesh(label, verts, faces, mat,
                             face_smooth=face_smooth, closed=caps)

    def revolve(self, label, profile, center, axis, mat, sides=32,
                radial_fn=None, caps=True):
        c = Vector(center)
        a, u, v = basis_around_axis(axis)
        verts = []
        for k, (r, h) in enumerate(profile):
            r = max(r, 1e-5)
            for i in range(sides):
                th = 2.0 * math.pi * i / sides
                rr = r * (radial_fn(k, th) if radial_fn else 1.0)
                verts.append(tuple(c + a * h + u * (math.cos(th) * rr)
                                   + v * (math.sin(th) * rr)))
        P = len(profile)
        faces = []
        face_smooth = []
        for k in range(P - 1):
            for i in range(sides):
                i1 = (i + 1) % sides
                faces.append((k * sides + i, k * sides + i1,
                              (k + 1) * sides + i1, (k + 1) * sides + i))
                face_smooth.append(True)
        if caps:
            faces.append(tuple(reversed(range(sides))))
            face_smooth.append(False)
            faces.append(tuple(range((P - 1) * sides, P * sides)))
            face_smooth.append(False)
        return self.add_mesh(label, verts, faces, mat,
                             face_smooth=face_smooth,
                             closed=caps)

    def lathe_closed(self, label, profile_loop, center, axis, mat, sides=48,
                     radial_fn=None):
        c = Vector(center)
        a, u, v = basis_around_axis(axis)
        P = len(profile_loop)
        verts = []
        for i in range(sides):
            th = 2.0 * math.pi * i / sides
            for j, (r, h) in enumerate(profile_loop):
                rr = r * (radial_fn(j, th) if radial_fn else 1.0)
                verts.append(tuple(c + a * h + u * (math.cos(th) * rr)
                                   + v * (math.sin(th) * rr)))
        faces = []
        for i in range(sides):
            i1 = (i + 1) % sides
            for j in range(P):
                j1 = (j + 1) % P
                faces.append((i * P + j, i1 * P + j, i1 * P + j1, i * P + j1))
        return self.add_mesh(label, verts, faces, mat, smooth=True, closed=True)

    def ring(self, label, center, axis, r_in, r_out, h0, h1, mat, sides=48,
             chamfer=0.001):
        c = max(0.0, min(chamfer, (r_out - r_in) * 0.35, (h1 - h0) * 0.35))
        if c > 0.0:
            loop = [
                (r_in, h0), (r_out, h0),
                (r_out, h1 - c), (r_out - c, h1),
                (r_in + c, h1), (r_in, h1 - c),
            ]
        else:
            loop = [(r_in, h0), (r_out, h0), (r_out, h1), (r_in, h1)]
        return self.lathe_closed(label, loop, center, axis, mat, sides=sides)

    def sphere(self, label, center, radius, mat, scale=(1.0, 1.0, 1.0),
               segs=24, rings=14):
        cx, cy, cz = center
        sx, sy, sz = scale
        verts = []
        ring_start = []
        for r_i in range(rings + 1):
            phi = math.pi * r_i / rings
            y = math.cos(phi)
            rr = math.sin(phi)
            ring_start.append(len(verts))
            if r_i == 0 or r_i == rings:
                verts.append((cx, cy + radius * sy * y, cz))
            else:
                for s in range(segs):
                    th = 2.0 * math.pi * s / segs
                    verts.append((cx + radius * sx * rr * math.cos(th),
                                  cy + radius * sy * y,
                                  cz + radius * sz * rr * math.sin(th)))
        faces = []
        for r_i in range(rings):
            a0 = ring_start[r_i]
            a1 = ring_start[r_i + 1]
            if r_i == 0:
                for s in range(segs):
                    s1 = (s + 1) % segs
                    faces.append((a0, a1 + s1, a1 + s))
            elif r_i == rings - 1:
                for s in range(segs):
                    s1 = (s + 1) % segs
                    faces.append((a0 + s, a0 + s1, a1))
            else:
                for s in range(segs):
                    s1 = (s + 1) % segs
                    faces.append((a0 + s, a0 + s1, a1 + s1, a1 + s))
        return self.add_mesh(label, verts, faces, mat, smooth=True, closed=True)

    def sweep_tube(self, label, path, radii, mat, sides=16, caps=True,
                   ref=(1.0, 0.0, 0.0)):
        pts = [Vector(p) for p in path]
        N = len(pts)
        assert N >= 2
        radii = [(r, r) if isinstance(r, (int, float)) else (r[0], r[1]) for r in radii]
        tangents = []
        for i in range(N):
            if i == 0:
                t = pts[1] - pts[0]
            elif i == N - 1:
                t = pts[-1] - pts[-2]
            else:
                t = pts[i + 1] - pts[i - 1]
            tangents.append(t.normalized())
        refv = Vector(ref)
        t0 = tangents[0]
        u = refv - t0 * refv.dot(t0)
        if u.length < 1e-5:
            alt = Vector((0.0, 0.0, 1.0)) if abs(t0.z) < 0.9 else Vector((0.0, 1.0, 0.0))
            u = alt - t0 * alt.dot(t0)
        u.normalize()
        prev_t = t0
        verts = []
        for i, p in enumerate(pts):
            t = tangents[i]
            if i > 0:
                q = prev_t.rotation_difference(t)
                u = q @ u
                u = (u - t * u.dot(t)).normalized()
            prev_t = t
            v = t.cross(u).normalized()
            ra, rb = radii[i]
            for s in range(sides):
                th = 2.0 * math.pi * s / sides
                verts.append(tuple(p + u * (math.cos(th) * ra)
                                   + v * (math.sin(th) * rb)))
        faces = []
        face_smooth = []
        for i in range(N - 1):
            for s in range(sides):
                s1 = (s + 1) % sides
                faces.append((i * sides + s, i * sides + s1,
                              (i + 1) * sides + s1, (i + 1) * sides + s))
                face_smooth.append(True)
        if caps:
            faces.append(tuple(reversed(range(sides))))
            face_smooth.append(False)
            faces.append(tuple(range((N - 1) * sides, N * sides)))
            face_smooth.append(False)
        return self.add_mesh(label, verts, faces, mat,
                             face_smooth=face_smooth, closed=caps)

    def loft(self, label, rings, mat, closed_ring=True, caps=True, smooth=True,
             face_mats_fn=None, closed_volume=True):
        K = len(rings)
        M = len(rings[0])
        for ring in rings:
            assert len(ring) == M
        verts = [p for ring in rings for p in ring]
        faces = []
        face_smooth = []
        face_mats = [] if face_mats_fn else None
        for k in range(K - 1):
            for i in range(M if closed_ring else M - 1):
                i1 = (i + 1) % M
                f = (k * M + i, k * M + i1,
                     (k + 1) * M + i1, (k + 1) * M + i)
                faces.append(f)
                face_smooth.append(smooth)
                if face_mats_fn:
                    face_mats.append(face_mats_fn(k, i, face_center(verts, f)))
        if caps and closed_ring:
            faces.append(tuple(reversed(range(0, M))))
            face_smooth.append(False)
            faces.append(tuple(range((K - 1) * M, K * M)))
            face_smooth.append(False)
            if face_mats_fn:
                face_mats.extend([0, 0])
        return self.add_mesh(
            label, verts, faces, mat, smooth=smooth,
            face_smooth=face_smooth, face_mats=face_mats,
            closed=(closed_volume and caps and closed_ring))

    def poly_z(self, label, cx, cy, z0, thickness, pts2d, mat, closed=True):
        n = len(pts2d)
        verts = [(cx + u, cy + v, z0) for (u, v) in pts2d]
        verts += [(cx + u, cy + v, z0 + thickness) for (u, v) in pts2d]
        faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
        for i in range(n):
            i1 = (i + 1) % n
            faces.append((i, i1, n + i1, n + i))
        return self.add_mesh(label, verts, faces, mat, face_smooth=[False] * len(faces),
                             closed=closed)

    def arc_band_z(self, label, cx, cy, z0, thickness, r_in, r_out,
                   a0, a1, mat, segs=16):
        verts = []
        for i in range(segs + 1):
            a = a0 + (a1 - a0) * i / segs
            sx, sy = math.sin(a), math.cos(a)
            for r in (r_in, r_out):
                for z in (z0, z0 + thickness):
                    verts.append((cx + sx * r, cy + sy * r, z))
        # index layout per step: inner_bottom, inner_top, outer_bottom, outer_top
        faces = []
        for i in range(segs):
            b = i * 4
            n = (i + 1) * 4
            # front (+Z) and back (-Z)
            faces.append((b + 1, n + 1, n + 3, b + 3))
            faces.append((b, b + 2, n + 2, n))
            faces.append((b, n, n + 1, b + 1))      # inner wall
            faces.append((b + 2, b + 3, n + 3, n + 2))  # outer wall
        faces.append((0, 1, 3, 2))
        last = segs * 4
        faces.append((last, last + 2, last + 3, last + 1))
        return self.add_mesh(label, verts, faces, mat, face_smooth=[False] * len(faces),
                             closed=True)

    def text(self, label, body, size, pos, mat, align_x="CENTER",
             align_y="CENTER", extrude=0.0004, resolution=2):
        cu = bpy.data.curves.new(self._obj_name(label), "FONT")
        cu.body = body
        cu.size = size
        cu.extrude = extrude
        cu.align_x = align_x
        cu.align_y = align_y
        cu.resolution_u = resolution
        ob = bpy.data.objects.new(cu.name, cu)
        bpy.context.collection.objects.link(ob)
        x, y, z = pos
        ob.location = (x, -z, y)
        ob.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        me.transform(ob.matrix_world)
        me.materials.clear()
        me.materials.append(mat)
        for p in me.polygons:
            p.use_smooth = False
        obj = bpy.data.objects.new(me.name, me)
        bpy.context.collection.objects.link(obj)
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.curves.remove(cu)
        self.objects.append(obj)
        return obj

    # -- helpers used by builders ------------------------------------------
    def oriented_quad(self, label, corners, mat, thickness=0.0):
        """Adds a single quad, optionally extruded slightly along its normal."""
        p = [Vector(c) for c in corners]
        n = (p[1] - p[0]).cross(p[2] - p[0])
        if n.length < 1e-12:
            return None
        n.normalize()
        if thickness <= 0.0:
            return self.add_mesh(label, [tuple(v) for v in p], [(0, 1, 2, 3)], mat,
                                 smooth=False, closed=False)
        low = [tuple(v - n * thickness * 0.5) for v in p]
        high = [tuple(v + n * thickness * 0.5) for v in p]
        verts = low + high
        faces = [(0, 1, 2, 3), (4, 7, 6, 5),
                 (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
        return self.add_mesh(label, verts, faces, mat, smooth=False, closed=True)


# ---------------------------------------------------------------------------
# Body / airfoil helpers
# ---------------------------------------------------------------------------
def interp_station(stations, z):
    """stations: sorted list of (z, hw, top, bottom, n)."""
    if z <= stations[0][0]:
        return stations[0][1:]
    if z >= stations[-1][0]:
        return stations[-1][1:]
    for a, b in zip(stations, stations[1:]):
        if a[0] <= z <= b[0]:
            t = (z - a[0]) / (b[0] - a[0])
            return tuple(a[j] + (b[j] - a[j]) * t for j in range(1, 5))
    raise AssertionError("unreachable")


def superellipse_ring(cx, hw, top, bottom, n, z, count):
    cy = 0.5 * (top + bottom)
    hh = 0.5 * (top - bottom)
    pts = []
    for i in range(count):
        th = 2.0 * math.pi * i / count
        c, s = math.cos(th), math.sin(th)
        x = cx + hw * math.copysign(abs(c) ** (2.0 / n), c)
        y = cy + hh * math.copysign(abs(s) ** (2.0 / n), s)
        pts.append((x, y, z))
    return pts


def body_surface_point(stations, cx, side, y, z, offset=0.0):
    hw, top, bottom, n = interp_station(stations, z)
    cy = 0.5 * (top + bottom)
    hh = 0.5 * (top - bottom)
    dy = (y - cy) / hh
    dy = max(-0.985, min(0.985, dy))
    x_rel = hw * max(0.0, 1.0 - abs(dy) ** n) ** (1.0 / n)
    # outward normal ellipse/superellipse gradient
    gx = (abs(x_rel / max(hw, 1e-6)) ** (n - 1.0)) / max(hw, 1e-6)
    gy = math.copysign(abs(dy) ** (n - 1.0), dy) / max(hh, 1e-6)
    nl = math.hypot(gx, gy)
    if nl < 1e-8:
        nx, ny = 0.0, 1.0
    else:
        nx, ny = gx / nl, gy / nl
    px = cx + side * (x_rel + offset * nx)
    py = y + offset * ny
    return (px, py, z), (side * nx, ny, 0.0)


def add_body_stripe(part, label, stations, cx, z0, z1, yc_fn, half_width,
                    mat, offset=0.003, samples=36):
    for side in (-1.0, 1.0):
        rows = (-half_width, 0.0, half_width)
        grid = []
        normals = []
        for si in range(samples + 1):
            z = z0 + (z1 - z0) * si / samples
            yc = yc_fn(z)
            col = []
            coln = []
            for dy in rows:
                p, nrm = body_surface_point(stations, cx, side, yc + dy, z, offset)
                col.append(p)
                coln.append(nrm)
            grid.append(col)
            normals.append(coln)
        verts = []
        faces = []
        for si in range(samples + 1):
            for ri in range(3):
                verts.append(grid[si][ri])
        for si in range(samples):
            for ri in range(2):
                a = si * 3 + ri
                b = (si + 1) * 3 + ri
                c = (si + 1) * 3 + ri + 1
                d = si * 3 + ri + 1
                corners = [Vector(verts[i]) for i in (a, b, c, d)]
                nrm = (corners[1] - corners[0]).cross(corners[3] - corners[0])
                wanted = Vector(normals[si][ri])
                face = (a, b, c, d) if nrm.dot(wanted) >= 0 else (d, c, b, a)
                faces.append(face)
        part.add_mesh(label, verts, faces, mat, smooth=True, closed=False)


def naca4_loop(n=14, m=0.02, p=0.4, t=0.12):
    us = [0.5 * (1.0 - math.cos(math.pi * i / (n - 1))) for i in range(n)]

    def yc_of(u):
        if m == 0.0:
            return 0.0
        if u < p:
            return m / (p * p) * (2.0 * p * u - u * u)
        return m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * u - u * u)

    def yt_of(u):
        return 5.0 * t * (0.2969 * math.sqrt(max(u, 0.0)) - 0.1260 * u
                          - 0.3516 * u * u + 0.2843 * u ** 3 - 0.1036 * u ** 4)

    pts = []
    for u in us:
        pts.append((u, yc_of(u) + yt_of(u)))
    for u in reversed(us[1:-1]):
        pts.append((u, yc_of(u) - yt_of(u)))
    return pts


def loft_closed_body(part, label, stations, cx, mat, n_around=56, samples=None):
    if samples is None:
        samples = stations
    rings = []
    for (z, hw, top, bottom, n) in samples:
        rings.append(superellipse_ring(cx, hw, top, bottom, n, z, n_around))
    return part.loft(label, rings, mat, closed_ring=True, caps=True,
                     smooth=True, closed_volume=True)


def beam_between(part, label, a, b, width, depth, mat, bevel=0.004):
    a = Vector(a)
    b = Vector(b)
    span = b - a
    length = span.length
    q = Vector((0.0, 1.0, 0.0)).rotation_difference(span / length)
    return part.box(label, tuple((a + b) * 0.5), (width * 0.5, length * 0.5, depth * 0.5),
                    mat, bevel=bevel, rot=q.to_matrix(), bevel_segments=2)


def gauge_tick(part, label, cx, cy, z0, thickness, angle, r0, r1, halfw, mat):
    d = (math.sin(angle), math.cos(angle))
    t = (math.cos(angle), -math.sin(angle))
    pts = [
        (d[0] * r0 - t[0] * halfw, d[1] * r0 - t[1] * halfw),
        (d[0] * r0 + t[0] * halfw, d[1] * r0 + t[1] * halfw),
        (d[0] * r1 + t[0] * halfw, d[1] * r1 + t[1] * halfw),
        (d[0] * r1 - t[0] * halfw, d[1] * r1 - t[1] * halfw),
    ]
    return part.poly_z(label, cx, cy, z0, thickness, pts, mat)


def pointer_poly(angle, length, tail, cw, tip):
    d = (math.sin(angle), math.cos(angle))
    t = (math.cos(angle), -math.sin(angle))

    def pt(x, y):
        return (d[0] * y + t[0] * x, d[1] * y + t[1] * x)

    return [pt(-cw, -tail), pt(cw, -tail), pt(tip, length), pt(-tip, length)]


# ---------------------------------------------------------------------------
# Instrument needles, ball, miniature aircraft
# ---------------------------------------------------------------------------
def build_needle(name, length, tail, cw, tip, thickness=0.0018):
    p = Part(name)
    p.poly_z("pointer", 0.0, 0.0, -thickness * 0.5, thickness,
             [(-cw, -tail), (cw, -tail), (tip, length), (-tip, length)],
             M("marking_white"))
    p.cylinder("hub", (0, 0, -0.0012), (0, 0, 0.0030), 0.0049, M("steel"), sides=20)
    p.cylinder("hub_cap", (0, 0, 0.0030), (0, 0, 0.0038), 0.0024, M("dark_metal"), sides=16)
    return p


def build_heading_card():
    p = Part("needle-hdg")
    # Thin dark card disc; pivot sits at card centre.
    p.cylinder("card", (0, 0, -0.0008), (0, 0, 0.0), 0.0378, M("dial_black"), sides=52)
    z0, thick = 0.0000, 0.0007
    for i in range(24):
        angle = i * 2.0 * math.pi / 24.0
        if i % 6 == 0:
            mat = M("gauge_orange") if i == 0 else M("marking_white")
            gauge_tick(p, f"tick_major_{i}", 0.0, 0.0, z0, thick, angle,
                       0.0245, 0.0376, 0.00185, mat)
        elif i % 2 == 0:
            gauge_tick(p, f"tick_med_{i}", 0.0, 0.0, z0, thick, angle,
                       0.0300, 0.0376, 0.00105, M("marking_white"))
        else:
            gauge_tick(p, f"tick_minor_{i}", 0.0, 0.0, z0, thick, angle,
                       0.0338, 0.0376, 0.00065, M("marking_dim"))
    # Fine degree ticks between 5-degree marks.
    for i in range(72):
        angle = i * 2.0 * math.pi / 72.0
        if i % 3 == 0:
            continue
        gauge_tick(p, f"tick_fine_{i}", 0.0, 0.0, z0, thick, angle,
                   0.0352, 0.0374, 0.00035, M("marking_dim"))
    labels = [
        (0.0, "N", 0.0245, M("gauge_orange")),
        (30.0, "3", 0.0245, M("marking_white")),
        (60.0, "6", 0.0245, M("marking_white")),
        (90.0, "E", 0.0245, M("marking_white")),
        (120.0, "12", 0.0245, M("marking_white")),
        (150.0, "15", 0.0245, M("marking_white")),
        (180.0, "S", 0.0245, M("marking_white")),
        (210.0, "21", 0.0245, M("marking_white")),
        (240.0, "24", 0.0245, M("marking_white")),
        (270.0, "W", 0.0245, M("marking_white")),
        (300.0, "30", 0.0245, M("marking_white")),
        (330.0, "33", 0.0245, M("marking_white")),
    ]
    for deg, text, radius, mat in labels:
        a = math.radians(deg)
        x = math.sin(a) * radius
        y = math.cos(a) * radius
        p.text(f"lbl_{text}", text, 0.0060, (x, y, 0.0002), mat, resolution=1)
    return p


def build_att_ball():
    p = Part("att-ball")
    p.sphere("ball", (0, 0, 0), 0.0042, M("plastic_black"), segs=24, rings=14)
    # Small painted equator/center pip makes the ball read as a slip ball.
    p.sphere("pip", (-0.0006, 0.0006, 0.0036), 0.0011, M("marking_dim"), segs=10, rings=6)
    return p


def build_turn_plane():
    p = Part("turn-plane")
    z0, thick = -0.0012, 0.0024
    white = M("marking_white")
    # Swept wings.
    for side in (-1.0, 1.0):
        pts = [(side * 0.0025, 0.0085), (side * 0.0210, 0.0062),
               (side * 0.0210, 0.0041), (side * 0.0025, 0.0012)]
        if side < 0:
            pts = list(reversed(pts))
        p.poly_z("wing", 0.0, 0.0, z0, thick, pts, white)
    # Fuselage & nose.
    fus = [(-0.0013, 0.0105), (0.0013, 0.0105), (0.0020, -0.0020),
           (0.0018, -0.0130), (0.0, -0.0150), (-0.0018, -0.0130),
           (-0.0020, -0.0020)]
    p.poly_z("fuselage", 0.0, 0.0, z0, thick, fus, white)
    # Tailplane.
    tail = [(-0.0085, -0.0084), (-0.0012, -0.0092), (0.0012, -0.0092),
            (0.0085, -0.0084), (0.0068, -0.0118), (-0.0068, -0.0118)]
    p.poly_z("tailplane", 0.0, 0.0, z0, thick, tail, white)
    nose = [(-0.0015, 0.0138), (0.0015, 0.0138), (0.0, 0.0175)]
    p.poly_z("nose", 0.0, 0.0, z0, thick, nose, M("gauge_orange"))
    # Raised centre fin.
    p.box("fin", (0.0, -0.0068, 0.0014), (0.0010, 0.0055, 0.0008), white, bevel=0.0004)
    return p


# ---------------------------------------------------------------------------
# Power / flap / trim / pedals
# ---------------------------------------------------------------------------
def build_plunger(name, knob_mat):
    p = Part(name)
    # Long chrome rod extending well into the panel bezel so it never disconnects at full travel.
    p.cylinder("shaft", (0, 0, -0.14), (0, 0, 0.012), 0.0058, M("chrome"), sides=20)
    p.ring("collar", (0, 0, 0), (0, 0, 1), 0.0062, 0.0110, 0.0000, 0.0042,
           M("bezel_metal"), sides=32, chamfer=0.0012)
    profile = [
        (0.0060, 0.0030), (0.0150, 0.0035), (0.0188, 0.0062),
        (0.0200, 0.0095), (0.0200, 0.0280), (0.0193, 0.0335),
        (0.0170, 0.0368), (0.0130, 0.0384),
    ]

    def knurl(k, th):
        if 2 <= k <= 5:
            return 1.0 + 0.046 * math.cos(18.0 * th)
        return 1.0

    p.revolve("knob", profile, (0, 0, 0), (0, 0, 1), knob_mat, sides=72,
              radial_fn=knurl, caps=True)
    # Slightly recessed ivory face cap with a small chrome centre button.
    p.cylinder("face_cap", (0, 0, 0.0382), (0, 0, 0.0398), 0.0108, M("knob_white"), sides=32)
    p.ring("face_ring", (0, 0, 0), (0, 0, 1), 0.0106, 0.0132, 0.0374, 0.0400,
           M("dark_metal"), sides=32, chamfer=0.0008)
    p.cylinder("face_button", (0, 0, 0.0396), (0, 0, 0.0410), 0.0046, M("chrome"), sides=20)
    return p


def build_flaps():
    p = Part("flaps")
    # Hinge barrel at the pivot.
    p.cylinder("hinge", (-0.013, 0, 0), (0.013, 0, 0), 0.0075, M("steel"), sides=20)
    # Curved chrome arm out to the handle (0.030, 0.078).
    path = [(0.0, 0.0, 0.0), (0.0, 0.007, 0.022), (0.0, 0.017, 0.050),
            (0.0, 0.026, 0.073), (0.0, 0.030, 0.080)]
    p.sweep_tube("arm", path, [0.0065, 0.0058, 0.0052, 0.0055, 0.0062],
                 M("chrome"), sides=16, ref=(1.0, 0.0, 0.0))
    handle = Vector((0.0, 0.031, 0.082))
    rot = Matrix.Rotation(-0.2, 3, "X")
    p.box("grip", tuple(handle), (0.022, 0.0125, 0.0150), M("plastic_black"),
          bevel=0.007, bevel_segments=3, rot=rot)
    # White detent button on top of the handle.
    p.box("detent_button", tuple(handle + rot @ Vector((0.0, 0.0125, 0.0))),
          (0.0125, 0.0026, 0.0065), M("marking_white"), bevel=0.0020,
          bevel_segments=2, rot=rot)
    # Chrome release trigger on the front face.
    p.box("trigger", tuple(handle + rot @ Vector((0.0, 0.006, 0.0152))),
          (0.0065, 0.0040, 0.0022), M("chrome"), bevel=0.0015,
          bevel_segments=2, rot=rot)
    # Small side grip pads.
    for side in (-1.0, 1.0):
        p.box("grip_pad", tuple(handle + rot @ Vector((side * 0.0225, 0.0, 0.0))),
              (0.0018, 0.0085, 0.0105), M("rubber_black"), bevel=0.0015,
              bevel_segments=2, rot=rot)
    return p


def build_trim_wheel():
    p = Part("trim-wheel")
    # Scalloped/notched outer rim revolving about local X.
    rim_loop = [
        (0.0400, -0.0140), (0.0485, -0.0150), (0.0518, -0.0120),
        (0.0518, 0.0120), (0.0485, 0.0150), (0.0400, 0.0140),
    ]

    def notch(j, th):
        if rim_loop[j][0] > 0.046:
            groove = max(0.0, math.cos(16.0 * th)) ** 4
            return 1.0 - 0.055 * groove
        return 1.0

    p.lathe_closed("rim", rim_loop, (0, 0, 0), (1, 0, 0), M("plastic_black"),
                   sides=96, radial_fn=notch)
    # Inner web and chrome hub.
    p.cylinder("web", (-0.005, 0, 0), (0.005, 0, 0), 0.0400, M("dark_metal"), sides=56)
    for side in (-1.0, 1.0):
        # Lightening recess ring on each face.
        p.ring("web_recess", (side * 0.0050, 0, 0), (side, 0, 0),
               0.0240, 0.0330, 0.0, 0.0012, M("panel_dark"), sides=48, chamfer=0.0005)
    p.cylinder("hub", (-0.019, 0, 0), (0.019, 0, 0), 0.0145, M("chrome_dull"), sides=36)
    p.cylinder("hub_cap_l", (-0.0215, 0, 0), (-0.0185, 0, 0), 0.0105, M("chrome"), sides=24)
    p.cylinder("hub_cap_r", (0.0185, 0, 0), (0.0215, 0, 0), 0.0105, M("chrome"), sides=24)
    # White index marker on the rim (moves with wheel so trim is readable).
    p.box("marker", (0.0, 0.0468, 0.0), (0.0155, 0.0042, 0.0085), M("marking_white"),
          bevel=0.0020, bevel_segments=2)
    p.box("marker_tip", (0.0, 0.045, 0.0), (0.0060, 0.0050, 0.0110), M("gauge_orange"),
          bevel=0.0018, bevel_segments=2)
    # Crank pin and knurled grip at 3 o'clock position.
    p.cylinder("crank_pin", (-0.016, 0.0, -0.036), (0.026, 0.0, -0.036), 0.0062,
               M("chrome"), sides=20)
    p.cylinder("crank_grip", (0.018, 0.0, -0.036), (0.032, 0.0, -0.036), 0.0080,
               M("leather_black"), sides=24)
    p.cylinder("crank_cap", (0.032, 0.0, -0.036), (0.0335, 0.0, -0.036), 0.0050,
               M("chrome"), sides=18)
    return p


def build_pedals(name):
    p = Part(name)
    rot = Matrix.Rotation(-0.18, 3, "X")
    floor_local_y = FLOOR_Y - RUDDER_Y

    for base_x in (0.0, 0.52):
        origin = Vector((base_x, 0.0, 0.0))

        def pt(x, y, z):
            return tuple(origin + rot @ Vector((x, y, z)))

        # Main aluminium pedal plate and rear reinforcement.
        p.box("pedal_plate", tuple(origin), (0.041, 0.086, 0.0075),
              M("aluminum"), bevel=0.013, bevel_segments=3, rot=rot)
        p.box("pedal_back", pt(0.0, 0.0, -0.0125), (0.034, 0.078, 0.0080),
              M("dark_metal"), bevel=0.006, bevel_segments=2, rot=rot)
        # Curved rubber tread pad on the pilot-facing (+Z) face.
        p.box("pedal_pad", pt(0.0, 0.0, 0.0120), (0.034, 0.077, 0.0050),
              M("rubber_black"), bevel=0.006, bevel_segments=2, rot=rot)
        # Horizontal rubber ribs across the pad.
        rib_ys = (-0.060, -0.037, -0.014, 0.009, 0.032, 0.055)
        for j, ry in enumerate(rib_ys):
            p.box(f"rib_{j}", pt(0.0, ry, 0.0175), (0.031, 0.0048, 0.0042),
                  M("rubber_black"), bevel=0.0030, bevel_segments=2, rot=rot)
        # Toe-brake plate along the upper edge with a brushed hinge pin.
        p.box("brake_bar", pt(0.0, 0.079, 0.0130), (0.037, 0.0075, 0.0075),
              M("steel"), bevel=0.0045, bevel_segments=2, rot=rot)
        pin_a = origin + rot @ Vector((-0.043, 0.072, 0.010))
        pin_b = origin + rot @ Vector((0.043, 0.072, 0.010))
        p.cylinder("brake_pin", tuple(pin_a), tuple(pin_b), 0.0032, M("chrome"), sides=14)
        # Corner mounting bolts.
        for sx in (-1.0, 1.0):
            for sy in (-0.058, 0.058):
                p.cylinder("bolt", pt(sx * 0.028, sy, 0.0200),
                           pt(sx * 0.028, sy, 0.0230), 0.0032, M("steel"), sides=10)
        # Steel rudder arm from the lower pedal corner to the floor bracket.
        bottom = origin + rot @ Vector((0.0, -0.082, -0.004))
        floor_pt = Vector((base_x, floor_local_y, -0.020))
        beam_between(p, "rudder_arm", bottom, floor_pt, 0.026, 0.026,
                     M("steel"), bevel=0.004)
        p.box("floor_bracket", (base_x, floor_local_y + 0.012, -0.020),
              (0.033, 0.016, 0.034), M("dark_metal"), bevel=0.006, bevel_segments=2)
        p.cylinder("floor_pivot", (base_x - 0.024, floor_local_y + 0.016, -0.020),
                   (base_x + 0.024, floor_local_y + 0.016, -0.020),
                   0.0065, M("chrome_dull"), sides=16)
        # Return spring / linkage rod behind the arm.
        beam_between(p, "link_rod", pt(0.0, -0.030, -0.020),
                     Vector((base_x, floor_local_y + 0.010, -0.040)),
                     0.010, 0.010, M("dark_metal"), bevel=0.002)
    return p


# ---------------------------------------------------------------------------
# Yokes
# ---------------------------------------------------------------------------
def build_yoke(name):
    p = Part(name)
    # Long chrome control shaft running forward (-Z) well into the panel so it never disconnects at full back stick.
    p.cylinder("shaft", (0, 0, -0.34), (0, 0, -0.018), 0.0155, M("chrome"), sides=28)
    p.cylinder("shaft_step", (0, 0, -0.070), (0, 0, -0.018), 0.0190, M("chrome_dull"), sides=28)
    p.ring("shaft_ring", (0, 0, 0), (0, 0, 1), 0.0192, 0.0240, -0.216, -0.206,
           M("dark_metal"), sides=28, chamfer=0.0015)
    # Sculpted central boss (rounded wedge).
    p.box("boss_back", (0, 0, -0.018), (0.036, 0.027, 0.016), M("dark_metal"),
          bevel=0.011, bevel_segments=3)
    p.box("boss", (0, 0, 0.004), (0.051, 0.034, 0.026), M("plastic_black"),
          bevel=0.015, bevel_segments=4)
    p.box("boss_face", (0, 0, 0.026), (0.040, 0.027, 0.006), M("plastic_satin"),
          bevel=0.007, bevel_segments=3)
    # Oval Cessna badge plate on the pilot-facing face.
    oval = [(math.cos(t) * 0.032, math.sin(t) * 0.021) for t in
            [2.0 * math.pi * i / 40.0 for i in range(40)]]
    p.poly_z("badge_rim", 0.0, 0.0, 0.0280, 0.0028, oval, M("chrome"))
    oval_in = [(x * 0.83, y * 0.80) for (x, y) in oval]
    p.poly_z("badge_plate", 0.0, 0.0, 0.0308, 0.0012, oval_in, M("badge_plate"))
    p.text("badge_text", "CESSNA", 0.0070, (0.0, 0.0005, 0.0322), M("marking_white"),
           extrude=0.0005, resolution=2)
    # Small badge wing emblem above the lettering.
    for side in (-1.0, 1.0):
        win = [(side * 0.002, 0.0110), (side * 0.016, 0.0086),
               (side * 0.014, 0.0066), (side * 0.002, 0.0080)]
        if side < 0:
            win = list(reversed(win))
        p.poly_z("badge_wing", 0.0, 0.0, 0.0310, 0.0009, win, M("chrome"))

    for side in (-1.0, 1.0):
        # Swept ram-horn arm from the hub out to the grip shoulder.
        arm_path = [
            (side * 0.034, 0.001, 0.004),
            (side * 0.072, 0.008, 0.003),
            (side * 0.108, 0.015, 0.004),
            (side * 0.140, 0.019, 0.010),
            (side * 0.160, 0.013, 0.019),
            (side * 0.168, 0.002, 0.023),
        ]
        arm_radii = [0.0215, 0.0205, 0.0195, 0.0185, 0.0180, 0.0175]
        p.sweep_tube(f"arm_{side}", arm_path, arm_radii, M("plastic_satin"),
                     sides=20, caps=True)
        # Sculpted vertical ram-horn grip with palm swell and finger grooves.
        grip_pts = []
        grip_radii = []
        ys = [-0.050, -0.042, -0.032, -0.020, -0.006, 0.010, 0.026,
              0.040, 0.054, 0.068, 0.080, 0.089]
        for i, y in enumerate(ys):
            t = (y + 0.050) / 0.139
            x = side * (0.168 + 0.004 * math.sin(math.pi * t))
            z = 0.017 + 0.016 * t + 0.003 * math.sin(math.pi * t)
            rx = 0.0145 + 0.0055 * math.sin(math.pi * min(1.0, max(0.0, (y + 0.05) / 0.11)))
            rz = 0.0165 + 0.0070 * math.sin(math.pi * min(1.0, max(0.0, (y + 0.05) / 0.11)))
            if y > 0.070:
                rx *= 0.92
                rz *= 0.92
            grip_pts.append((x, y, z))
            grip_radii.append((rx, rz))
        p.sweep_tube(f"grip_{side}", grip_pts, grip_radii, M("leather_black"),
                     sides=24, caps=True, ref=(1.0, 0.0, 0.0))
        # Rounded end caps for the grip.
        b = grip_pts[0]
        p.sphere(f"grip_bottom_{side}", b, 0.0148, M("leather_black"),
                 scale=(1.0, 0.72, 1.12), segs=20, rings=10)
        tpos = grip_pts[-1]
        p.sphere(f"grip_top_{side}", tpos, 0.0138, M("leather_black"),
                 scale=(1.0, 0.62, 1.05), segs=20, rings=10)
        # Subtle stitched seam ridge along the pilot-facing side of the grip.
        seam = []
        for y in ys[1:-1]:
            t = (y + 0.050) / 0.139
            x = side * (0.168 + 0.004 * math.sin(math.pi * t))
            z = 0.017 + 0.016 * t + 0.003 * math.sin(math.pi * t)
            rz = 0.0165 + 0.0070 * math.sin(math.pi * min(1.0, max(0.0, (y + 0.05) / 0.11)))
            seam.append((x, y, z + rz - 0.0005))
        p.sweep_tube(f"seam_{side}", seam, [0.0014] * len(seam), M("seat_trim"),
                     sides=8, caps=True, ref=(1.0, 0.0, 0.0))
        # Thumb button at the top front of the grip.
        btn_y = 0.070
        t = (btn_y + 0.050) / 0.139
        bx = side * (0.168 + 0.004 * math.sin(math.pi * t))
        bz = 0.017 + 0.016 * t + 0.003 * math.sin(math.pi * t)
        front_z = bz + 0.0250
        btn_mat = M("button_red") if side < 0 else M("button_white")
        p.ring(f"btn_bezel_{side}", (bx, btn_y, front_z - 0.004), (0, 0, 1),
               0.0062, 0.0102, 0.0, 0.0050, M("chrome"), sides=24, chamfer=0.0012)
        p.cylinder(f"btn_{side}", (bx, btn_y, front_z), (bx, btn_y, front_z + 0.0075),
                   0.0068, btn_mat, sides=22)
        p.sphere(f"btn_dome_{side}", (bx, btn_y, front_z + 0.0075), 0.0068,
                 btn_mat, scale=(1.0, 1.0, 0.45), segs=18, rings=8)
    return p


# ---------------------------------------------------------------------------
# Cockpit instrument gauges (static bezels, dials, ticks, labels)
# ---------------------------------------------------------------------------
def gauge_angle_270(f):
    return -0.75 * math.pi + max(0.0, min(1.0, f)) * 1.5 * math.pi


def gauge_base(p, label, cx, cy, outer=0.0455, inner=0.0398,
               center_post=False, bezel_mat="bezel_metal", screws=True):
    # Chamfered outer bezel ring with a stepped front face.
    loop = [
        (inner, 0.0),
        (outer - 0.0015, 0.0),
        (outer, 0.0020),
        (outer, 0.0205),
        (outer - 0.0016, BEZEL_FRONT_Z),
        (inner + 0.0012, BEZEL_FRONT_Z),
        (inner, BEZEL_FRONT_Z - 0.0020),
    ]
    p.lathe_closed(f"{label}_bezel", loop, (cx, cy, PANEL_Z), (0, 0, 1),
                   M(bezel_mat), sides=64)
    # Thin bright inner ring around the recessed dial.
    p.ring(f"{label}_trim", (cx, cy, PANEL_Z), (0, 0, 1),
           inner + 0.0004, inner + 0.0016, 0.0196, 0.0228,
           M("chrome_dull"), sides=64, chamfer=0.0005)
    # Recessed dial plate.
    disc_r = inner + 0.0008
    p.cylinder(f"{label}_dial", (cx, cy, PANEL_Z + 0.0050),
               (cx, cy, PANEL_Z + DIAL_Z), disc_r, M("dial_black"), sides=56)
    if center_post:
        p.cylinder(f"{label}_post", (cx, cy, PANEL_Z + DIAL_Z),
                   (cx, cy, PANEL_Z + NEEDLE_Z_LOCAL - 0.0028),
                   0.0037, M("dark_metal"), sides=20)
    if screws:
        rr = 0.5 * (inner + outer)
        for k in range(4):
            a = math.pi * 0.25 + k * math.pi * 0.5
            sx = cx + math.sin(a) * rr
            sy = cy + math.cos(a) * rr
            p.cylinder(f"{label}_screw", (sx, sy, PANEL_Z + BEZEL_FRONT_Z - 0.0005),
                       (sx, sy, PANEL_Z + BEZEL_FRONT_Z + 0.0008),
                       0.0016, M("steel"), sides=12)


def dial_label(p, label, cx, cy, text, u, v, size, mat=None, align_x="CENTER"):
    p.text(label, text, size, (cx + u, cy + v, PANEL_Z + DIAL_Z + 0.00035),
           mat or M("marking_white"), align_x=align_x, extrude=0.0003,
           resolution=1)


def static_pointer(p, label, cx, cy, z0, thickness, angle, length, tail,
                   cw, tip, mat):
    pts = pointer_poly(angle, length, tail, cw, tip)
    p.poly_z(label, cx, cy, z0, thickness, pts, mat)


def dial_tick(p, label, cx, cy, angle, r0, r1, halfw, mat,
              z0=None, thickness=0.0008):
    if z0 is None:
        z0 = PANEL_Z + DIAL_Z
    gauge_tick(p, label, cx, cy, z0, thickness, angle, r0, r1, halfw, mat)


def dial_arc(p, label, cx, cy, r_in, r_out, a0, a1, mat, segs=16,
             z0=None, thickness=0.0008):
    if z0 is None:
        z0 = PANEL_Z + DIAL_Z
    p.arc_band_z(label, cx, cy, z0, thickness, r_in, r_out, a0, a1, mat, segs=segs)


def build_asi_gauge(p, cx, cy, label="asi"):
    gauge_base(p, label, cx, cy, center_post=True)
    for i in range(21):
        f = i / 20.0
        a = gauge_angle_270(f)
        major = i % 2 == 0
        dial_tick(p, f"{label}_tick{i}", cx, cy, a,
                  0.0305 if major else 0.0340, 0.0380,
                  0.0010 if major else 0.00055, M("marking_white"))
    arc = lambda kts: gauge_angle_270(kts / 200.0)
    dial_arc(p, f"{label}_arc_white", cx, cy, 0.0240, 0.0262,
             arc(40.0), arc(85.0), M("marking_white"), segs=14)
    dial_arc(p, f"{label}_arc_green", cx, cy, 0.0266, 0.0290,
             arc(45.0), arc(129.0), M("gauge_green"), segs=22)
    dial_arc(p, f"{label}_arc_yellow", cx, cy, 0.0266, 0.0290,
             arc(129.0), arc(163.0), M("gauge_yellow"), segs=10)
    dial_arc(p, f"{label}_arc_red", cx, cy, 0.0242, 0.0302,
             arc(163.0), arc(166.0), M("gauge_red"), segs=3)
    dial_label(p, f"{label}_lbl", cx, cy, "AIRSPEED", 0.0, -0.0250, 0.0046)
    dial_label(p, f"{label}_lbl2", cx, cy, "KNOTS", 0.0, -0.0310, 0.0037,
               M("marking_dim"))


def build_attitude_gauge(p, cx, cy, label="att"):
    gauge_base(p, label, cx, cy, center_post=False)
    r = 0.0362
    z0 = PANEL_Z + DIAL_Z
    # Sky and ground halves of the horizon card.
    sky = [(math.cos(math.pi * i / 28.0) * r, math.sin(math.pi * i / 28.0) * r)
           for i in range(29)]
    ground = [(math.cos(math.pi + math.pi * i / 28.0) * r,
               math.sin(math.pi + math.pi * i / 28.0) * r) for i in range(29)]
    p.poly_z(f"{label}_sky", cx, cy, z0, 0.00045, sky, M("paint_blue"))
    p.poly_z(f"{label}_ground", cx, cy, z0, 0.00045, ground, M("att_ground"))
    # Horizon line.
    p.poly_z(f"{label}_horizon", cx, cy, z0 + 0.00055, 0.00035,
             [(-0.0362, -0.0008), (0.0362, -0.0008),
              (0.0362, 0.0008), (-0.0362, 0.0008)], M("marking_white"))
    # Pitch ladder bars.
    for j, (py, half) in enumerate(((0.0085, 0.012), (0.017, 0.008), (0.025, 0.005))):
        for sign in (-1.0, 1.0):
            y = sign * py
            hw = half
            if abs(y) < r - 0.002:
                p.poly_z(f"{label}_pitch_{j}_{sign}", cx, cy, z0 + 0.00055, 0.00035,
                         [(-hw, y - 0.0006), (hw, y - 0.0006),
                          (hw, y + 0.0006), (-hw, y + 0.0006)], M("marking_dim"))
    # Bank ticks around the upper rim.
    for deg in (-60.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 60.0):
        a = math.radians(deg)
        major = deg == 0.0 or abs(deg) == 30.0 or abs(deg) == 60.0
        dial_tick(p, f"{label}_bank_{deg}", cx, cy, a,
                  0.0328 if major else 0.0348, 0.0382,
                  0.0010 if major else 0.00065, M("marking_white"))
    # Orange bank index.
    p.poly_z(f"{label}_index", cx, cy, PANEL_Z + 0.0114, 0.0009,
             [(-0.0045, 0.0302), (0.0045, 0.0302), (0.0, 0.0400)],
             M("gauge_orange"))
    # Fixed orange miniature aircraft symbol.
    zs = PANEL_Z + 0.0124
    for side in (-1.0, 1.0):
        x0, x1 = side * 0.0045, side * 0.0225
        lo, hi = min(x0, x1), max(x0, x1)
        p.poly_z(f"{label}_wing_{side}", cx, cy, zs, 0.0009,
                 [(lo, -0.0005), (hi, -0.0005), (hi, 0.0022), (lo, 0.0022)],
                 M("gauge_orange"))
    p.poly_z(f"{label}_pip", cx, cy, zs, 0.0009,
             [(-0.0026, -0.0016), (0.0026, -0.0016),
              (0.0026, 0.0032), (-0.0026, 0.0032)], M("gauge_orange"))


def build_altimeter_gauge(p, cx, cy, label="alt", static_hundreds=None):
    gauge_base(p, label, cx, cy, center_post=True)
    for i in range(50):
        a = 2.0 * math.pi * i / 50.0
        major = i % 5 == 0
        dial_tick(p, f"{label}_tick{i}", cx, cy, a,
                  0.0300 if major else 0.0342, 0.0380,
                  0.0011 if major else 0.00055, M("marking_white"))
    # Short, thick thousands pointer (static at rest altitude on the pilot gauge).
    static_pointer(p, f"{label}_thousands", cx, cy, PANEL_Z + DIAL_Z + 0.0010,
                   0.0010, 0.0, 0.0200, 0.0100, 0.0052, 0.0022, M("marking_dim"))
    if static_hundreds is not None:
        static_pointer(p, f"{label}_hundreds", cx, cy, PANEL_Z + DIAL_Z + 0.0024,
                       0.0010, static_hundreds, 0.0340, 0.0120, 0.0034, 0.0008,
                       M("marking_white"))
        p.cylinder(f"{label}_hub", (cx, cy, PANEL_Z + DIAL_Z + 0.0034),
                   (cx, cy, PANEL_Z + DIAL_Z + 0.0062), 0.0052, M("steel"), sides=20)
    # Kollsman window.
    p.poly_z(f"{label}_koll_frame", cx, cy, PANEL_Z + DIAL_Z, 0.00055,
             [(-0.0115, -0.0260), (0.0115, -0.0260),
              (0.0115, -0.0185), (-0.0115, -0.0185)], M("dark_metal"))
    p.poly_z(f"{label}_koll", cx, cy, PANEL_Z + DIAL_Z + 0.00055, 0.00035,
             [(-0.0095, -0.0248), (0.0095, -0.0248),
              (0.0095, -0.0198), (-0.0095, -0.0198)], M("marking_white"))
    p.poly_z(f"{label}_koll_mark", cx, cy, PANEL_Z + DIAL_Z + 0.0009, 0.0003,
             [(-0.0004, -0.0242), (0.0004, -0.0242),
              (0.0004, -0.0204), (-0.0004, -0.0204)], M("dial_black"))
    dial_label(p, f"{label}_lbl", cx, cy, "ALT", 0.0, 0.0160, 0.0044)


def build_turn_gauge_base(p, cx, cy, label="turn"):
    gauge_base(p, label, cx, cy, center_post=False)
    for i in range(-6, 7):
        deg = i * 10.0
        a = math.radians(deg)
        major = i % 3 == 0
        dial_tick(p, f"{label}_tick{i}", cx, cy, a,
                  0.0310 if major else 0.0345, 0.0380,
                  0.0010 if major else 0.00055, M("marking_white"))
    p.poly_z(f"{label}_index", cx, cy, PANEL_Z + 0.0114, 0.0009,
             [(-0.0042, 0.0395), (0.0042, 0.0395), (0.0, 0.0310)],
             M("gauge_orange"))
    # Inclinometer housing and curved glass tube along the lower rim.
    z0 = PANEL_Z + DIAL_Z
    p.arc_band_z(f"{label}_inc_housing", cx, cy, z0, 0.0007, 0.0160, 0.0280,
                 math.pi - 0.55, math.pi + 0.55, M("bezel_inner"), segs=18)
    p.arc_band_z(f"{label}_inc_tube", cx, cy, z0 + 0.0008, 0.0006, 0.0195, 0.0250,
                 math.pi - 0.51, math.pi + 0.51, M("chrome_dull"), segs=18)
    for side in (-0.085, 0.085):
        gauge_tick(p, f"{label}_wire", cx, cy, z0 + 0.0013, 0.0005,
                   math.pi + side, 0.0195, 0.0250, 0.0008, M("marking_white"))
    dial_label(p, f"{label}_lbl", cx, cy, "TURN", 0.0, 0.0175, 0.0039)


def build_heading_gauge_base(p, cx, cy, label="hdg"):
    gauge_base(p, label, cx, cy, center_post=False, screws=False)
    zs = PANEL_Z + 0.0156
    thick = 0.0009
    # Fixed lubber pointer and aircraft reference in front of the card.
    p.poly_z(f"{label}_lubber", cx, cy, zs, thick,
             [(-0.0045, 0.0395), (0.0045, 0.0395), (0.0, 0.0305)],
             M("gauge_orange"))
    for side in (-1.0, 1.0):
        x0, x1 = side * 0.0040, side * 0.0170
        lo, hi = min(x0, x1), max(x0, x1)
        p.poly_z(f"{label}_wing_{side}", cx, cy, zs, thick,
                 [(lo, -0.0007), (hi, -0.0007), (hi, 0.0017), (lo, 0.0017)],
                 M("marking_dim"))
    p.poly_z(f"{label}_pip", cx, cy, zs, thick,
             [(-0.0023, -0.0017), (0.0023, -0.0017),
              (0.0023, 0.0026), (-0.0023, 0.0026)], M("marking_dim"))
    # Chrome retaining ring at the outer card edge.
    p.ring(f"{label}_card_ring", (cx, cy, PANEL_Z + 0.0118), (0, 0, 1),
           0.0378, 0.0396, 0.0, 0.0016, M("chrome_dull"), sides=64, chamfer=0.0005)


def build_vsi_gauge(p, cx, cy, label="vsi", static_angle=None):
    gauge_base(p, label, cx, cy, center_post=True)
    for i in range(16):
        f = i / 8.0 - 1.0
        a = -0.5 * math.pi + f * math.pi
        major = i % 2 == 0
        dial_tick(p, f"{label}_tick{i}", cx, cy, a,
                  0.0308 if major else 0.0345, 0.0380,
                  0.00105 if major else 0.00055, M("marking_white"))
    if static_angle is not None:
        static_pointer(p, f"{label}_needle", cx, cy, PANEL_Z + DIAL_Z + 0.0020,
                       0.0011, static_angle, 0.0340, 0.0120, 0.0034, 0.0008,
                       M("marking_white"))
        p.cylinder(f"{label}_hub", (cx, cy, PANEL_Z + DIAL_Z + 0.0032),
                   (cx, cy, PANEL_Z + DIAL_Z + 0.0060), 0.0056, M("steel"), sides=20)
    dial_label(p, f"{label}_lbl", cx, cy, "VSI", 0.0, -0.0245, 0.0045)


def build_tach_gauge(p, cx, cy, label="tach"):
    gauge_base(p, label, cx, cy, center_post=True)
    for i in range(31):
        f = i / 30.0
        a = gauge_angle_270(f)
        major = i % 5 == 0
        dial_tick(p, f"{label}_tick{i}", cx, cy, a,
                  0.0302 if major else 0.0345, 0.0380,
                  0.00105 if major else 0.00055, M("marking_white"))
    arc = lambda rpm: gauge_angle_270(rpm / 3000.0)
    dial_arc(p, f"{label}_green", cx, cy, 0.0255, 0.0288,
             arc(2100.0), arc(2700.0), M("gauge_green"), segs=16)
    dial_arc(p, f"{label}_red", cx, cy, 0.0242, 0.0300,
             arc(2700.0), arc(2850.0), M("gauge_red"), segs=4)
    dial_label(p, f"{label}_lbl", cx, cy, "RPM", 0.0, -0.0250, 0.0043)
    dial_label(p, f"{label}_lbl2", cx, cy, "x100", 0.0, -0.0308, 0.0033,
               M("marking_dim"))


def build_vor_gauge(p, cx, cy, label="vor"):
    gauge_base(p, label, cx, cy, outer=0.0455, inner=0.0398,
               center_post=False, screws=False)
    for i in range(24):
        a = i * 2.0 * math.pi / 24.0
        major = i % 6 == 0
        dial_tick(p, f"{label}_tick{i}", cx, cy, a,
                  0.0285 if major else (0.0320 if i % 2 == 0 else 0.0345),
                  0.0378, 0.0011 if major else 0.0006,
                  M("gauge_orange") if i == 0 else M("marking_white"))
    # OBS outer scalloped bezel ring.
    ring_loop = [(0.0460, 0.0), (0.0520, 0.0), (0.0535, 0.0015),
                 (0.0535, 0.0105), (0.0518, 0.0125), (0.0460, 0.0125)]

    def obs_knurl(j, th):
        if 1 <= j <= 4:
            return 1.0 + 0.032 * math.cos(30.0 * th)
        return 1.0

    p.lathe_closed(f"{label}_obs_ring", ring_loop, (cx, cy, PANEL_Z), (0, 0, 1),
                   M("plastic_black"), sides=90, radial_fn=obs_knurl)
    # CDI vertical needle segments and centre aircraft dot.
    zs = PANEL_Z + DIAL_Z + 0.0006
    for sign in (-1.0, 1.0):
        y0, y1 = sign * 0.0060, sign * 0.0335
        lo, hi = min(y0, y1), max(y0, y1)
        p.poly_z(f"{label}_cdi_{sign}", cx, cy, zs, 0.0008,
                 [(-0.0011, lo), (0.0011, lo), (0.0011, hi), (-0.0011, hi)],
                 M("marking_white"))
        p.poly_z(f"{label}_dev_{sign}", cx, cy, zs - 0.0002, 0.0006,
                 [(-0.0105, -0.00035), (0.0105, -0.00035),
                  (0.0105, 0.00035), (-0.0105, 0.00035)], M("marking_dim"))
    p.poly_z(f"{label}_pip", cx, cy, zs + 0.0004, 0.0009,
             [(-0.0025, -0.0008), (0.0025, -0.0008),
              (0.0025, 0.0020), (0.0, 0.0042), (-0.0025, 0.0020)],
             M("gauge_orange"))
    dial_label(p, f"{label}_lbl", cx, cy, "VOR", 0.0, -0.0250, 0.0048)
    # OBS selector knob below-left of the gauge.
    kx, ky = cx - 0.063, cy - 0.022
    p.revolve(f"{label}_obs_knob",
              [(0.0070, 0.0), (0.0110, 0.0015), (0.0110, 0.016),
               (0.0095, 0.019), (0.0065, 0.020)],
              (kx, ky, PANEL_Z - 0.002), (0, 0, 1), M("plastic_black"), sides=36,
              radial_fn=lambda k, th: 1.0 + (0.055 * math.cos(10.0 * th) if 1 <= k <= 3 else 0.0),
              caps=True)
    p.cylinder(f"{label}_obs_cap", (kx, ky, PANEL_Z + 0.018),
               (kx, ky, PANEL_Z + 0.0205), 0.0060, M("knob_white"), sides=24)
    p.poly_z(f"{label}_obs_mark", kx, ky, PANEL_Z + 0.0205, 0.0005,
             [(-0.0008, 0.0010), (0.0008, 0.0010), (0.0008, 0.0088), (-0.0008, 0.0088)],
             M("dial_black"))
    p.text(f"{label}_obs_lbl", "OBS", 0.0042, (kx, ky - 0.0165, PANEL_Z + 0.0005),
           M("marking_white"), extrude=0.0003, resolution=1)


def avionics_unit(p, label, unit_y, index, display_hw):
    cx = 0.29
    front_z = PANEL_Z + 0.030
    # Face plate.
    p.box(f"{label}_face", (cx, unit_y, PANEL_Z + 0.0235),
          (0.104, 0.0218, 0.0070), M("plastic_black"), bevel=0.0035,
          bevel_segments=2)
    # Thin recessed trim line around the face.
    p.box(f"{label}_trim", (cx, unit_y, PANEL_Z + 0.0302),
          (0.099, 0.0188, 0.0012), M("panel_dark"), bevel=0.0015,
          bevel_segments=2)
    # Display glass with emissive screen material.
    screen_mat = M("screen_glow") if index == 0 else M("screen_blue")
    sx = cx - 0.018
    p.box(f"{label}_screen_bezel", (sx, unit_y + 0.0005, front_z),
          (display_hw + 0.0035, 0.0135, 0.0020), M("bezel_inner"),
          bevel=0.0022, bevel_segments=2)
    p.box(f"{label}_screen", (sx, unit_y + 0.0005, front_z + 0.0022),
          (display_hw, 0.0105, 0.0012), screen_mat, bevel=0.0010,
          bevel_segments=2)
    # Tiny scan-line/readout bars on the screens.
    for k in range(3):
        w = display_hw * (0.62 - 0.12 * k)
        p.box(f"{label}_scr_line{k}",
              (sx - display_hw * 0.25, unit_y + 0.0048 - k * 0.0040,
               front_z + 0.0035),
              (w * 0.45, 0.0007, 0.0003), M("marking_white"), bevel=0.0)
    # Two knurled concentric knobs on the right.
    for k, knob_x in enumerate((0.360, 0.382)):
        kcenter = (knob_x, unit_y - 0.0050, front_z + 0.0012)
        p.revolve(f"{label}_knob{k}",
                  [(0.0070, 0.0), (0.0078, 0.0015), (0.0078, 0.0105),
                   (0.0068, 0.0125), (0.0050, 0.0135)],
                  kcenter, (0, 0, 1), M("plastic_black"), sides=32,
                  radial_fn=lambda kk, th: 1.0 + (0.09 * math.cos(8.0 * th) if 1 <= kk <= 3 else 0.0),
                  caps=True)
        p.cylinder(f"{label}_knobcap{k}",
                   (knob_x, unit_y - 0.0050, front_z + 0.0140),
                   (knob_x, unit_y - 0.0050, front_z + 0.0148),
                   0.0038, M("chrome_dull"), sides=18)
    # Row of small soft keys along the bottom of the display.
    for k in range(5):
        bx = sx - display_hw + 0.007 + k * (2.0 * (display_hw - 0.006) / 4.0)
        p.box(f"{label}_key{k}", (bx, unit_y - 0.0148, front_z + 0.0011),
              (0.0040, 0.0022, 0.0015), M("button_white"), bevel=0.0008,
              bevel_segments=2)
    # Small status LEDs above the screen.
    for k in range(3):
        p.cylinder(f"{label}_led{k}",
                   (cx - 0.085 + k * 0.006, unit_y + 0.0152, front_z - 0.0004),
                   (cx - 0.085 + k * 0.006, unit_y + 0.0152, front_z + 0.0014),
                   0.0013, M("button_red" if k == 0 else "gauge_green"), sides=10)
    # Unit label.
    p.text(f"{label}_lbl", ("GPS", "COM/NAV", "AUDIO", "XPDR")[index], 0.0042,
           (cx - 0.070, unit_y + 0.0142, front_z + 0.0008), M("marking_dim"),
           align_x="LEFT", extrude=0.0003, resolution=1)


def build_radio_stack(p):
    stack_cx = 0.29
    # Dark recessed rack frame.
    p.box("stack_frame", (stack_cx, -0.28, PANEL_Z + 0.003),
          (0.112, 0.112, 0.024), M("bezel_inner"), bevel=0.006, bevel_segments=2)
    unit_ys = (-0.194, -0.246, -0.298, -0.351)
    display_hws = (0.066, 0.056, 0.050, 0.054)
    for i, (uy, dhw) in enumerate(zip(unit_ys, display_hws)):
        avionics_unit(p, f"av{i}", uy, i, dhw)


def build_shell_glare_and_compass(p):
    # Curved glare shield with leather-grain dark finish.
    profile = [
        (-0.622, -0.150), (-0.622, -0.123), (-0.600, -0.113),
        (-0.575, -0.1085), (-0.548, -0.1085), (-0.525, -0.115),
        (-0.513, -0.126), (-0.512, -0.136), (-0.522, -0.146),
    ]
    xs = [-0.272, -0.264, -0.20, -0.08, 0.10, 0.28, 0.46, 0.64, 0.722, 0.730]
    rings = []
    for x in xs:
        u = (x - CABIN_CX) / (PANEL_HW + 0.002)
        arch = 0.0055 * (1.0 - min(1.0, abs(u)) ** 2)
        if x in (xs[0], xs[-1]):
            arch *= 0.87
        ring = [(x, y + arch, z) for (z, y) in profile]
        rings.append(ring)
    p.loft("glare_shield", rings, M("leather_black"), closed_ring=True,
           caps=True, smooth=True, closed_volume=True)
    # Rounded front lip strip.
    p.sweep_tube("glare_lip",
                 [(-0.268, -0.123, -0.514), (-0.10, -0.130, -0.514),
                  (0.10, -0.130, -0.514), (0.30, -0.130, -0.514),
                  (0.55, -0.130, -0.514), (0.728, -0.123, -0.514)],
                 [(0.006, 0.005)] * 6, M("plastic_satin"), sides=12,
                 ref=(0.0, 0.0, 1.0))
    # Defrost vents on the upper surface.
    for vx in (0.105, 0.355, 0.575):
        p.box(f"vent_base_{vx}", (vx, -0.1045, -0.572),
              (0.048, 0.0035, 0.0125), M("plastic_black"), bevel=0.003,
              bevel_segments=2)
        for k in range(5):
            p.box(f"vent_slat_{vx}_{k}",
                  (vx - 0.034 + k * 0.017, -0.1015, -0.572),
                  (0.0050, 0.0012, 0.0100), M("dark_metal"), bevel=0.001,
                  bevel_segments=1)
    # Magnetic compass on the glare shield centreline.
    cx, cy, cz = CABIN_CX, -0.080, -0.552
    p.box("compass_plinth", (cx, -0.105, -0.550), (0.039, 0.008, 0.032),
          M("plastic_black"), bevel=0.007, bevel_segments=3)
    p.box("compass_housing", (cx, cy, cz), (0.029, 0.022, 0.025),
          M("plastic_black"), bevel=0.012, bevel_segments=4)
    # Front-facing circular dial/lens bezel on +Z side.
    p.ring("compass_bezel", (cx, cy, cz + 0.022), (0, 0, 1),
           0.0180, 0.0242, 0.0, 0.0060, M("chrome_dull"), sides=40, chamfer=0.0015)
    p.cylinder("compass_lens_rim", (cx, cy, cz + 0.021), (cx, cy, cz + 0.0268),
               0.0192, M("bezel_inner"), sides=40)
    p.cylinder("compass_card", (cx, cy, cz + 0.0258), (cx, cy, cz + 0.0272),
               0.0184, M("compass_face"), sides=40)
    # Compass card ticks and cardinal letters.
    gauge_tick(p, "compass_tick_n", cx, cy, cz + 0.0272, 0.00035, 0.0,
               0.0115, 0.0178, 0.0012, M("gauge_red"))
    for i in range(1, 8):
        a = i * math.pi / 4.0
        gauge_tick(p, f"compass_tick_{i}", cx, cy, cz + 0.0272, 0.00035, a,
                   0.0135, 0.0178, 0.0008,
                   M("dial_black"))
    p.poly_z("compass_lubber", cx, cy, cz + 0.0275, 0.0005,
             [(-0.0012, 0.0152), (0.0012, 0.0152), (0.0, 0.0128)],
             M("gauge_red"))
    p.text("compass_n", "N", 0.0042, (cx, cy + 0.0072, cz + 0.0275),
           M("dial_black"), extrude=0.00025, resolution=1)
    p.text("compass_e", "E", 0.0038, (cx + 0.0082, cy, cz + 0.0275),
           M("dial_black"), extrude=0.00025, resolution=1)
    p.text("compass_s", "S", 0.0038, (cx, cy - 0.0072, cz + 0.0275),
           M("dial_black"), extrude=0.00025, resolution=1)
    p.text("compass_w", "W", 0.0038, (cx - 0.0082, cy, cz + 0.0275),
           M("dial_black"), extrude=0.00025, resolution=1)
    # Compass adjustment screws and mounting ears.
    for side in (-1.0, 1.0):
        p.cylinder(f"compass_screw_{side}",
                   (cx + side * 0.028, cy, cz + 0.004),
                   (cx + side * 0.034, cy, cz + 0.004), 0.0048, M("chrome_dull"),
                   sides=16)


def build_shell_panel(p):
    center_y = 0.5 * (PANEL_TOP + PANEL_BOTTOM)
    half_y = 0.5 * (PANEL_TOP - PANEL_BOTTOM)
    p.box("panel_slab", (CABIN_CX, center_y, PANEL_Z - 0.020),
          (PANEL_HW, half_y, 0.020), M("panel_dark"), bevel=0.008,
          bevel_segments=3)
    # Panel mounting screws.
    for sx in (-0.255, 0.715):
        for sy in (-0.17, -0.47):
            p.cylinder("panel_screw", (sx, sy, PANEL_Z - 0.001),
                       (sx, sy, PANEL_Z + 0.0035), 0.0078, M("chrome_dull"), sides=20)
            p.box("panel_screw_slot", (sx, sy, PANEL_Z + 0.0038),
                  (0.0052, 0.0012, 0.0008), M("dark_metal"), bevel=0.0,
                  rot=Matrix.Rotation(0.6, 3, "Z"))

    # Six-pack + tachometer + VOR + copilot static gauges.
    build_asi_gauge(p, GAUGE_COLS[0], GAUGE_ROW_TOP, "asi")
    build_attitude_gauge(p, GAUGE_COLS[1], GAUGE_ROW_TOP, "att")
    build_altimeter_gauge(p, GAUGE_COLS[2], GAUGE_ROW_TOP, "alt")
    build_turn_gauge_base(p, GAUGE_COLS[0], GAUGE_ROW_BOTTOM, "turn")
    build_heading_gauge_base(p, GAUGE_COLS[1], GAUGE_ROW_BOTTOM, "hdg")
    build_vsi_gauge(p, GAUGE_COLS[2], GAUGE_ROW_BOTTOM, "vsi")
    build_tach_gauge(p, TACH_POS[0], TACH_POS[1], "tach")
    build_vor_gauge(p, VOR_POS[0], VOR_POS[1], "vor")
    # Copilot static altimeter/VSI.
    build_altimeter_gauge(p, COPILOT_GAUGE_L[0], COPILOT_GAUGE_L[1], "calt",
                          static_hundreds=0.55)
    build_vsi_gauge(p, COPILOT_GAUGE_R[0], COPILOT_GAUGE_R[1], "cvsi",
                    static_angle=-0.5 * math.pi)

    # Avionics stack.
    build_radio_stack(p)

    # Copilot glovebox above the right yoke.
    p.box("glovebox_frame", (0.57, -0.21, PANEL_Z + 0.004),
          (0.103, 0.057, 0.010), M("panel_dark"), bevel=0.006, bevel_segments=2)
    p.box("glovebox_door", (0.57, -0.21, PANEL_Z + 0.0145),
          (0.096, 0.050, 0.0045), M("panel_light"), bevel=0.005, bevel_segments=2)
    p.box("glovebox_handle", (0.57, -0.235, PANEL_Z + 0.021),
          (0.019, 0.0065, 0.0040), M("steel"), bevel=0.003, bevel_segments=2)

    # Lower-left switch sub-panel.
    p.box("switch_plate", (-0.055, -0.463, PANEL_Z + 0.0035),
          (0.205, 0.037, 0.0035), M("panel_dark"), bevel=0.005, bevel_segments=2)
    # Master rocker (red) with dark guard bezel.
    sw_z = PANEL_Z + 0.007
    p.box("master_bezel", (-0.22, -0.465, sw_z + 0.002),
          (0.023, 0.017, 0.004), M("bezel_inner"), bevel=0.003, bevel_segments=2)
    p.box("master_rocker", (-0.22, -0.465, sw_z + 0.007),
          (0.017, 0.0115, 0.006), M("button_red"), bevel=0.003, bevel_segments=2,
          rot=Matrix.Rotation(-0.22, 3, "X"))
    p.text("master_lbl", "MASTER", 0.0040, (-0.22, -0.436, sw_z + 0.0025),
           M("marking_dim"), extrude=0.0003, resolution=1)
    # Ignition key cylinder.
    ix = -0.15
    p.cylinder("ignition_cyl", (ix, -0.465, PANEL_Z + 0.004),
               (ix, -0.465, PANEL_Z + 0.026), 0.0120, M("steel"), sides=28)
    p.ring("ignition_ring", (ix, -0.465, PANEL_Z + 0.0255), (0, 0, 1),
           0.0105, 0.0140, 0.0, 0.0030, M("chrome"), sides=32, chamfer=0.0008)
    p.cylinder("ignition_face", (ix, -0.465, PANEL_Z + 0.025),
               (ix, -0.465, PANEL_Z + 0.0270), 0.0095, M("chrome_dull"), sides=24)
    p.box("ignition_key", (ix, -0.465, PANEL_Z + 0.0305),
          (0.0040, 0.0105, 0.0035), M("plastic_black"), bevel=0.002,
          bevel_segments=2, rot=Matrix.Rotation(0.5, 3, "Z"))
    p.text("ignition_lbl", "IGNITION", 0.0038, (ix, -0.436, sw_z + 0.0025),
           M("marking_dim"), extrude=0.0003, resolution=1)
    # White rocker switches.
    for k, rx in enumerate((-0.06, 0.02, 0.10)):
        p.box(f"rocker_bezel{k}", (rx, -0.465, sw_z + 0.002),
              (0.018, 0.015, 0.004), M("bezel_inner"), bevel=0.0025,
              bevel_segments=2)
        p.box(f"rocker{k}", (rx, -0.465, sw_z + 0.007),
              (0.0125, 0.0100, 0.0055), M("button_white"), bevel=0.0025,
              bevel_segments=2,
              rot=Matrix.Rotation(0.18 if k != 1 else -0.18, 3, "X"))
        p.box(f"rocker_lbl{k}", (rx, -0.436, sw_z + 0.003),
              (0.010, 0.0012, 0.0004), M("marking_dim"), bevel=0.0)
    # Circuit breakers row along the bottom edge.
    for k in range(7):
        bx = -0.235 + k * 0.034
        p.cylinder(f"breaker{k}", (bx, -0.490, PANEL_Z + 0.000),
                   (bx, -0.490, PANEL_Z + 0.009), 0.0058, M("bezel_metal"), sides=18)
        p.cylinder(f"breaker_cap{k}", (bx, -0.490, PANEL_Z + 0.009),
                   (bx, -0.490, PANEL_Z + 0.013), 0.0040, M("marking_white"), sides=16)

    # Throttle and mixture mounting bezels on the panel.
    for (px, py), name in ((THROTTLE_XY, "throttle"), (MIXTURE_XY, "mixture")):
        p.ring(f"{name}_bezel", (px, py, PANEL_Z), (0, 0, 1),
               0.0100, 0.0235, 0.0, 0.0085, M("bezel_metal"), sides=44, chamfer=0.0025)
        p.ring(f"{name}_trim", (px, py, PANEL_Z), (0, 0, 1),
               0.0125, 0.0150, 0.0080, 0.0095, M("chrome_dull"), sides=40, chamfer=0.0004)
        p.cylinder(f"{name}_hole", (px, py, PANEL_Z - 0.001),
                   (px, py, PANEL_Z + 0.0015), 0.0110, M("dark_metal"), sides=24)
        p.text(f"{name}_lbl", name.upper(), 0.0040, (px, py + 0.030, PANEL_Z + 0.0015),
               M("marking_dim"), extrude=0.0003, resolution=1)
    # Flap selector slot and notches.
    fx, fy = FLAP_XY
    p.box("flap_slot_plate", (fx, fy, PANEL_Z + 0.004),
          (0.020, 0.048, 0.0045), M("panel_light"), bevel=0.005, bevel_segments=2)
    p.box("flap_slot", (fx, fy, PANEL_Z + 0.0080),
          (0.0065, 0.040, 0.0022), M("rubber_black"), bevel=0.002, bevel_segments=2)
    for i in range(4):
        ny = fy + 0.036 - i * 0.024
        p.box(f"flap_notch{i}", (fx - 0.0135, ny, PANEL_Z + 0.0095),
              (0.0060, 0.0016, 0.0012), M("steel"), bevel=0.0006)
        p.text(f"flap_num{i}", str(i * 10), 0.0036,
               (fx + 0.016, ny, PANEL_Z + 0.0100), M("marking_dim"),
               extrude=0.0003, resolution=1)
    p.text("flap_lbl", "FLAPS", 0.0040, (fx, fy + 0.062, PANEL_Z + 0.0015),
           M("marking_dim"), extrude=0.0003, resolution=1)


def build_shell_cabin(p):
    # Floor slab, carpet mats, and forward firewall/floor front (tucked inside curved exterior belly).
    p.box("floor", (CABIN_CX, FLOOR_Y - 0.015, 0.10),
          (CABIN_HW - 0.085, 0.015, 0.68), M("carpet"), bevel=0.008, bevel_segments=2)
    p.box("floor_front", (CABIN_CX, -0.68, -0.605),
          (CABIN_HW - 0.085, 0.16, 0.010), M("carpet"), bevel=0.006, bevel_segments=2)
    for sx in (0.0, 0.52):
        p.box(f"mat_{sx}", (sx, FLOOR_Y + 0.006, 0.12),
              (0.185, 0.006, 0.25), M("floor_mat"), bevel=0.008, bevel_segments=2)
    # Centre tunnel / pedestal.
    p.box("pedestal_body", (0.27, -0.66, -0.48),
          (0.062, 0.125, 0.105), M("panel_dark"), bevel=0.022, bevel_segments=3)
    p.box("pedestal_bay", (0.19, -0.73, -0.48),
          (0.021, 0.050, 0.102), M("panel_dark"), bevel=0.010, bevel_segments=2)
    p.box("pedestal_armrest", (0.27, -0.524, -0.47),
          (0.070, 0.018, 0.125), M("leather_black"), bevel=0.014, bevel_segments=3)
    p.box("pedestal_top_plate", (0.27, -0.548, -0.455),
          (0.056, 0.010, 0.070), M("panel_light"), bevel=0.008, bevel_segments=2)
    # Static axle stub for the trim wheel on the pedestal flank.
    p.cylinder("trim_axle", (0.204, TRIM_CENTER[1], TRIM_CENTER[2]),
               (0.214, TRIM_CENTER[1], TRIM_CENTER[2]), 0.0100, M("steel"), sides=18)
    p.box("trim_slot_plate", (0.1905, TRIM_CENTER[1] - 0.055, -0.48),
          (0.004, 0.030, 0.070), M("panel_light"), bevel=0.003, bevel_segments=2)
    # Front cup holder / pen tray detail on pedestal top.
    p.ring("pedestal_cup", (0.245, -0.545, -0.425), (0, 1, 0),
           0.018, 0.025, 0.0, 0.014, M("bezel_inner"), sides=32, chamfer=0.002)

    # Sidewalls, armrests, door trims, sills, pillars, and roof rails.
    for wall_x, inward in ((SIDE_WALL_L, 1.0), (SIDE_WALL_R, -1.0)):
        tag = "L" if inward > 0 else "R"
        p.box(f"wall_{tag}", (wall_x + inward * 0.045, -0.54, 0.11),
              (0.006, 0.18, 0.62), M("wall_vinyl"), bevel=0.004, bevel_segments=2)
        p.box(f"kick_{tag}", (wall_x + inward * 0.085, -0.73, 0.11),
              (0.005, 0.045, 0.58), M("floor_mat"), bevel=0.004, bevel_segments=2)
        p.box(f"door_card_{tag}", (wall_x + inward * 0.050, -0.55, 0.16),
              (0.006, 0.155, 0.46), M("wall_vinyl"), bevel=0.008, bevel_segments=2)
        # Lower door upholstery insert with stitching line.
        p.box(f"door_insert_{tag}", (wall_x + inward * 0.055, -0.55, 0.12),
              (0.005, 0.130, 0.38), M("leather_seat"), bevel=0.008, bevel_segments=2)
        for zline in (-0.11, 0.35):
            p.box(f"door_seam_{tag}_{zline}", (wall_x + inward * 0.060, -0.55, zline),
                  (0.0018, 0.125, 0.0035), M("seat_trim"), bevel=0.001,
                  bevel_segments=1)
        # Armrest assembly.
        p.box(f"armrest_base_{tag}", (wall_x + inward * 0.062, -0.475, 0.10),
              (0.018, 0.020, 0.27), M("plastic_black"), bevel=0.008,
              bevel_segments=2)
        p.box(f"armrest_pad_{tag}", (wall_x + inward * 0.070, -0.447, 0.10),
              (0.028, 0.022, 0.285), M("leather_seat"), bevel=0.014,
              bevel_segments=3)
        p.box(f"armrest_piping_{tag}", (wall_x + inward * 0.076, -0.447, 0.10),
              (0.0022, 0.004, 0.250), M("seat_trim"), bevel=0.0015,
              bevel_segments=1)
        # Door pull handle under the front of the armrest.
        p.cylinder(f"pull_handle_{tag}",
                   (wall_x + inward * 0.040, -0.492, -0.095),
                   (wall_x + inward * 0.040, -0.492, 0.015),
                   0.0055, M("chrome_dull"), sides=16)
        for zz in (-0.095, 0.015):
            p.cylinder(f"pull_post_{tag}_{zz}",
                       (wall_x + inward * 0.025, -0.492, zz),
                       (wall_x + inward * 0.040, -0.492, zz),
                       0.0048, M("chrome_dull"), sides=14)
        # Map pocket low on the door.
        p.box(f"map_pocket_{tag}", (wall_x + inward * 0.075, -0.660, -0.275),
              (0.008, 0.060, 0.135), M("seat_trim"), bevel=0.010, bevel_segments=2)
        p.sweep_tube(f"pocket_lip_{tag}",
                     [(wall_x + inward * 0.080, -0.600, -0.405),
                      (wall_x + inward * 0.082, -0.598, -0.275),
                      (wall_x + inward * 0.080, -0.600, -0.145)],
                     [(0.006, 0.007)] * 3, M("leather_seat"), sides=12,
                     ref=(1.0, 0.0, 0.0))
        # Speaker grille on the lower rear door.
        p.ring(f"speaker_ring_{tag}", (wall_x + inward * 0.018, -0.66, 0.49),
               (inward, 0, 0), 0.038, 0.048, 0.0, 0.010, M("chrome_dull"),
               sides=40, chamfer=0.0015)
        p.cylinder(f"speaker_grille_{tag}", (wall_x + inward * 0.019, -0.66, 0.49),
                   (wall_x + inward * 0.027, -0.66, 0.49), 0.039, M("dark_metal"),
                   sides=40)
        for k in range(3):
            p.box(f"speaker_bar_{tag}_{k}",
                  (wall_x + inward * 0.029, -0.66 + (k - 1) * 0.018, 0.49),
                  (0.002, 0.004, 0.032), M("bezel_inner"), bevel=0.0008)
        # Window crank handle.
        base = Vector((wall_x + inward * 0.018, -0.555, -0.39))
        tip = Vector((wall_x + inward * 0.044, -0.510, -0.315))
        p.cylinder(f"crank_base_{tag}", tuple(base),
                   tuple(base + Vector((inward * 0.012, 0, 0))), 0.013,
                   M("chrome_dull"), sides=18)
        beam_between(p, f"crank_arm_{tag}", base + Vector((inward * 0.010, 0, 0)),
                     tip, 0.015, 0.011, M("chrome_dull"), bevel=0.004)
        p.cylinder(f"crank_knob_{tag}", tuple(tip),
                   tuple(tip + Vector((inward * 0.018, 0, 0))), 0.0070,
                   M("plastic_black"), sides=18)
        # Window sill cap.
        p.box(f"sill_{tag}", (wall_x + inward * 0.030, -0.345, 0.11),
              (0.030, 0.018, 0.71), M("plastic_black"), bevel=0.014,
              bevel_segments=3)
        p.box(f"sill_trim_{tag}", (wall_x + inward * 0.004, -0.326, 0.11),
              (0.010, 0.004, 0.70), M("leather_seat"), bevel=0.003,
              bevel_segments=2)
        # Roof side rail and B-pillar.
        p.box(f"roof_rail_{tag}", (wall_x, ROOF_Y + 0.008, 0.11),
              (0.030, 0.022, 0.71), M("wall_vinyl"), bevel=0.010, bevel_segments=2)
        p.box(f"b_pillar_{tag}", (wall_x, -0.03, 0.625),
              (0.025, 0.31, 0.040), M("wall_vinyl"), bevel=0.010, bevel_segments=2)
        # Small coat hook on the B-pillar.
        p.box(f"coat_hook_{tag}", (wall_x + inward * 0.030, -0.02, 0.625),
              (0.012, 0.012, 0.010), M("chrome_dull"), bevel=0.004, bevel_segments=2)

    # Curved headliner roof shell.
    xs = [CABIN_CX - CABIN_HW + i * (2.0 * CABIN_HW / 16.0) for i in range(17)]
    zs = [-0.22, -0.08, 0.12, 0.34, 0.56, 0.72, 0.82]
    rings = []
    for z in zs:
        bottom = []
        top = []
        for x in xs:
            u = (x - CABIN_CX) / CABIN_HW
            yb = ROOF_Y + 0.008 * (1.0 - u * u)
            bottom.append((x, yb, z))
            top.append((x, yb + 0.038, z))
        rings.append(bottom + list(reversed(top)))
    p.loft("headliner", rings, M("headliner"), closed_ring=True, caps=True,
           smooth=True, closed_volume=True)
    # Front windshield top frame / visor edge.
    p.box("windshield_header", (CABIN_CX, ROOF_Y + 0.002, -0.215),
          (CABIN_HW, 0.022, 0.032), M("wall_vinyl"), bevel=0.012, bevel_segments=2)
    # Dome light and overhead vents.
    p.cylinder("dome_bezel", (CABIN_CX, ROOF_Y + 0.005, 0.23),
               (CABIN_CX, ROOF_Y - 0.004, 0.23), 0.045, M("chrome_dull"), sides=40)
    p.sphere("dome_lens", (CABIN_CX, ROOF_Y + 0.001, 0.23), 0.038, M("knob_white"),
             scale=(1.0, 0.28, 0.72), segs=24, rings=10)
    for vx in (CABIN_CX - 0.25, CABIN_CX + 0.25):
        p.cylinder("overhead_vent", (vx, ROOF_Y + 0.006, 0.05),
                   (vx, ROOF_Y - 0.006, 0.05), 0.030, M("bezel_inner"), sides=32)
        p.ring("overhead_vent_ring", (vx, ROOF_Y + 0.002, 0.05), (0, 1, 0),
               0.022, 0.030, 0.0, 0.006, M("chrome_dull"), sides=32, chamfer=0.0012)
    # Sun visors stowed against the header.
    for side in (-1.0, 1.0):
        p.box(f"sun_visor_{side}", (CABIN_CX + side * 0.27, ROOF_Y - 0.010, -0.10),
              (0.16, 0.006, 0.10), M("carpet"), bevel=0.006, bevel_segments=2)

    # Rear bulkhead and parcel shelf (tucked inside tapering rear fuselage).
    p.box("rear_bulkhead", (CABIN_CX, -0.29, 0.825),
          (CABIN_HW - 0.10, 0.50, 0.024), M("wall_vinyl"), bevel=0.010, bevel_segments=2)
    p.box("parcel_shelf", (CABIN_CX, -0.18, 0.720),
          (CABIN_HW - 0.09, 0.010, 0.080), M("carpet"), bevel=0.008, bevel_segments=2)
    p.box("parcel_shelf_lip", (CABIN_CX, -0.192, 0.640),
          (CABIN_HW - 0.09, 0.014, 0.010), M("seat_trim"), bevel=0.005,
          bevel_segments=2)

    # Windshield A-pillars.
    for x in (SIDE_WALL_L + 0.01, SIDE_WALL_R - 0.01):
        p.sweep_tube(f"A_pillar_{x}",
                     [(x, PANEL_TOP + 0.005, -0.600),
                      (x, 0.00, -0.463),
                      (x, 0.14, -0.342),
                      (x, ROOF_Y - 0.010, -0.225)],
                     [(0.024, 0.032), (0.023, 0.031), (0.023, 0.031), (0.026, 0.032)],
                     M("wall_vinyl"), sides=18, ref=(1.0, 0.0, 0.0))

    # Pilot and copilot seats.
    for idx, seat_x in enumerate((0.0, 0.52)):
        build_seat(p, idx, seat_x)


def build_seat(p, idx, seat_x):
    tag = f"seat{idx}"
    # Seat base, rails, and adjustment lever.
    p.box(f"{tag}_base", (seat_x, -0.805, 0.18),
          (0.128, 0.055, 0.150), M("dark_metal"), bevel=0.012, bevel_segments=2)
    for sx in (-0.10, 0.10):
        p.box(f"{tag}_rail_{sx}", (seat_x + sx, -0.853, 0.18),
              (0.012, 0.010, 0.22), M("chrome_dull"), bevel=0.003, bevel_segments=2)
    p.box(f"{tag}_frame", (seat_x, -0.690, 0.18),
          (0.158, 0.055, 0.165), M("dark_metal"), bevel=0.018, bevel_segments=2)
    beam_between(p, f"{tag}_adjust_lever",
                 (seat_x + 0.145, -0.825, 0.03),
                 (seat_x + 0.185, -0.825, 0.07),
                 0.014, 0.018, M("chrome_dull"), bevel=0.004)

    # Contoured seat cushion with side bolsters and centre insert.
    p.box(f"{tag}_cushion", (seat_x, -0.588, 0.19),
          (0.178, 0.052, 0.190), M("leather_seat"), bevel=0.038,
          bevel_segments=4)
    p.box(f"{tag}_cushion_insert", (seat_x, -0.545, 0.185),
          (0.135, 0.018, 0.150), M("leather_seat_light"), bevel=0.016,
          bevel_segments=3)
    for side in (-1.0, 1.0):
        p.box(f"{tag}_cushion_bolster_{side}",
              (seat_x + side * 0.152, -0.565, 0.185),
              (0.042, 0.056, 0.176), M("leather_seat_light"), bevel=0.028,
              bevel_segments=3)
    p.box(f"{tag}_cushion_front", (seat_x, -0.570, 0.012),
          (0.162, 0.056, 0.030), M("leather_seat"), bevel=0.024,
          bevel_segments=3)
    # Front logo / piping seam along the cushion.
    p.box(f"{tag}_cushion_piping", (seat_x, -0.526, 0.185),
          (0.004, 0.003, 0.155), M("seat_trim"), bevel=0.0015, bevel_segments=1)

    # Backrest frame along the reclined seat-back axis.
    back_origin = Vector((seat_x, -0.30, 0.38))
    rot = Matrix.Rotation(0.12, 3, "X")

    def local(x, y, z):
        return tuple(back_origin + rot @ Vector((x, y, z)))

    def transform_ring(pts_local):
        return [tuple(back_origin + rot @ Vector(q)) for q in pts_local]

    ys = [-0.250, -0.190, -0.080, 0.050, 0.170, 0.245, 0.275]
    widths = [0.152, 0.168, 0.182, 0.180, 0.166, 0.146, 0.110]
    depths = [0.040, 0.050, 0.058, 0.057, 0.050, 0.040, 0.028]
    rings = []
    for y, w, d in zip(ys, widths, depths):
        ring_local = []
        for i in range(24):
            th = 2.0 * math.pi * i / 24.0
            c, s = math.cos(th), math.sin(th)
            px = w * math.copysign(abs(c) ** (2.0 / 2.7), c)
            pz = d * math.copysign(abs(s) ** (2.0 / 2.7), s) - 0.010
            ring_local.append((px, y, pz))
        rings.append(transform_ring(ring_local))
    p.loft(f"{tag}_backrest", rings, M("leather_seat"), closed_ring=True,
           caps=True, smooth=True, closed_volume=True)
    # Backrest centre insert and side bolsters (pilot-facing side is local -Z).
    p.box(f"{tag}_back_insert", local(0.0, 0.01, -0.062),
          (0.118, 0.185, 0.013), M("leather_seat_light"), bevel=0.014,
          bevel_segments=3, rot=rot)
    for side in (-1.0, 1.0):
        p.box(f"{tag}_back_bolster_{side}", local(side * 0.155, -0.005, -0.026),
              (0.038, 0.205, 0.036), M("leather_seat_light"), bevel=0.030,
              bevel_segments=3, rot=rot)
    p.sweep_tube(f"{tag}_back_piping",
                 [local(0.0, -0.22, -0.068), local(0.0, -0.08, -0.075),
                  local(0.0, 0.08, -0.075), local(0.0, 0.23, -0.060)],
                 [(0.0035, 0.0035)] * 4, M("seat_trim"), sides=10,
                 ref=(1.0, 0.0, 0.0))

    # Headrest on chrome posts.
    p.box(f"{tag}_headrest", local(0.0, 0.365, -0.004),
          (0.095, 0.075, 0.042), M("leather_seat"), bevel=0.030,
          bevel_segments=4, rot=rot)
    for side in (-1.0, 1.0):
        p.cylinder(f"{tag}_head_post_{side}",
                   local(side * 0.052, 0.255, -0.014),
                   local(side * 0.052, 0.365, -0.014),
                   0.0068, M("chrome"), sides=16)
    # Recline hinge knobs on both sides of the seat back.
    for side in (-1.0, 1.0):
        p.cylinder(f"{tag}_recline_hinge_{side}",
                   local(side * 0.170, -0.235, 0.0),
                   local(side * 0.192, -0.235, 0.0),
                   0.022, M("plastic_black"), sides=24)
        p.cylinder(f"{tag}_recline_cap_{side}",
                   local(side * 0.192, -0.235, 0.0),
                   local(side * 0.195, -0.235, 0.0),
                   0.012, M("chrome"), sides=18)
    # Seat belt receptacle and lap strap stubs (simple sculpted straps).
    p.box(f"{tag}_belt_buckle", (seat_x + 0.185, -0.560, 0.18),
          (0.013, 0.030, 0.020), M("dark_metal"), bevel=0.005, bevel_segments=2)
    p.box(f"{tag}_belt_stub", (seat_x + 0.168, -0.560, 0.215),
          (0.0025, 0.024, 0.055), M("plastic_black"), bevel=0.0015,
          bevel_segments=1)


def build_cockpit_shell():
    p = Part("cockpit-shell")
    build_shell_cabin(p)
    build_shell_glare_and_compass(p)
    build_shell_panel(p)
    return p


# ---------------------------------------------------------------------------
# Exterior: Cessna 172S Skyhawk airframe
# ---------------------------------------------------------------------------
EXTERIOR_COWL_STATIONS = [
    # (z, half_width, top, bottom, superellipse exponent)
    (-1.95, 0.205, -0.195, -0.615, 2.15),
    (-1.91, 0.244, -0.188, -0.637, 2.20),
    (-1.82, 0.288, -0.181, -0.682, 2.28),
    (-1.65, 0.346, -0.172, -0.738, 2.38),
    (-1.40, 0.410, -0.163, -0.795, 2.47),
    (-1.10, 0.462, -0.155, -0.838, 2.55),
    (-0.85, 0.492, -0.150, -0.858, 2.60),
    (-0.68, 0.505, -0.148, -0.865, 2.62),
]

EXTERIOR_CABIN_STATIONS = [
    (-0.68, 0.505, -0.148, -0.865, 2.62),
    (-0.58, 0.512, -0.095, -0.870, 2.60),
    (-0.42, 0.520, 0.060, -0.875, 2.55),
    (-0.22, 0.525, 0.322, -0.878, 2.50),
    (0.05, 0.528, 0.334, -0.880, 2.50),
    (0.50, 0.528, 0.334, -0.880, 2.50),
    (0.86, 0.522, 0.330, -0.874, 2.55),
]

EXTERIOR_TAIL_STATIONS = [
    (0.86, 0.522, 0.330, -0.874, 2.55),
    (1.10, 0.510, 0.328, -0.850, 2.50),
    (1.50, 0.475, 0.318, -0.790, 2.42),
    (2.10, 0.400, 0.286, -0.675, 2.32),
    (2.80, 0.312, 0.248, -0.550, 2.22),
    (3.50, 0.232, 0.202, -0.405, 2.12),
    (4.20, 0.162, 0.152, -0.265, 2.04),
    (4.80, 0.112, 0.118, -0.135, 2.0),
    (5.20, 0.078, 0.098, -0.040, 2.0),
    (5.35, 0.020, 0.078, 0.018, 2.0),
]


def interp_polyline(points, z):
    if z <= points[0][0]:
        return points[0][1]
    if z >= points[-1][0]:
        return points[-1][1]
    for (z0, v0), (z1, v1) in zip(points, points[1:]):
        if z0 <= z <= z1:
            t = (z - z0) / (z1 - z0)
            return v0 + (v1 - v0) * t
    raise AssertionError


def extrude_yz_profile(part, label, profile_zy, cx, half_thick, mat, bevel=0.0):
    n = len(profile_zy)
    verts = []
    for x in (cx - half_thick, cx + half_thick):
        for (z, y) in profile_zy:
            verts.append((x, y, z))
    faces = []
    faces.append(tuple(reversed(range(n))))
    faces.append(tuple(range(n, 2 * n)))
    for i in range(n):
        i1 = (i + 1) % n
        faces.append((i, i1, n + i1, n + i))
    return part.add_mesh(label, verts, faces, mat, smooth=True, bevel=bevel,
                         bevel_segments=2, weighted=True, closed=True)


def ellipse_ring(part, label, cx, cy, z0, thickness, a_in, b_in,
                 a_out, b_out, mat, sides=28):
    verts = []
    for z in (z0, z0 + thickness):
        for (a, b, inset) in ((a_out, b_out, 0), (a_in, b_in, 0)):
            pass
    # per z: outer ring then inner ring
    for z in (z0, z0 + thickness):
        for (a, b) in ((a_out, b_out), (a_in, b_in)):
            for i in range(sides):
                th = 2.0 * math.pi * i / sides
                verts.append((cx + math.cos(th) * a, cy + math.sin(th) * b, z))
    faces = []
    # Layout: 0..sides-1 outer front, sides..2s-1 inner front,
    #         2s..3s-1 outer back, 3s..4s-1 inner back
    S = sides
    for i in range(S):
        i1 = (i + 1) % S
        # front ring (z0)
        faces.append((i, i1, S + i1, S + i))
        # back ring
        faces.append((2 * S + i, 3 * S + i, 3 * S + i1, 2 * S + i1))
        # outer wall and inner wall
        faces.append((i, 2 * S + i, 2 * S + i1, i1))
        faces.append((S + i, S + i1, 3 * S + i1, 3 * S + i))
    return part.add_mesh(label, verts, faces, mat, smooth=True, closed=True)


# ---------------------------------------------------------------------------
# Control surfaces
# ---------------------------------------------------------------------------
# The wing, tailplane and fin are lofted from one airfoil loop each. A control
# surface is the part of that loop aft of its hinge (``*_HINGE``, the share of
# the chord ahead of it) over its span; the fixed surface keeps the part ahead
# of the hinge there. Each is exported as its own part around a point on its
# hinge line, with the hinge line's direction as the manifest's ``axis``:
# flaps, ailerons and elevators point it right (+X), so a positive turn about
# it moves the trailing edge down; the rudder points it up (+Y), so a positive
# turn moves the trailing edge right. Spans are metres from the centreline
# (the fin's, heights), between stations where the planform is straight, so
# each hinge line is too.
WING_ALPHA = math.radians(1.5)
WING_DIHEDRAL = math.radians(1.73)
WING_Y = 0.36
WING_LE_Z = -0.45
WING_LOOP = naca4_loop(16, 0.02, 0.4, 0.12)
STAB_LOOP = naca4_loop(14, 0.0, 0.4, 0.10)
FIN_LOOP = naca4_loop(14, 0.0, 0.4, 0.10)
FLAP_HINGE = 0.74
FLAP_STATIONS = (0.55, 0.90, 1.60, 2.40, 2.70)
AILERON_HINGE = 0.74
AILERON_STATIONS = (2.75, 3.20, 4.00, 4.50)
ELEVATOR_HINGE = 0.70
ELEVATOR_STATIONS = (0.10, 0.45, 0.90, 1.30, 1.60)
RUDDER_HINGE = 0.68
RUDDER_STATIONS = (0.18, 0.34, 0.54, 0.78, 1.02, 1.24, 1.38)


def wing_chord(d):
    if d <= 4.55:
        return 1.48 + (1.24 - 1.48) * (d / 4.55)
    t = (d - 4.55) / (5.50 - 4.55)
    return 1.24 * (1.0 - 0.62 * smoothstep(t))


def wing_point(side, d, u, v):
    """A point of the wing's section ``d`` metres out on ``side`` (-1 left)."""
    c = wing_chord(d)
    un, vn = u * c, v * c
    dy = -un * math.sin(WING_ALPHA) + vn * math.cos(WING_ALPHA)
    dz = un * math.cos(WING_ALPHA) + vn * math.sin(WING_ALPHA)
    x = CABIN_CX + side * d - side * dy * math.sin(WING_DIHEDRAL)
    y = WING_Y + math.tan(WING_DIHEDRAL) * d + dy * math.cos(WING_DIHEDRAL)
    return (x, y, WING_LE_Z + dz)


def stab_chord(d):
    if d <= 1.62:
        return 0.78 - 0.16 * (d / 1.62)
    t = (d - 1.62) / 0.23
    return 0.62 * (1.0 - 0.28 * smoothstep(t))


def stab_point(side, d, u, v):
    c = stab_chord(d)
    return (CABIN_CX + side * d, 0.11 + v * c, 4.20 + u * c)


def fin_point(_side, y, u, v):
    t = max(0.0, min(1.0, (y - 0.08) / 1.40))
    le = 4.10 + 0.68 * t
    te = 4.95 + 0.07 * t
    if y > 1.45:
        cap_t = (y - 1.45) / 0.05
        te -= 0.035 * cap_t
        le += 0.020 * cap_t
    c = max(te - le, 0.08)
    return (CABIN_CX + v * c, y, le + u * c)


def clip_loop(loop, c, ahead):
    """The closed section ``loop`` cut at chord share ``c``: the part ahead of
    it, or the part aft. Every station's cut has the same points."""
    keep = (lambda q: q[0] <= c) if ahead else (lambda q: q[0] >= c)
    out = []
    for i, a in enumerate(loop):
        b = loop[(i + 1) % len(loop)]
        if keep(a):
            out.append(a)
        if keep(a) != keep(b):
            t = (c - a[0]) / (b[0] - a[0])
            out.append((c, a[1] + t * (b[1] - a[1])))
    return out


def section_rings(point, side, stations, loop):
    return [[point(side, s, u, v) for (u, v) in loop] for s in stations]


def hinge_line(point, side, stations, loop, c):
    """A point on the hinge line at the surface's inner end, mid-depth of the
    cut, and the line's direction (``+X`` or ``+Y`` leaning)."""
    cut = [v for (u, v) in clip_loop(loop, c, True) if abs(u - c) < 1e-9]
    v = sum(cut) / len(cut)
    a = Vector(point(side, stations[0], c, v))
    b = Vector(point(side, stations[-1], c, v))
    axis = (b - a).normalized()
    if abs(axis.x) >= abs(axis.y) and axis.x < 0.0:
        axis = -axis
    if abs(axis.y) > abs(axis.x) and axis.y < 0.0:
        axis = -axis
    return a, axis


def fin_mats(_k, _i, center):
    """The fin's and rudder's stripes: gold, then blue toward the top."""
    if center[1] > 1.38:
        return 1
    if center[1] > 1.24:
        return 2
    return 0


FIN_MATS = lambda: [M("paint_white"), M("paint_blue"), M("paint_gold")]

# Each surface: mesh name, section, side, stations, loop, hinge share.
SURFACES = {
    "flap-l": (wing_point, -1.0, FLAP_STATIONS, WING_LOOP, FLAP_HINGE),
    "flap-r": (wing_point, 1.0, FLAP_STATIONS, WING_LOOP, FLAP_HINGE),
    "aileron-l": (wing_point, -1.0, AILERON_STATIONS, WING_LOOP, AILERON_HINGE),
    "aileron-r": (wing_point, 1.0, AILERON_STATIONS, WING_LOOP, AILERON_HINGE),
    "elevator-l": (stab_point, -1.0, ELEVATOR_STATIONS, STAB_LOOP, ELEVATOR_HINGE),
    "elevator-r": (stab_point, 1.0, ELEVATOR_STATIONS, STAB_LOOP, ELEVATOR_HINGE),
    "rudder": (fin_point, 1.0, RUDDER_STATIONS, FIN_LOOP, RUDDER_HINGE),
}


def surface_hinge(name):
    point, side, stations, loop, c = SURFACES[name]
    return hinge_line(point, side, stations, loop, c)


def build_surface(name):
    point, side, stations, loop, c = SURFACES[name]
    pivot, _axis = surface_hinge(name)
    p = Part(name, origin=tuple(pivot))
    rings = section_rings(point, side, stations, clip_loop(loop, c, False))
    if name == "rudder":
        p.loft("rudder", rings, FIN_MATS(), closed_ring=True, caps=True,
               smooth=True, face_mats_fn=fin_mats, closed_volume=True)
    else:
        p.loft(name.replace("-", "_"), rings, M("paint_white"), closed_ring=True,
               caps=True, smooth=True, closed_volume=True)
    return p


def build_exterior_wing(p):
    cx = CABIN_CX
    y_base = WING_Y
    le_z = WING_LE_Z
    dihedral = WING_DIHEDRAL
    chord_at = wing_chord
    # Each side: whole at the root and tip, and cut ahead of the flap and
    # aileron hinges between, where those surfaces fill the rest.
    ahead = clip_loop(WING_LOOP, FLAP_HINGE, True)
    for side in (-1.0, 1.0):
        for label, stations, loop in (
            ("root", (0.0, 0.40, 0.55), WING_LOOP),
            ("fixed", (0.55, 0.90, 1.60, 2.40, 2.70, 2.75, 3.20, 4.00, 4.50), ahead),
            ("tip", (4.50, 4.55, 4.90, 5.15, 5.35, 5.50), WING_LOOP),
        ):
            p.loft(f"wing_{label}_{side}", section_rings(wing_point, side, stations, loop),
                   M("paint_white"), closed_ring=True, caps=True, smooth=True,
                   closed_volume=True)

    # Wing root fairing blending into the roof.
    p.box("wing_root_fairing", (cx, 0.304, 0.22),
          (0.475, 0.030, 0.500), M("paint_white"), bevel=0.028, bevel_segments=4)

    # Wingtip nav lights' bases and tip caps; the lenses are parts of their
    # own (see NAV_LIGHTS).
    for side in (-1.0, 1.0):
        tip_x = cx + side * 5.50
        tip_y = y_base + math.tan(dihedral) * 5.50 + 0.015
        tip_z = le_z + 0.55 * chord_at(5.50)
        p.sphere(f"nav_base_{side}", (tip_x - side * 0.002, tip_y, tip_z - 0.10),
                 0.036, M("paint_white"), scale=(0.65, 0.82, 1.05),
                 segs=18, rings=10)

    # Streamlined wing struts and their fuselage/wing cuffs.
    for side in (-1.0, 1.0):
        root = Vector((cx + side * 0.495, -0.755, -0.15))
        top = Vector((cx + side * 2.70, 0.392, -0.05))
        line = top - root
        u = line.normalized()
        zdir = Vector((0.0, 0.0, 1.0))
        chord_dir = (zdir - u * zdir.dot(u)).normalized()
        thick_dir = u.cross(chord_dir).normalized()
        sloop = naca4_loop(12, 0.0, 0.4, 0.12)
        srings = []
        for t in (0.0, 0.20, 0.50, 0.80, 1.0):
            c = 0.13 * (0.90 + 0.10 * t)
            center = root + line * t
            ring = []
            for (su, sv) in sloop:
                ring.append(tuple(center + chord_dir * ((su - 0.5) * c)
                                  + thick_dir * (sv * c)))
            srings.append(ring)
        p.loft(f"strut_{side}", srings, M("paint_white"), closed_ring=True,
               caps=True, smooth=True, closed_volume=True)
        p.sphere(f"strut_cuff_low_{side}", tuple(root), 0.060, M("paint_white"),
                 scale=(0.65, 0.75, 1.35), segs=18, rings=10)
        p.sphere(f"strut_cuff_high_{side}", tuple(top), 0.052, M("paint_white"),
                 scale=(0.80, 0.55, 1.25), segs=18, rings=10)
        # Simple streamlined strut-to-wing attach fitting.
        p.box(f"strut_fitting_{side}",
              tuple(top + Vector((0.0, -0.015, 0.01))),
              (0.070, 0.025, 0.085), M("paint_white"), bevel=0.015,
              bevel_segments=2,
              rot=Matrix.Rotation(-side * 0.16, 3, "Y"))


def build_exterior_fuselage(p):
    cx = CABIN_CX
    # Sculpted rounded nose cowling.
    cowl_station_samples = list(EXTERIOR_COWL_STATIONS)
    loft_closed_body(p, "cowl", cowl_station_samples, cx, M("paint_white"),
                     n_around=64)
    # Sweeping accent stripes along cowl.
    cowl_yc = lambda z: interp_polyline([(-1.95, -0.340), (-0.68, -0.430)], z)
    add_body_stripe(p, "cowl_stripe_blue", EXTERIOR_COWL_STATIONS, cx,
                    -1.945, -0.685, cowl_yc, 0.046, M("paint_blue"),
                    offset=0.0035, samples=28)
    add_body_stripe(p, "cowl_stripe_gold", EXTERIOR_COWL_STATIONS, cx,
                    -1.930, -0.700, lambda z: cowl_yc(z) + 0.074, 0.010,
                    M("paint_gold"), offset=0.0035, samples=28)

    # Front cowl intakes and their rounded lips.
    for side in (-1.0, 1.0):
        ix = cx + side * 0.105
        iy = -0.505
        p.poly_z(f"intake_shadow_{side}", ix, iy, -1.961, 0.006,
                 [(math.cos(a) * 0.041, math.sin(a) * 0.025) for a in
                  [2 * math.pi * i / 24 for i in range(24)]], M("intake_dark"))
        ellipse_ring(p, f"intake_lip_{side}", ix, iy, -1.963, 0.007,
                     0.041, 0.025, 0.055, 0.038, M("bezel_metal"), sides=28)
        # Horizontal intake vane.
        p.box(f"intake_vane_{side}", (ix, iy - 0.008, -1.955),
              (0.034, 0.0025, 0.004), M("dark_metal"), bevel=0.001,
              bevel_segments=1)
    # Spinner back plate / cowl front bearing.
    p.cylinder("spinner_backplate", (cx, -0.405, -1.992), (cx, -0.405, -1.950),
               0.132, M("dark_metal"), sides=48)

    # Exhaust pipe under the right side of the cowl.
    p.sweep_tube("exhaust", [(cx + 0.13, -0.74, -1.30),
                             (cx + 0.13, -0.745, -1.08),
                             (cx + 0.125, -0.760, -0.92)],
                 [0.020, 0.021, 0.023], M("dark_metal"), sides=16,
                 caps=True, ref=(1.0, 0.0, 0.0))
    p.cylinder("exhaust_tip", (cx + 0.125, -0.760, -0.92),
               (cx + 0.120, -0.766, -0.84), 0.024, M("dark_metal"), sides=18)

    # Cabin outer shell with windshield and side-window openings.
    n_around = 64
    rings = []
    for (z, hw, top, bottom, n) in EXTERIOR_CABIN_STATIONS:
        rings.append(superellipse_ring(cx, hw, top, bottom, n, z, n_around))
    K = len(rings)
    M_ = n_around
    verts = [pt for ring in rings for pt in ring]
    faces = []
    for k in range(K - 1):
        for i in range(M_):
            i1 = (i + 1) % M_
            f = (k * M_ + i, k * M_ + i1, (k + 1) * M_ + i1, (k + 1) * M_ + i)
            c = face_center(verts, f)
            zc, yc, xc = c[2], c[1], c[0]
            # Windshield opening (front/top wedge between panel and header).
            if -0.602 < zc < -0.215 and yc > -0.150 and abs(xc - cx) < 0.485:
                continue
            # Side window openings (between beltline and roof rails).
            if -0.555 < zc < 0.625 and -0.338 < yc < 0.305 and abs(xc - cx) > 0.36:
                continue
            faces.append(f)
    p.add_mesh("cabin_shell", verts, faces, M("paint_white"), smooth=True,
               closed=False)

    # Cabin accent stripes over the lower door skin.
    cabin_yc = lambda z: interp_polyline(
        [(-0.68, -0.430), (0.05, -0.495), (0.62, -0.485), (0.86, -0.470)], z)
    stripe_stations = EXTERIOR_CABIN_STATIONS[:5] + [
        (0.62, 0.528, 0.334, -0.880, 2.50), EXTERIOR_CABIN_STATIONS[-1]]
    add_body_stripe(p, "cabin_stripe_blue", stripe_stations, cx,
                    -0.675, 0.855, cabin_yc, 0.046, M("paint_blue"),
                    offset=0.0035, samples=24)
    add_body_stripe(p, "cabin_stripe_gold", stripe_stations, cx,
                    -0.665, 0.845, lambda z: cabin_yc(z) + 0.072, 0.010,
                    M("paint_gold"), offset=0.0035, samples=24)

    # Exterior A-pillars, windshield header, roof rails, sills, and B-pillars.
    for side in (-1.0, 1.0):
        x = cx + side * 0.525
        p.sweep_tube(f"ext_A_pillar_{side}",
                     [(x, -0.140, -0.592),
                      (cx + side * 0.524, 0.020, -0.465),
                      (cx + side * 0.524, 0.175, -0.330),
                      (cx + side * 0.522, 0.330, -0.215)],
                     [(0.027, 0.036)] * 4, M("paint_white"), sides=18,
                     ref=(1.0, 0.0, 0.0))
        p.box(f"ext_roof_rail_{side}", (cx + side * 0.526, 0.315, 0.30),
              (0.018, 0.018, 0.545), M("paint_white"), bevel=0.009,
              bevel_segments=2)
        p.box(f"ext_sill_{side}", (cx + side * 0.526, -0.338, 0.11),
              (0.018, 0.018, 0.550), M("paint_white"), bevel=0.009,
              bevel_segments=2)
        p.box(f"ext_b_pillar_{side}", (cx + side * 0.528, -0.03, 0.625),
              (0.020, 0.315, 0.038), M("paint_white"), bevel=0.010,
              bevel_segments=2)
        # Door seam lines following the curved fuselage skin and handle.
        for seam_z in (-0.555, 0.605):
            seam_pts = []
            for sy in (-0.815, -0.74, -0.66, -0.58, -0.50, -0.43, -0.365):
                pt, nrm = body_surface_point(EXTERIOR_CABIN_STATIONS, cx, side,
                                             sy, seam_z, offset=0.0025)
                seam_pts.append(pt)
            p.sweep_tube(f"door_seam_{side}_{seam_z}", seam_pts,
                         [0.0032] * len(seam_pts), M("bezel_inner"), sides=8,
                         caps=True, ref=(1.0, 0.0, 0.0))
        handle_pt, _ = body_surface_point(EXTERIOR_CABIN_STATIONS, cx, side,
                                          -0.405, 0.02, offset=0.006)
        p.box(f"door_handle_base_{side}", handle_pt,
              (0.007, 0.026, 0.085), M("plastic_black"), bevel=0.006,
              bevel_segments=2)
        p.box(f"door_handle_{side}",
              (handle_pt[0] + side * 0.008, handle_pt[1] + 0.002, handle_pt[2]),
              (0.007, 0.017, 0.065), M("chrome_dull"), bevel=0.005,
              bevel_segments=2)
        # Exterior wing-strut root fairing.
        p.sphere(f"strut_root_fairing_{side}",
                 (cx + side * 0.510, -0.720, -0.15), 0.085, M("paint_white"),
                 scale=(0.40, 0.72, 1.25), segs=20, rings=12)
    p.box("ext_windshield_header", (cx, 0.332, -0.212),
          (0.526, 0.022, 0.034), M("paint_white"), bevel=0.012,
          bevel_segments=2)

    # Tapered rear fuselage / tailcone.
    loft_closed_body(p, "tailcone", EXTERIOR_TAIL_STATIONS, cx, M("paint_white"),
                     n_around=64)
    tail_yc = lambda z: interp_polyline(
        [(0.86, -0.470), (2.80, -0.325), (4.20, -0.100), (5.20, 0.020)], z)
    add_body_stripe(p, "tail_stripe_blue", EXTERIOR_TAIL_STATIONS, cx,
                    0.875, 5.16, tail_yc, 0.046, M("paint_blue"),
                    offset=0.0035, samples=36)
    add_body_stripe(p, "tail_stripe_gold", EXTERIOR_TAIL_STATIONS, cx,
                    0.885, 5.12, lambda z: tail_yc(z) + 0.070, 0.010,
                    M("paint_gold"), offset=0.0035, samples=36)

    # Rear cabin/tailcone side windows (dark glass with raised frame).
    def top_window_patch(label, z0, z1, max_angle, mat, offset, rows=6, cols=14):
        verts = []
        faces = []
        for ci in range(cols + 1):
            z = z0 + (z1 - z0) * ci / cols
            hw, top, bottom, n = interp_station(EXTERIOR_TAIL_STATIONS, z)
            cy = 0.5 * (top + bottom)
            hh = 0.5 * (top - bottom)
            u = ci / cols
            span_ang = max_angle * math.sin(math.pi * u) ** 0.55
            for ri in range(rows + 1):
                th = math.pi * 0.5 + (ri / rows - 0.5) * 2.0 * span_ang
                c, s = math.cos(th), math.sin(th)
                x = cx + hw * math.copysign(abs(c) ** (2.0 / n), c)
                y = cy + hh * math.copysign(abs(s) ** (2.0 / n), s)
                # radial offset outward from cross-section centre
                dx, dy = x - cx, y - cy
                dl = math.hypot(dx, dy) or 1.0
                verts.append((x + dx / dl * offset, y + dy / dl * offset, z))
        for ci in range(cols):
            for ri in range(rows):
                a = ci * (rows + 1) + ri
                b = (ci + 1) * (rows + 1) + ri
                c2 = (ci + 1) * (rows + 1) + ri + 1
                d = ci * (rows + 1) + ri + 1
                corners = [Vector(verts[i]) for i in (a, b, c2, d)]
                nrm = (corners[1] - corners[0]).cross(corners[3] - corners[0])
                up = Vector((0.0, 1.0, 0.0))
                faces.append((a, b, c2, d) if nrm.dot(up) >= 0 else (d, c2, b, a))
        p.add_mesh(label, verts, faces, mat, smooth=True, closed=False)

    top_window_patch("rear_window_frame", 1.02, 1.82, 0.43, M("plastic_black"),
                     0.0030)
    top_window_patch("rear_window_glass", 1.05, 1.79, 0.39, M("glass_dark"),
                     0.0048)

    # Cabin roof exterior skin.
    xs = [cx - 0.525 + i * (1.05 / 16.0) for i in range(17)]
    zs = [-0.22, -0.08, 0.12, 0.34, 0.56, 0.72, 0.85]
    roof_rings = []
    for z in zs:
        bottom = []
        top = []
        for x in xs:
            u = (x - cx) / 0.525
            yb = 0.324 + 0.010 * (1.0 - u * u)
            bottom.append((x, yb, z))
            top.append((x, yb + 0.010, z))
        roof_rings.append(bottom + list(reversed(top)))
    p.loft("roof_skin", roof_rings, M("paint_white"), closed_ring=True, caps=True,
           smooth=True, closed_volume=True)

    # Small VHF blade antenna on top of the tailcone.
    ant_z = 1.95
    hw0, top0, bot0, n0 = interp_station(EXTERIOR_TAIL_STATIONS, ant_z)
    p.box("vhf_base", (cx, top0 + 0.008, ant_z), (0.022, 0.010, 0.038),
          M("paint_white"), bevel=0.007, bevel_segments=2)
    extrude_yz_profile(p, "vhf_antenna",
                       [(ant_z + 0.045, top0 + 0.015),
                        (ant_z + 0.060, top0 + 0.015),
                        (ant_z - 0.055, top0 + 0.145),
                        (ant_z - 0.032, top0 + 0.145)],
                       cx, 0.004, M("plastic_black"), bevel=0.002)


def build_exterior_tail(p):
    cx = CABIN_CX
    dihedral = math.radians(0.0)

    # Horizontal stabilizer with symmetrical NACA 0010 sections: whole by the
    # tailcone and at the tips, cut ahead of the elevators between.
    ahead = clip_loop(STAB_LOOP, ELEVATOR_HINGE, True)
    for side in (-1.0, 1.0):
        for label, stations, loop in (
            ("root", (0.0, 0.10), STAB_LOOP),
            ("fixed", ELEVATOR_STATIONS, ahead),
            ("tip", (1.60, 1.62, 1.85), STAB_LOOP),
        ):
            p.loft(f"horizontal_stab_{label}_{side}",
                   section_rings(stab_point, side, stations, loop),
                   M("paint_white"), closed_ring=True, caps=True, smooth=True,
                   closed_volume=True)
    # Vertical fin, swept leading/trailing edges: cut ahead of the rudder
    # over its height, whole below and above it.
    ahead = clip_loop(FIN_LOOP, RUDDER_HINGE, True)
    for label, stations, loop in (
        ("base", (0.08, 0.18), FIN_LOOP),
        ("fixed", RUDDER_STATIONS, ahead),
        ("top", (1.38, 1.47, 1.50), FIN_LOOP),
    ):
        p.loft(f"vertical_fin_{label}", section_rings(fin_point, 1.0, stations, loop),
               FIN_MATS(), closed_ring=True, caps=True, smooth=True,
               face_mats_fn=fin_mats, closed_volume=True)

    # Dorsal fin fillet blending the tailcone into the fin leading edge.
    def tail_top(z):
        hw, top, bot, n = interp_station(EXTERIOR_TAIL_STATIONS, z)
        return top

    def fin_le(y):
        t = max(0.0, min(1.0, (y - 0.08) / 1.40))
        return 4.10 + 0.68 * t

    prof = [
        (fin_le(0.08), 0.08),
        (4.02, tail_top(4.02) - 0.012),
        (3.85, tail_top(3.85) - 0.016),
        (3.66, tail_top(3.66) - 0.020),
        (3.46, tail_top(3.46) - 0.020),
        (3.29, tail_top(3.29) - 0.016),
        (3.30, tail_top(3.30) + 0.020),
        (3.50, tail_top(3.50) + 0.078),
        (3.76, tail_top(3.76) + 0.145),
        (4.00, 0.320),
        (4.18, 0.415),
        (fin_le(0.55), 0.550),
    ]
    extrude_yz_profile(p, "dorsal_fin", prof, cx, 0.033, M("paint_white"),
                       bevel=0.008)

    # Tail tie-down ring / static wick style detail on tailcone end.
    p.ring("tail_tie_ring", (cx, -0.02, 5.28), (0, 0, 1),
           0.010, 0.018, 0.0, 0.018, M("steel"), sides=20, chamfer=0.0015)


def build_exterior_gear(p):
    cx = CABIN_CX

    def build_wheel(label, center, radius, width, hub_radius):
        center = Vector(center)
        half_w = width * 0.5
        # Tire cross-section closed profile loop around X axis.
        tire_loop = [
            (hub_radius + 0.004, -half_w * 0.80),
            (hub_radius + 0.026, -half_w * 0.96),
            (radius - 0.028, -half_w * 1.02),
            (radius - 0.007, -half_w * 0.82),
            (radius, -half_w * 0.45),
            (radius, half_w * 0.45),
            (radius - 0.007, half_w * 0.82),
            (radius - 0.028, half_w * 1.02),
            (hub_radius + 0.026, half_w * 0.96),
            (hub_radius + 0.004, half_w * 0.80),
        ]
        p.lathe_closed(f"{label}_tire", tire_loop, tuple(center), (1, 0, 0),
                       M("tire_rubber"), sides=44)
        # Lightweight wheel rim and hub.
        p.cylinder(f"{label}_rim", tuple(center - Vector((half_w * 0.72, 0, 0))),
                   tuple(center + Vector((half_w * 0.72, 0, 0))),
                   hub_radius + 0.004, M("magnesium"), sides=36)
        p.cylinder(f"{label}_hub", tuple(center - Vector((half_w * 0.92, 0, 0))),
                   tuple(center + Vector((half_w * 0.92, 0, 0))),
                   hub_radius * 0.46, M("steel"), sides=24)
        for side in (-1.0, 1.0):
            p.cylinder(f"{label}_hubcap_{side}",
                       tuple(center + Vector((side * half_w * 0.90, 0, 0))),
                       tuple(center + Vector((side * half_w * 1.02, 0, 0))),
                       hub_radius * 0.56, M("chrome_dull"), sides=24)
            # Lug bolts around the wheel hub.
            for j in range(5):
                a = 2.0 * math.pi * j / 5.0
                by = center.y + math.cos(a) * hub_radius * 0.38
                bz = center.z + math.sin(a) * hub_radius * 0.38
                p.cylinder(f"{label}_lug_{side}_{j}",
                           (center.x + side * half_w * 0.74, by, bz),
                           (center.x + side * half_w * 0.86, by, bz),
                           0.008, M("chrome_dull"), sides=10)

    def build_pant(label, wheel_center, stations, n_around=36):
        wx, wy, wz = wheel_center
        rings = []
        for (zr, hw, top, bottom) in stations:
            rings.append(superellipse_ring(wx, hw, wy + top, wy + bottom,
                                           2.35, wz + zr, n_around))

        def pant_mats(k, i, center):
            if i in (8, 9):
                return 1
            if i in (7, 10):
                return 2
            return 0

        p.loft(f"{label}_pant", rings,
               [M("paint_white"), M("paint_blue"), M("paint_gold")],
               closed_ring=True, caps=True, smooth=True,
               face_mats_fn=pant_mats, closed_volume=True)

    main_pant = [
        (-0.38, 0.018, 0.074, 0.024),
        (-0.34, 0.046, 0.098, 0.004),
        (-0.25, 0.078, 0.140, -0.040),
        (-0.12, 0.103, 0.203, -0.092),
        (0.00, 0.114, 0.228, -0.114),
        (0.14, 0.106, 0.217, -0.098),
        (0.26, 0.082, 0.175, -0.050),
        (0.36, 0.052, 0.120, 0.010),
        (0.42, 0.018, 0.076, 0.040),
    ]
    nose_pant = [
        (-0.30, 0.014, 0.062, 0.004),
        (-0.26, 0.040, 0.084, -0.014),
        (-0.17, 0.072, 0.128, -0.062),
        (-0.03, 0.086, 0.158, -0.094),
        (0.10, 0.082, 0.158, -0.084),
        (0.22, 0.061, 0.130, -0.046),
        (0.31, 0.036, 0.094, 0.006),
        (0.36, 0.013, 0.060, 0.028),
    ]

    for side in (-1.0, 1.0):
        wheel = Vector((cx + side * 1.25, -1.20, 0.35))
        build_wheel(f"main_{side}", tuple(wheel), 0.150, 0.130, 0.078)
        build_pant(f"main_{side}", tuple(wheel), main_pant)
        # Main gear spring leg from lower fuselage into the wheel pant.
        root = Vector((cx + side * 0.40, -0.845, 0.35))
        axle = Vector((cx + side * 1.25, -1.195, 0.35))
        beam_between(p, f"main_leg_{side}", root, axle, 0.060, 0.105,
                     M("paint_white"), bevel=0.012)
        p.box(f"main_leg_cuff_{side}", (cx + side * 0.43, -0.845, 0.35),
              (0.080, 0.045, 0.120), M("paint_white"), bevel=0.022,
              bevel_segments=3)
        # Axle stub visible at the wheel center.
        p.cylinder(f"main_axle_{side}",
                   (axle.x - side * 0.085, axle.y, axle.z),
                   (axle.x + side * 0.085, axle.y, axle.z),
                   0.018, M("steel"), sides=18)

    nose_wheel = Vector((cx, -1.20, -1.65))
    build_wheel("nose", tuple(nose_wheel), 0.130, 0.090, 0.066)
    build_pant("nose", tuple(nose_wheel), nose_pant)
    # Nose gear strut, torque links, and cowl attachment fairing.
    strut_top = Vector((cx, -0.725, -1.52))
    strut_bot = Vector((cx, -1.185, -1.63))
    beam_between(p, "nose_strut", strut_top, strut_bot, 0.050, 0.050,
                 M("steel"), bevel=0.010)
    p.sphere("nose_strut_cuff", tuple(strut_top), 0.070, M("paint_white"),
             scale=(0.80, 0.55, 1.30), segs=18, rings=10)
    beam_between(p, "nose_torque_link",
                 (cx, -0.98, -1.56), (cx, -1.12, -1.60),
                 0.020, 0.024, M("dark_metal"), bevel=0.004)
    p.cylinder("nose_axle", (cx - 0.060, nose_wheel.y, nose_wheel.z),
               (cx + 0.060, nose_wheel.y, nose_wheel.z),
               0.015, M("steel"), sides=16)


def build_propeller():
    p = Part("propeller")
    # Built around local origin (hub pivot at [CABIN_CX, -0.405, -1.992]).
    cx, cy, axis_base_z = 0.0, 0.0, 0.0
    # Polished spinner cone.
    spinner_profile = [
        (0.132, 0.000), (0.130, 0.022), (0.121, 0.055),
        (0.103, 0.095), (0.078, 0.135), (0.048, 0.165),
        (0.022, 0.184), (0.005, 0.192),
    ]
    p.revolve("spinner", spinner_profile, (cx, cy, axis_base_z),
              (0, 0, -1), M("chrome"), sides=44, caps=True)
    # Spinner retaining screw ring.
    p.ring("spinner_ring", (cx, cy, axis_base_z - 0.006), (0, 0, -1),
           0.128, 0.138, 0.0, 0.012, M("dark_metal"), sides=44, chamfer=0.002)

    blade_loop = naca4_loop(12, 0.0, 0.4, 0.12)
    # Short of a real one's 0.96 m, which the gear is too short to keep clear
    # of the ground: as far as flight-core's level.rs has them reach.
    blade_r = [0.095, 0.140, 0.210, 0.315, 0.450, 0.580, 0.690, 0.748, 0.780]
    blade_c = [0.080, 0.125, 0.155, 0.165, 0.155, 0.138, 0.118, 0.085, 0.022]
    for blade_index, phi_deg in enumerate((38.0, 218.0)):
        phi = math.radians(phi_deg)
        radial = Vector((math.cos(phi), math.sin(phi), 0.0))
        tangent = Vector((-math.sin(phi), math.cos(phi), 0.0))
        zaxis = Vector((0.0, 0.0, 1.0))
        rings = []
        for r, c in zip(blade_r, blade_c):
            q = max(0.0, min(1.0, (r - 0.095) / (0.780 - 0.095)))
            pitch = math.radians(32.0 - 22.0 * q)
            chord_dir = tangent * math.cos(pitch) + zaxis * math.sin(pitch)
            thick_dir = -tangent * math.sin(pitch) + zaxis * math.cos(pitch)
            center = Vector((cx, cy, axis_base_z - 0.050)) + radial * r
            ring = []
            for (u, v) in blade_loop:
                ring.append(tuple(center + chord_dir * ((u - 0.5) * c)
                                  + thick_dir * (v * c)))
            rings.append(ring)

        def blade_mats(k, i, center):
            return 1 if k >= 6 else 0

        p.loft(f"prop_blade_{blade_index}", rings,
               [M("prop_black"), M("prop_yellow")], closed_ring=True,
               caps=True, smooth=True, face_mats_fn=blade_mats,
               closed_volume=True)
    # Prop hub nut / shaft cap on the spinner nose.
    p.cylinder("prop_shaft_cap", (cx, cy, axis_base_z - 0.190),
               (cx, cy, axis_base_z - 0.196), 0.020, M("dark_metal"), sides=20)


    return p


# The nav lights' lenses, each a part about its own centre, which the
# simulator's lamps shine from: its name, centre, radius, scale and material.
# Apart from the exterior, their glow lights nothing but the lamps' light does:
# a lens a few centimetres across makes one bright voxel of the indirect
# light, which the probes' few rays find by chance.
NAV_TIP = (5.50, WING_Y + math.tan(WING_DIHEDRAL) * 5.50 + 0.015, WING_LE_Z + 0.55 * wing_chord(5.50) - 0.10)
NAV_LIGHTS = [
    ("nav-light-l", (CABIN_CX - 5.518, NAV_TIP[1], NAV_TIP[2]), 0.030, (0.55, 0.72, 1.0), "nav_red"),
    ("nav-light-r", (CABIN_CX + 5.518, NAV_TIP[1], NAV_TIP[2]), 0.030, (0.55, 0.72, 1.0), "nav_green"),
    ("nav-light-tail", (CABIN_CX, 0.116, 5.355), 0.022, (0.85, 0.85, 1.3), "nav_white"),
]


def build_nav_light(name):
    _, centre, radius, scale, mat = next(light for light in NAV_LIGHTS if light[0] == name)
    p = Part(name, origin=centre)
    p.sphere("lens", centre, radius, M(mat), scale=scale, segs=18, rings=10)
    return p


def build_exterior():
    p = Part("exterior")
    build_exterior_fuselage(p)
    build_exterior_wing(p)
    build_exterior_tail(p)
    build_exterior_gear(p)
    return p


# ---------------------------------------------------------------------------
# Build / export / manifest / verification
# ---------------------------------------------------------------------------
# Mesh file stems must use the lowercase letters, digits and hyphens accepted
# by cheet_scene::Assets (see assets/cessna-172/README.md). Manifest keys keep
# their declared snake_case role names.
MANIFEST_PARTS = [
    ("cockpit_shell", "cockpit-shell", [0.0, 0.0, 0.0]),
    ("exterior", "exterior", [0.0, 0.0, 0.0]),
    ("propeller", "propeller", [CABIN_CX, -0.405, -1.992]),
    ("yoke_l", "yoke-l", [YOKE_X_L, YOKE_Y, YOKE_Z]),
    ("yoke_r", "yoke-r", [YOKE_X_R, YOKE_Y, YOKE_Z]),
    ("throttle", "throttle", [THROTTLE_XY[0], THROTTLE_XY[1], PANEL_Z]),
    ("mixture", "mixture", [MIXTURE_XY[0], MIXTURE_XY[1], PANEL_Z]),
    ("flaps", "flaps", [FLAP_XY[0], FLAP_XY[1], PANEL_Z + 0.002]),
    ("trim_wheel", "trim-wheel", list(TRIM_CENTER)),
    ("pedals_l", "pedals-l", [-0.09, RUDDER_Y, RUDDER_Z]),
    ("pedals_r", "pedals-r", [0.09, RUDDER_Y, RUDDER_Z]),
    ("needle_asi", "needle-asi", [-0.095, GAUGE_ROW_TOP, NEEDLE_Z]),
    ("needle_alt", "needle-alt", [0.095, GAUGE_ROW_TOP, NEEDLE_Z]),
    ("needle_vsi", "needle-vsi", [0.095, GAUGE_ROW_BOTTOM, NEEDLE_Z]),
    ("needle_tach", "needle-tach", [-0.095, TACH_POS[1], NEEDLE_Z]),
    ("needle_hdg", "needle-hdg", [0.0, GAUGE_ROW_BOTTOM, HDG_Z]),
    ("att_ball", "att-ball", [-0.095, GAUGE_ROW_BOTTOM - 0.02225, BALL_Z]),
    ("turn_plane", "turn-plane", [-0.095, GAUGE_ROW_BOTTOM, TURN_PLANE_Z]),
] + [
    (name.replace("-", "_"), name, list(centre)) for name, centre, _, _, _ in NAV_LIGHTS
] + [
    # The control surfaces turn about their hinge lines (`axis`).
    (name.replace("-", "_"), name, list(surface_hinge(name)[0]), list(surface_hinge(name)[1]))
    for name in SURFACES
]

PART_BUILDERS = [
    ("cockpit-shell", build_cockpit_shell),
    ("exterior", build_exterior),
    ("propeller", build_propeller),
    ("yoke-l", lambda: build_yoke("yoke-l")),
    ("yoke-r", lambda: build_yoke("yoke-r")),
    ("throttle", lambda: build_plunger("throttle", M("plastic_black"))),
    ("mixture", lambda: build_plunger("mixture", M("button_red"))),
    ("flaps", build_flaps),
    ("trim-wheel", build_trim_wheel),
    ("pedals-l", lambda: build_pedals("pedals-l")),
    ("pedals-r", lambda: build_pedals("pedals-r")),
    ("needle-asi", lambda: build_needle("needle-asi", 0.034, 0.011, 0.0036, 0.0008)),
    ("needle-alt", lambda: build_needle("needle-alt", 0.034, 0.012, 0.0034, 0.0008)),
    ("needle-vsi", lambda: build_needle("needle-vsi", 0.034, 0.012, 0.0034, 0.0008)),
    ("needle-tach", lambda: build_needle("needle-tach", 0.034, 0.012, 0.0034, 0.0008)),
    ("needle-hdg", build_heading_card),
    ("att-ball", build_att_ball),
    ("turn-plane", build_turn_plane),
] + [(name, (lambda n=name: build_nav_light(n))) for name, _, _, _, _ in NAV_LIGHTS] + [(name, (lambda n=name: build_surface(n))) for name in SURFACES]


def read_cheetmesh_header(path):
    body = gzip.decompress(Path(path).read_bytes())
    assert body[:8] == b"CHEETMSH", f"{path}: bad magic"
    version, index_bytes, nv, ni, nb, flags = struct.unpack_from("<6I", body, 8)
    assert version == 3, f"{path}: version {version}"
    bounds = struct.unpack_from("<6f", body, 32)
    meta_len, payload_len = struct.unpack_from("<2I", body, 56)
    assert all(math.isfinite(v) for v in bounds), f"{path}: non-finite bounds"
    assert bounds[0] <= bounds[3] and bounds[1] <= bounds[4] and bounds[2] <= bounds[5]
    return {
        "version": version, "index_bytes": index_bytes, "vertices": nv,
        "indices": ni, "triangles": ni // 3, "boxes": nb, "flags": flags,
        "bounds": [round(float(v), 4) for v in bounds],
        "meta_len": meta_len, "payload_len": payload_len,
    }


def export_part(part, out_dir):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    path = out_dir / f"{part.name}.cheetmesh"
    nv, nt = cheet_export.export_mesh(str(path), part.objects, dg)
    print(f"[export] {part.name}: {nv} vertices, {nt} triangles -> {path.name}")
    # Remove objects from the scene after export (materials are reused).
    for obj in part.objects:
        me = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
    bpy.context.view_layer.update()
    return nv, nt


def verify_bounds(part_name, bounds):
    minx, miny, minz, maxx, maxy, maxz = bounds
    if part_name == "cockpit_shell":
        assert minx < -0.27 and maxx > 0.73, (part_name, bounds)
        assert miny <= -0.86 and maxy >= 0.28, (part_name, bounds)
        assert minz <= -0.58 and maxz >= 0.80, (part_name, bounds)
        assert minx > -0.5 and maxx < 1.0 and miny > -1.0 and maxy < 1.0
        assert minz > -1.0 and maxz < 1.2
    elif part_name == "exterior":
        span = maxx - minx
        assert abs(span - 11.0) < 0.35, (part_name, bounds, span)
        assert minx < -5.2 and maxx > 5.65, (part_name, bounds)
        assert miny < -1.3 and maxy > 1.4, (part_name, bounds)
        # From the cowling's nose, the spinner being the propeller's, to the tail.
        assert minz < -1.95 and maxz > 5.25, (part_name, bounds)
    elif part_name == "propeller":
        # Two blades about the hub, 1.56 m tip to tip, and the spinner ahead.
        assert 1.15 < maxx - minx < 1.4 and minz > -0.3 and maxz <= 0.01, (part_name, bounds)
    elif part_name in ("yoke_l", "yoke_r"):
        assert minz < -0.21 and maxz > 0.03, (part_name, bounds)
        assert minx < -0.18 and maxx > 0.18, (part_name, bounds)
        assert maxy > 0.09 and miny < -0.04, (part_name, bounds)
        assert abs(minx + maxx) < 0.02, (part_name, bounds)
    elif part_name in ("throttle", "mixture"):
        # The knob ahead of the panel, the shaft into it.
        assert minz > -0.16 and maxz < 0.05, (part_name, bounds)
        assert maxx - minx < 0.055 and maxy - miny < 0.055, (part_name, bounds)
        assert minx < 0 and maxx > 0 and miny < 0 and maxy > 0
    elif part_name == "flaps":
        assert maxz > 0.085 and maxz < 0.12, (part_name, bounds)
        assert minx < -0.015 and maxx > 0.015, (part_name, bounds)
        assert miny < -0.004 and maxy > 0.04, (part_name, bounds)
    elif part_name == "trim_wheel":
        assert minx < -0.02 and maxx > 0.025, (part_name, bounds)
        assert miny < -0.036 and maxy > 0.045, (part_name, bounds)
        assert minz < -0.04 and maxz > 0.04, (part_name, bounds)
        assert abs(miny + maxy) < 0.03, (part_name, bounds)
    elif part_name in ("pedals_l", "pedals_r"):
        assert maxx - minx > 0.45, (part_name, bounds)
        assert maxy > 0.08 and miny < -0.09, (part_name, bounds)
        assert maxz - minz > 0.06, (part_name, bounds)
    elif part_name in ("needle_asi", "needle_alt", "needle_vsi", "needle_tach"):
        assert maxy >= 0.033 and miny <= -0.010, (part_name, bounds)
        assert abs(minx) < 0.01 and abs(maxx) < 0.01, (part_name, bounds)
        assert minz < -0.0005 and maxz > 0.003, (part_name, bounds)
    elif part_name == "needle_hdg":
        assert maxx > 0.037 and minx < -0.037, (part_name, bounds)
        assert maxy > 0.037 and miny < -0.037, (part_name, bounds)
        assert maxz < 0.004 and minz > -0.003, (part_name, bounds)
    elif part_name == "att_ball":
        assert maxx - minx < 0.012 and maxy - miny < 0.012, (part_name, bounds)
        assert abs(minx + maxx) < 0.004 and abs(miny + maxy) < 0.004
        assert minz < 0.0 and maxz > 0.0, (part_name, bounds)
    elif part_name == "turn_plane":
        assert maxx > 0.019 and minx < -0.019, (part_name, bounds)
        assert maxy > 0.016 and miny < -0.014, (part_name, bounds)
        assert maxz - minz < 0.006 and minz < -0.001 and maxz > 0.001
    elif part_name in ("flap_l", "flap_r", "aileron_l", "aileron_r"):
        # Around a hinge on the wing: about two metres along it, a third of a
        # metre of chord aft of it.
        assert 1.4 < maxx - minx < 2.4, (part_name, bounds)
        assert minz > -0.2 and 0.25 < maxz < 0.5, (part_name, bounds)
    elif part_name in ("elevator_l", "elevator_r"):
        assert 1.4 < maxx - minx < 1.6, (part_name, bounds)
        assert minz > -0.2 and 0.15 < maxz < 0.3, (part_name, bounds)
    elif part_name.startswith("nav_light_"):
        # A lens a few centimetres across about its own centre.
        assert all(abs(v) < 0.05 for v in bounds), (part_name, bounds)
    elif part_name == "rudder":
        assert 1.1 < maxy - miny < 1.3, (part_name, bounds)
        assert maxx - minx < 0.1, (part_name, bounds)
    else:
        raise AssertionError(part_name)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Ensure we have a valid collection even in an empty scene.
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    init_materials()
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    for name, builder in PART_BUILDERS:
        part = builder()
        assert part.name == name
        export_part(part, ASSET_DIR)

    manifest = {}
    for key, mesh_name, pivot, *axis in MANIFEST_PARTS:
        manifest[key] = {"mesh": mesh_name, "pivot": [round(float(v), 6) for v in pivot]}
        if axis:
            manifest[key]["axis"] = [round(float(v), 6) for v in axis[0]]
    manifest_path = ASSET_DIR / "aircraft.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[manifest] wrote {manifest_path}")

    print("[verify] CHEETMSH header bounds (engine-space X right, Y up, Z aft):")
    for key, mesh_name, pivot, *_ in MANIFEST_PARTS:
        path = ASSET_DIR / f"{mesh_name}.cheetmesh"
        info = read_cheetmesh_header(path)
        verify_bounds(key, info["bounds"])
        print(f"  {mesh_name:12s} verts={info['vertices']:6d} tris={info['triangles']:6d} "
              f"bounds={info['bounds']} pivot={manifest[key]['pivot']}")

    # Explicit convention checks from assets/cessna-172/README.md.
    shell = read_cheetmesh_header(ASSET_DIR / "cockpit-shell.cheetmesh")["bounds"]
    exterior = read_cheetmesh_header(ASSET_DIR / "exterior.cheetmesh")["bounds"]
    assert shell[0] < 0.0 < shell[3], "pilot eye X=0 must sit inside the cabin"
    assert shell[2] < 0.0 < shell[5], "pilot eye Y/Z must sit inside the cabin"
    assert shell[4] > -0.14 and shell[1] < -0.86, "cabin floor/roof not in cockpit frame"
    assert abs((exterior[3] - exterior[0]) - 11.0) < 0.35, "wingspan check"
    print("[verify] all parts parsed and bounds match cockpit-local conventions.")


if __name__ == "__main__":
    main()
