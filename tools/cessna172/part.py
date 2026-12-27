"""Geometry in the cockpit frame, collected into the parts the game loads.

A Part's pieces are given in cockpit metres, where they sit on the aircraft,
and kept about the part's pivot. Every piece gets its UVs when the part is
finished: a piece built with UVs of its own (`uvs=`) keeps them; the rest are
projected along whichever axis each face looks down, one repeat of the texture
every `material["tile"]` metres, so grain is the same size on everything.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt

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
    def __init__(self, name, pivot=(0.0, 0.0, 0.0), axis=None):
        """`pivot` is where the part turns or slides from, in the cockpit
        frame; `axis` the hinge line it turns about, for a control surface."""
        self.name = name
        self.pivot = tuple(float(c) for c in pivot)
        self.axis = axis
        self.objects = []

    def object_name(self, label):
        return f"{self.name}_{label}_{len(self.objects):04d}"

    # -- core mesh creation -------------------------------------------------
    def add_mesh(self, label, verts, faces, mat, smooth=True, face_smooth=None,
                 face_mats=None, bevel=0.0, bevel_segments=2, weighted=None,
                 closed=False, uvs=None, normals=None):
        """`face_mats` indexes the list `mat` face by face. `uvs` gives a
        (u, v) per vertex, `normals` a direction per vertex, both in place of
        the ones worked out. `closed` turns a closed shell's faces outward."""
        ox, oy, oz = self.pivot
        verts = [(float(v[0]) - ox, float(v[1]) - oy, float(v[2]) - oz) for v in verts]
        faces = [tuple(int(i) for i in f) for f in faces]
        if closed:
            vol = signed_volume(verts, faces)
            if vol < 0.0:
                faces = [tuple(reversed(f)) for f in faces]
        bverts = [(x, -z, y) for (x, y, z) in verts]
        mesh = bpy.data.meshes.new(self.object_name(label))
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
        if uvs is not None:
            assert len(uvs) == len(verts) and bevel == 0.0, label
            layer = mesh.uv_layers.new(name="UVMap")
            corners = np.empty(len(mesh.loops), np.int32)
            mesh.loops.foreach_get("vertex_index", corners)
            layer.data.foreach_set("uv", np.asarray(uvs, np.float32)[corners].ravel())
        if normals is not None:
            assert len(normals) == len(verts) and bevel == 0.0, label
            mesh.normals_split_custom_set_from_vertices([(n[0], -n[2], n[1]) for n in normals])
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

    def surface(self, label, outline, holes, at, mat, step, uv=None, thickness=0.0):
        """A smooth curved sheet with clean openings. `outline` and `holes`
        are closed loops of (a, b); `at(a, b)` is the point of the sheet
        there and `step` = (da, db) the size of its cells. `uv(a, b)` places
        the texture. It faces the way da x db does as `at` lays them out,
        with normals taken from `at` itself, so no seam or cut shades wrong.
        With a `thickness`, a second sheet lies that far behind and walls
        close every edge."""
        def inside(points, loop):
            x, y = points[:, 0][:, None], points[:, 1][:, None]
            a = np.array(loop)
            b = np.roll(a, -1, axis=0)
            over = (a[:, 1] > y) != (b[:, 1] > y)
            rise = np.where(b[:, 1] == a[:, 1], 1.0, b[:, 1] - a[:, 1])
            return (np.sum(over & (x < a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / rise), axis=1) % 2).astype(bool)

        def within(points):
            keep = inside(points, outline)
            for hole in holes:
                keep &= ~inside(points, hole)
            return keep

        loops = [outline, *holes]
        flat = np.array([p for loop in loops for p in loop], float)
        low, high = flat.min(0), flat.max(0)
        grid = [np.linspace(low[k], high[k], max(2, math.ceil((high[k] - low[k]) / step[k]) + 1)) for k in (0, 1)]
        inner = np.stack(np.meshgrid(*grid, indexing="ij"), -1).reshape(-1, 2)
        inner = inner[within(inner)]
        # None so near an edge that it makes a sliver.
        scaled = np.array(step)
        for start in range(0, len(flat), 64):
            near = np.abs((inner[:, None] - flat[None, start:start + 64]) / scaled)
            inner = inner[~np.any(np.hypot(near[..., 0], near[..., 1]) < 0.35, axis=1)]
        points = np.concatenate([flat, inner]) / scaled
        edges, first = [], 0
        for loop in loops:
            edges += [(first + i, first + (i + 1) % len(loop)) for i in range(len(loop))]
            first += len(loop)
        out, _, faces, *_ = delaunay_2d_cdt([Vector(p) for p in points], edges, [], 0, 1e-7)
        out = np.array([tuple(p) for p in out]) * scaled
        faces = np.array([f for f in faces if len(f) == 3])
        faces = faces[within(out[faces].mean(1))]
        used, faces = np.unique(faces, return_inverse=True)
        faces, out = faces.reshape(-1, 3), out[used]
        verts = np.array([at(a, b) for a, b in out], float)
        e = 1e-3 * scaled
        da = np.array([np.subtract(at(a + e[0], b), at(a - e[0], b)) for a, b in out])
        db = np.array([np.subtract(at(a, b + e[1]), at(a, b - e[1])) for a, b in out])
        normals = np.cross(da, db)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        corners = out[faces]
        turned = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) < 0
        faces[turned] = faces[turned][:, ::-1]
        uvs = None if uv is None else [uv(a, b) for a, b in out]
        front = self.add_mesh(label, verts, faces, mat, uvs=uvs, normals=normals)
        if thickness:
            back = verts - normals * thickness
            self.add_mesh(label + "_back", back, faces[:, ::-1], mat, uvs=uvs, normals=-normals)
            sides = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
            known = {tuple(s) for s in sides.tolist()}
            rim = [(a, b) for a, b in known if (b, a) not in known]
            walls = [(tuple(verts[b]), tuple(verts[a]), tuple(back[a]), tuple(back[b])) for a, b in rim]
            self.add_mesh(label + "_rim", [p for w in walls for p in w],
                          [tuple(range(4 * i, 4 * i + 4)) for i in range(len(walls))], mat, smooth=False)
        return front

    def text(self, label, body, size, pos, mat, align_x="CENTER", align_y="CENTER", extrude=0.0004,
             font="BarlowCondensed-SemiBold", resolution=2, rot=None):
        """Raised lettering facing +Z (toward the pilot), or turned by `rot`.
        Print goes on a Canvas instead, which mips where this would shimmer."""
        from .paint import load_font
        cu = bpy.data.curves.new(self.object_name(label), "FONT")
        cu.body, cu.size, cu.extrude = body, size, extrude
        cu.align_x, cu.align_y, cu.resolution_u = align_x, align_y, resolution
        cu.font = load_font(font)
        ob = bpy.data.objects.new(cu.name, cu)
        bpy.context.collection.objects.link(ob)
        dg = bpy.context.evaluated_depsgraph_get()
        me = ob.evaluated_get(dg).to_mesh()
        turn = rot if rot is not None else Matrix.Identity(3)
        verts = [tuple(Vector(pos) + turn @ v.co) for v in me.vertices]
        faces = [tuple(p.vertices) for p in me.polygons]
        ob.to_mesh_clear()
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.curves.remove(cu)
        return self.add_mesh(label, verts, faces, mat, smooth=False)

    def panel_quad(self, label, canvas, center, mat=None, half=None, z=0.0):
        """A flat face toward the pilot (+Z) showing `canvas`, at its own size
        about `center`; `half` crops it. A dial, a placard, a screen."""
        hx, hy = half or (canvas.width / 2, canvas.height / 2)
        x, y, front = center
        corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        return self.add_mesh(label, [(x + u, y + v, front + z) for u, v in corners], [(0, 1, 2, 3)],
                             mat or canvas.material(), smooth=False, uvs=[canvas.uv(u, v) for u, v in corners])

    def panel_disc(self, label, canvas, center, radius, mat=None, sides=64):
        """The same, round: a dial's face."""
        x, y, z = center
        rim = [(math.cos(2 * math.pi * i / sides) * radius, math.sin(2 * math.pi * i / sides) * radius) for i in range(sides)]
        return self.add_mesh(label, [(x + u, y + v, z) for u, v in rim], [tuple(range(sides))],
                             mat or canvas.material(), smooth=False, uvs=[canvas.uv(u, v) for u, v in rim])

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

    # -- finishing ----------------------------------------------------------
    def finish(self):
        """Applies the modifiers, splits the faces of more than four sides,
        which have no tangents for the exporter, and gives every piece its
        UVs."""
        for obj in self.objects:
            if obj.modifiers or any(len(face.vertices) > 4 for face in obj.data.polygons):
                split = obj.modifiers.new("Split", "TRIANGULATE")
                split.min_vertices = 5
                split.keep_custom_normals = True
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        for obj in self.objects:
            if obj.modifiers:
                mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
                old, obj.data = obj.data, mesh
                obj.modifiers.clear()
                bpy.data.meshes.remove(old)
            if not obj.data.uv_layers:
                project(obj.data, self.pivot)


def project(mesh, pivot):
    count = len(mesh.loops)
    corners = np.empty(count, np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    points = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", points)
    # Blender's axes back to the cockpit's.
    points = points.reshape(-1, 3)[corners][:, [0, 2, 1]] * (1, 1, -1) + np.array(pivot)
    faces, normals, mats = len(mesh.polygons), np.empty(len(mesh.polygons) * 3, np.float32), np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("normal", normals)
    mesh.polygons.foreach_get("material_index", mats)
    sizes = np.empty(faces, np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    axis = np.repeat(np.abs(normals.reshape(-1, 3)[:, [0, 2, 1]]).argmax(1), sizes)
    tiles = np.array([m.get("tile", 1.0) for m in mesh.materials])
    tile = np.repeat(tiles[np.minimum(mats, len(tiles) - 1)], sizes)
    x, y, z = points.T
    # Along the aircraft where it can be, so a weave runs one way.
    u = np.where(axis == 2, x, z)
    v = np.where(axis == 1, x, y)
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", (np.stack([u, v], 1) / tile[:, None]).astype(np.float32).ravel())


def beam_between(part, label, a, b, width, depth, mat, bevel=0.004):
    a = Vector(a)
    b = Vector(b)
    span = b - a
    length = span.length
    q = Vector((0.0, 1.0, 0.0)).rotation_difference(span / length)
    return part.box(label, tuple((a + b) * 0.5), (width * 0.5, length * 0.5, depth * 0.5),
                    mat, bevel=bevel, rot=q.to_matrix(), bevel_segments=2)
