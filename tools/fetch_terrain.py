"""Real-world terrain for one place in tools/places.json.

Run with Blender's Python (it has numpy and reads PNG and JPEG):

    blender --background --factory-startup --python tools/fetch_terrain.py -- innsbruck

Downloads and caches, under assets/terrain/cache:
  - elevation: AWS Open Data Terrain Tiles (Terrarium PNG encoding),
  - imagery: Esri World Imagery tiles.

Writes assets/terrain/<place>/:
  - terrain-<i>.cheetmesh: the ground in 2x2 chunks, each with its own
    4096x4096 satellite texture, in engine coordinates;
  - heights.bin + place.json: the same ground as a height grid for the flight
    model.

Engine frame: metres, +X right of the runway heading, +Y up, -Z along the
heading (the takeoff direction), Y = 0 at the runway, whose centre lies at
z = RUNWAY_CENTER_Z so the aircraft's start on the greybox runway is on it.
The runway and the land around it are flattened to Y = 0.

The downloaded imagery is © Esri and its providers: keep it local; the
outputs are ignored by git.
"""
import bpy
import gzip
import json
import math
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "assets" / "terrain" / "cache"
DEM_ZOOM = 13
IMAGE_ZOOM = 15
STEP = 50.0          # Height grid spacing, metres.
TEXTURE = 4096       # Texels along a chunk's side.
CHUNKS = 2           # Chunks along each side.
# Around the runway, sharper imagery in square patches, cut out of the chunks
# beneath: half its width across the runway, and how far past its ends.
DETAIL_ZOOM = 18
DETAIL_PATCH = 800.0
DETAIL_TEXTURE = 2048
DETAIL_HALF_WIDTH = 800.0
DETAIL_OVERRUN = 600.0
RUNWAY_CENTER_Z = -600.0
FLATTEN_BLEND = 400.0
EARTH = 6378137.0
AGENT = "flight-sim-terrain/0.1"

DEM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
IMAGE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


class Place:
    def __init__(self, key, entry):
        self.key = key
        self.lat, self.lon = entry["lat"], entry["lon"]
        self.heading = math.radians(entry["heading"])
        self.length = entry["runway_length"]
        self.width = entry["runway_width"]
        self.half = entry["half_extent"]

    def lat_lon(self, x, z):
        """Engine (x, z) to degrees."""
        along = RUNWAY_CENTER_Z - z
        s, c = math.sin(self.heading), math.cos(self.heading)
        east = x * c + along * s
        north = -x * s + along * c
        lat = self.lat + np.degrees(north / EARTH)
        lon = self.lon + np.degrees(east / (EARTH * math.cos(math.radians(self.lat))))
        return lat, lon


def mercator(lat, lon, zoom):
    """Degrees to global pixel coordinates at `zoom`."""
    scale = 256.0 * 2 ** zoom
    x = (lon + 180.0) / 360.0 * scale
    phi = np.radians(lat)
    y = (1.0 - np.log(np.tan(phi) + 1.0 / np.cos(phi)) / math.pi) / 2.0 * scale
    return x, y


def fetch(url, path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read()
            path.write_bytes(data)
            return path
        except Exception as error:  # noqa: BLE001
            if attempt == 3:
                raise RuntimeError(f"{url}: {error}")
            time.sleep(1.5 * (attempt + 1))


def tile_pixels(path, raw):
    """A tile's pixels, top-down, as uint8 RGB."""
    image = bpy.data.images.load(str(path))
    if raw:
        image.colorspace_settings.name = "Non-Color"
    w, h = image.size
    pixels = np.empty(w * h * image.channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    channels = image.channels
    bpy.data.images.remove(image)
    pixels = pixels.reshape(h, w, channels)[::-1, :, :3]
    return np.round(np.clip(pixels, 0, 1) * 255).astype(np.uint8)


def mosaic(place, zoom, url, kind, raw, area=None):
    """The tiles covering `area` (engine x0, x1, z0, z1; the place's square
    by default), stitched: pixels and the global pixel coordinates of their
    top-left corner."""
    h = place.half + 500
    x0, x1, z0, z1 = area if area else (-h, h, -h, h)
    corners = np.array([(x0, z0), (x1, z0), (x0, z1), (x1, z1)])

    lat, lon = place.lat_lon(corners[:, 0], corners[:, 1])
    px, py = mercator(lat, lon, zoom)
    x0, x1 = int(px.min() // 256), int(px.max() // 256)
    y0, y1 = int(py.min() // 256), int(py.max() // 256)
    count = (x1 - x0 + 1) * (y1 - y0 + 1)
    print(f"[{kind}] zoom {zoom}: {count} tiles", flush=True)
    out = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 3), dtype=np.uint8)
    done = 0
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            ext = "png" if raw else "jpg"
            path = fetch(url.format(z=zoom, x=tx, y=ty), CACHE / kind / str(zoom) / str(tx) / f"{ty}.{ext}")
            tile = tile_pixels(path, raw)
            out[(ty - y0) * 256:(ty - y0 + 1) * 256, (tx - x0) * 256:(tx - x0 + 1) * 256] = tile[:256, :256]
            done += 1
            if done % 100 == 0:
                print(f"[{kind}] {done}/{count}", flush=True)
    return out, x0 * 256, y0 * 256


def bilinear(image, x, y):
    """Samples `image` (H, W, C) at fractional pixel centres."""
    x = np.clip(x - 0.5, 0, image.shape[1] - 1.001)
    y = np.clip(y - 0.5, 0, image.shape[0] - 1.001)
    ix, iy = x.astype(np.int64), y.astype(np.int64)
    fx, fy = (x - ix)[..., None], (y - iy)[..., None]
    a = image[iy, ix].astype(np.float32)
    b = image[iy, ix + 1].astype(np.float32)
    c = image[iy + 1, ix].astype(np.float32)
    d = image[iy + 1, ix + 1].astype(np.float32)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def heights(place):
    dem, ox, oy = mosaic(place, DEM_ZOOM, DEM_URL, "dem", raw=True)
    metres = (dem[..., 0].astype(np.float32) * 256 + dem[..., 1] + dem[..., 2] / 256.0 - 32768.0)[..., None]
    n = int(round(2 * place.half / STEP)) + 1
    axis = np.linspace(-place.half, place.half, n)
    x, z = np.meshgrid(axis, axis)
    lat, lon = place.lat_lon(x, z)
    px, py = mercator(lat, lon, DEM_ZOOM)
    y = bilinear(metres, px - ox, py - oy)[..., 0]
    # The runway's own height: the median along its centreline.
    line = np.linspace(RUNWAY_CENTER_Z - place.length / 2, RUNWAY_CENTER_Z + place.length / 2, 41)
    rlat, rlon = place.lat_lon(np.zeros_like(line), line)
    rpx, rpy = mercator(rlat, rlon, DEM_ZOOM)
    elevation = float(np.median(bilinear(metres, rpx - ox, rpy - oy)))
    y -= elevation
    # Flat at the runway, the relief returning over FLATTEN_BLEND.
    dx = np.maximum(np.abs(x) - (place.width / 2 + 60), 0)
    dz = np.maximum(np.abs(z - RUNWAY_CENTER_Z) - (place.length / 2 + 150), 0)
    t = np.clip(np.hypot(dx, dz) / FLATTEN_BLEND, 0, 1)
    y *= t * t * (3 - 2 * t)
    print(f"[dem] runway at {elevation:.0f} m; relief {y.min():.0f} to {y.max():.0f} m", flush=True)
    return y.astype(np.float32), elevation


def octahedral(n):
    n = n / np.abs(n).sum(axis=-1, keepdims=True)
    u, v = n[..., 0].copy(), n[..., 1].copy()
    neg = n[..., 2] < 0
    su, sv = np.where(u >= 0, 1, -1), np.where(v >= 0, 1, -1)
    u2, v2 = (1 - np.abs(n[..., 1])) * su, (1 - np.abs(n[..., 0])) * sv
    u, v = np.where(neg, u2, u), np.where(neg, v2, v)
    return np.floor(np.stack([u, v], -1) * 32767 + 0.5).astype(np.int16)


def write_chunk(path, grid, normals, x_axis, z_axis, texture, keep=None):
    """One chunk as a CHEETMSH v3 file: a regular grid, one textured material."""
    rows, cols = grid.shape
    x, z = np.meshgrid(x_axis, z_axis)
    positions = np.stack([x, grid, z], -1).reshape(-1, 3).astype(np.float32)
    size_x, size_z = x_axis[-1] - x_axis[0], z_axis[-1] - z_axis[0]
    uv = np.stack([(x - x_axis[0]) / size_x, (z - z_axis[0]) / size_z], -1).reshape(-1, 2).astype(np.float32)
    normal = octahedral(normals.reshape(-1, 3))
    tangent = octahedral(np.tile([[1.0, 0.0, 0.0]], (len(positions), 1)))
    sign = np.ones(len(positions), dtype=np.int8)
    color = np.tile(np.array([[255, 255, 255, 0]], dtype=np.uint8), (len(positions), 1))
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (r * cols + c).ravel()
    if keep is not None:
        a = a[keep.ravel()]
    b, cc, d = a + cols, a + cols + 1, a + 1
    # Counter-clockwise seen from above: a (x0,z0), b (x0,z1), c (x1,z1).
    indices = np.stack([a, b, cc, a, cc, d], -1).astype(np.uint32).ravel()
    bounds = list(positions.min(0)) + list(positions.max(0))
    material = dict(
        baseColor=[1, 1, 1, 1], roughness=0.95, metallic=0, normalScale=1, emissive=[0, 0, 0],
        alphaCutoff=0, baseColorTexture=0, normalTexture=-1, metallicRoughnessTexture=-1,
        emissiveTexture=-1, transmissionTexture=-1, transmission=[1, 1, 1], transmissionStrength=0,
        windAmplitude=0, cuticle=0, cuticleRoughness=0.25, water=False, overlay=False, doubleSided=False,
    )
    pixels = np.concatenate([texture, np.full(texture.shape[:2] + (1,), 255, np.uint8)], -1).tobytes()
    meta = json.dumps(dict(materials=[material], textures=[dict(
        width=texture.shape[1], height=texture.shape[0], name=path.stem, offset=0, length=len(pixels))]),
        separators=(",", ":")).encode()
    header = struct.pack("<8s6I6f2I", b"CHEETMSH", 3, 4, len(positions), len(indices), 0, 0, *bounds, len(meta), len(pixels))
    body = b"".join([header, positions.tobytes(), uv.tobytes(), normal.tobytes(), tangent.tobytes(),
                     sign.tobytes(), color.tobytes(), indices.tobytes(), meta, pixels])
    path.write_bytes(gzip.compress(body, 6, mtime=0))
    print(f"[mesh] {path.name}: {len(positions)} vertices, {len(indices) // 3} triangles", flush=True)


def detail_area(place):
    """The sharp patches' rectangle, snapped out to whole patches on the
    height grid (which runs from -half in STEP)."""
    def snap(lo, hi):
        lo = -place.half + math.floor((lo + place.half) / DETAIL_PATCH) * DETAIL_PATCH
        hi = -place.half + math.ceil((hi + place.half) / DETAIL_PATCH) * DETAIL_PATCH
        return lo, hi
    x0, x1 = snap(-DETAIL_HALF_WIDTH, DETAIL_HALF_WIDTH)
    z0, z1 = snap(RUNWAY_CENTER_Z - place.length / 2 - DETAIL_OVERRUN, RUNWAY_CENTER_Z + place.length / 2 + DETAIL_OVERRUN)
    return x0, x1, z0, z1


def texture_for(place, imagery, ox, oy, zoom, xa, za, size):
    texture = np.empty((size, size, 3), np.uint8)
    u = xa[0] + (np.arange(size) + 0.5) / size * (xa[-1] - xa[0])
    for band in range(0, size, 256):
        v = za[0] + (np.arange(band, band + 256) + 0.5) / size * (za[-1] - za[0])
        x, z = np.meshgrid(u, v)
        lat, lon = place.lat_lon(x, z)
        px, py = mercator(lat, lon, zoom)
        texture[band:band + 256] = np.clip(bilinear(imagery, px - ox, py - oy), 0, 255).astype(np.uint8)
    return texture


# The forest map: where trees stand, read from the imagery's colour, over a
# square this far out from the start, in cells this big. Each cell holds the
# share of samples in it that look like woodland, 0 to 255.
FOREST_HALF = 8000.0
FOREST_CELL = 10.0
# Above this height over the runway, no trees (the treeline, ~2000 m in the
# Alps for a runway near 600 m).
TREELINE = 1400.0


def forest_map(place, imagery, ox, oy, grid):
    n = int(round(2 * FOREST_HALF / FOREST_CELL))
    out = np.zeros((n, n), np.uint8)
    centres = -FOREST_HALF + (np.arange(n) + 0.5) * FOREST_CELL
    # Nine samples a cell.
    offsets = np.array([-1, 0, 1]) * FOREST_CELL / 3
    for band in range(0, n, 200):
        rows = centres[band:band + 200]
        votes = np.zeros((len(rows), n), np.float32)
        for dz in offsets:
            for dx in offsets:
                x, z = np.meshgrid(centres + dx, rows + dz)
                lat, lon = place.lat_lon(x, z)
                px, py = mercator(lat, lon, IMAGE_ZOOM)
                c = bilinear(imagery, px - ox, py - oy)
                r, g, b = c[..., 0], c[..., 1], c[..., 2]
                light = (r + g + b) / 3
                # Woodland: dark, and greener than it is red or blue. Meadow
                # is as green but much lighter; shade on rock is as dark but
                # grey; water is bluer.
                woods = (light > 16) & (light < 76) & (g > r + 4) & (g > b + 2)
                votes += woods
        x, z = np.meshgrid(centres, rows)
        gx = np.clip(((x + place.half) / STEP).astype(int), 0, grid.shape[1] - 1)
        gz = np.clip(((z + place.half) / STEP).astype(int), 0, grid.shape[0] - 1)
        votes[grid[gz, gx] > TREELINE] = 0
        out[band:band + 200] = np.round(votes / 9 * 255).astype(np.uint8)
    print(f"[forest] {np.count_nonzero(out > 128) * FOREST_CELL ** 2 / 1e6:.0f} km² of woodland", flush=True)
    return out


def main():
    key = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "innsbruck"
    places = json.loads((ROOT / "tools" / "places.json").read_text(encoding="utf-8-sig"))
    place = Place(key, places[key])
    out = ROOT / "assets" / "terrain" / key
    out.mkdir(parents=True, exist_ok=True)

    grid, elevation = heights(place)
    n = grid.shape[0]
    axis = np.linspace(-place.half, place.half, n)
    gz, gx = np.gradient(grid, STEP)
    normals = np.stack([-gx, np.ones_like(grid), -gz], -1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    (out / "heights.bin").write_bytes(grid.astype("<f4").tobytes())
    (out / "place.json").write_text(json.dumps(dict(
        name=places[key]["name"], size=n, step=STEP, half_extent=place.half,
        elevation=elevation, chunks=CHUNKS * CHUNKS), indent=2) + "\n")

    dx0, dx1, dz0, dz1 = detail_area(place)
    imagery, ox, oy = mosaic(place, IMAGE_ZOOM, IMAGE_URL, "imagery", raw=False)
    per = (n - 1) // CHUNKS
    for cz in range(CHUNKS):
        for cx in range(CHUNKS):
            rows = slice(cz * per, (cz + 1) * per + 1)
            cols = slice(cx * per, (cx + 1) * per + 1)
            xa, za = axis[cols], axis[rows]
            texture = texture_for(place, imagery, ox, oy, IMAGE_ZOOM, xa, za, TEXTURE)
            # Cells under the sharp patches are theirs.
            mx, mz = (xa[:-1] + xa[1:]) / 2, (za[:-1] + za[1:]) / 2
            inside_x = (mx > dx0) & (mx < dx1)
            inside_z = (mz > dz0) & (mz < dz1)
            keep = ~(inside_z[:, None] & inside_x[None, :])
            write_chunk(out / f"terrain-{cz * CHUNKS + cx}.cheetmesh", grid[rows, cols], normals[rows, cols], xa, za, texture, keep)
    (out / "forest.bin").write_bytes(forest_map(place, imagery, ox, oy, grid).tobytes())
    del imagery

    detail, ox, oy = mosaic(place, DETAIL_ZOOM, IMAGE_URL, "imagery", raw=False, area=(dx0, dx1, dz0, dz1))
    cells = int(round(DETAIL_PATCH / STEP))
    patches = 0
    for pz in np.arange(dz0, dz1 - 1, DETAIL_PATCH):
        for px in np.arange(dx0, dx1 - 1, DETAIL_PATCH):
            c0 = int(round((px + place.half) / STEP))
            r0 = int(round((pz + place.half) / STEP))
            rows, cols = slice(r0, r0 + cells + 1), slice(c0, c0 + cells + 1)
            xa, za = axis[cols], axis[rows]
            texture = texture_for(place, detail, ox, oy, DETAIL_ZOOM, xa, za, DETAIL_TEXTURE)
            write_chunk(out / f"detail-{patches}.cheetmesh", grid[rows, cols], normals[rows, cols], xa, za, texture)
            patches += 1
    info = json.loads((out / "place.json").read_text())
    info["detail"] = patches
    info["forest"] = dict(half_extent=FOREST_HALF, cell=FOREST_CELL)
    (out / "place.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"[done] {out}", flush=True)


main()
