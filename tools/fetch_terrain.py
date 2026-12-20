"""Real-world terrain for one place in tools/places.json.

Run with Blender's Python (it has numpy and reads PNG and JPEG):

    blender --background --factory-startup --python tools/fetch_terrain.py -- innsbruck

Downloads and caches, under assets/terrain/cache:
  - elevation: AWS Open Data Terrain Tiles (Terrarium PNG encoding),
  - imagery: Esri World Imagery tiles.

Writes assets/terrain/<place>/:
  - tile-<level>-<row>-<col>.cheetmesh: the ground as a quadtree, the whole
    place at level 0 down to 3 km leaves, each tile the same 60 cells across
    with its own satellite texture and a skirt, in engine coordinates;
  - reflect.cheetmesh: the ground, untextured, coloured by the
    imagery, for the traced reflections alone;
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
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "assets" / "terrain" / "cache"
DEM_ZOOM = 13
IMAGE_ZOOM = 15
STEP = 50.0          # Height grid spacing, metres.
# The ground's quadtree: TILE_LEVELS levels, the place at level 0 and four
# times as many tiles each level down, every tile TILE_CELLS height cells
# across, so a level's samples lie twice as far apart as the next one's.
# Leaves keep every sample and the imagery's resolution.
TILE_LEVELS = 4
TILE_CELLS = 60
LEAF_TEXTURE = 1024
TILE_TEXTURE = 512
# A tile's skirt hangs this many of its own cells below its edge, covering
# the cracks where a coarser neighbour's edge cuts straight across samples.
SKIRT_CELLS = 2.0
# The reflections' stand-in keeps every REFLECT_STRIDE'th sample: every one,
# as the water is laid over them, so the river's banks averaged across it
# never stand above its surface in a mirror.
REFLECT_STRIDE = 1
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


def write_chunk(path, grid, normals, x_axis, z_axis, texture, keep=None, skirt=0.0, colors=None):
    """One chunk as a CHEETMSH v3 file: a regular grid, one material, textured
    or (texture None) coloured per vertex by colors (rows x cols x 3, sRGB).
    A skirt hangs that far below the grid's edge."""
    rows, cols = grid.shape
    x, z = np.meshgrid(x_axis, z_axis)
    positions = np.stack([x, grid, z], -1).reshape(-1, 3).astype(np.float32)
    size_x, size_z = x_axis[-1] - x_axis[0], z_axis[-1] - z_axis[0]
    uv = np.stack([(x - x_axis[0]) / size_x, (z - z_axis[0]) / size_z], -1).reshape(-1, 2).astype(np.float32)
    normal = octahedral(normals.reshape(-1, 3))
    color = np.full((len(positions), 4), 255, np.uint8)
    color[:, 3] = 0
    if colors is not None:
        color[:, :3] = colors.reshape(-1, 3)
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (r * cols + c).ravel()
    if keep is not None:
        a = a[keep.ravel()]
    b, cc, d = a + cols, a + cols + 1, a + 1
    # Counter-clockwise seen from above: a (x0,z0), b (x0,z1), c (x1,z1).
    indices = np.stack([a, b, cc, a, cc, d], -1).astype(np.uint32).ravel()
    if skirt > 0:
        # The edge, once round, and a copy of it dropped by skirt: a strip
        # wound both ways, so it shows from either side.
        ring = np.concatenate([np.arange(cols), np.arange(1, rows) * cols + cols - 1,
                               (rows - 1) * cols + np.arange(cols - 2, -1, -1), np.arange(rows - 2, 0, -1) * cols])
        low = len(positions) + np.arange(len(ring))
        dropped = positions[ring].copy()
        dropped[:, 1] -= skirt
        positions = np.concatenate([positions, dropped])
        uv, normal, color = (np.concatenate([v, v[ring]]) for v in (uv, normal, color))
        i, j, i2, j2 = ring, low, np.roll(ring, -1), np.roll(low, -1)
        strip = np.stack([i, j, i2, i2, j, j2, i, i2, j, i2, j2, j], -1).astype(np.uint32).ravel()
        indices = np.concatenate([indices, strip])
    tangent = octahedral(np.tile([[1.0, 0.0, 0.0]], (len(positions), 1)))
    sign = np.ones(len(positions), dtype=np.int8)
    bounds = list(positions.min(0)) + list(positions.max(0))
    material = dict(
        baseColor=[1, 1, 1, 1], roughness=0.95, metallic=0, normalScale=1, emissive=[0, 0, 0],
        alphaCutoff=0, baseColorTexture=0 if texture is not None else -1, normalTexture=-1, metallicRoughnessTexture=-1,
        emissiveTexture=-1, transmissionTexture=-1, transmission=[1, 1, 1], transmissionStrength=0,
        windAmplitude=0, cuticle=0, cuticleRoughness=0.25, water=False, overlay=False, doubleSided=False,
    )
    if texture is None:
        pixels, textures = b"", []
    else:
        pixels = np.concatenate([texture, np.full(texture.shape[:2] + (1,), 255, np.uint8)], -1).tobytes()
        textures = [dict(width=texture.shape[1], height=texture.shape[0], name=path.stem, offset=0, length=len(pixels))]
    meta = json.dumps(dict(materials=[material], textures=textures), separators=(",", ":")).encode()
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


def cell_colours(place, imagery, ox, oy, half, cell):
    """Mean imagery colour per cell over the square ±half: (n, n, 3)."""
    n = int(round(2 * half / cell))
    out = np.zeros((n, n, 3), np.float32)
    centres = -half + (np.arange(n) + 0.5) * cell
    offsets = np.array([-1, 0, 1]) * cell / 3
    for band in range(0, n, 200):
        rows = centres[band:band + 200]
        acc = np.zeros((len(rows), n, 3), np.float32)
        for dz in offsets:
            for dx in offsets:
                x, z = np.meshgrid(centres + dx, rows + dz)
                lat, lon = place.lat_lon(x, z)
                px, py = mercator(lat, lon, IMAGE_ZOOM)
                acc += bilinear(imagery, px - ox, py - oy)
        out[band:band + 200] = acc / 9
    return out


def write_bmp(path, rgb):
    """Debug: an (h, w, 3) uint8 image as a 24-bit BMP, top row first."""
    h, w, _ = rgb.shape
    pad = (4 - w * 3 % 4) % 4
    rows = [np.concatenate([r[:, ::-1].ravel(), np.zeros(pad, np.uint8)]).tobytes() for r in rgb[::-1]]
    data = b"".join(rows)
    header = struct.pack("<2sIHHI", b"BM", 54 + len(data), 0, 0, 54)
    info = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(data), 2835, 2835, 0, 0)
    Path(path).write_bytes(header + info + data)


# The water map: rivers and lakes, as OpenStreetMap maps their areas
# (natural=water, waterway=riverbank), over the forest map's square in cells
# this big. Each cell holds the share of it that is water, 0 to 255. The
# imagery alone can't tell the glacial Inn's milky grey from roads and roofs.
WATER_CELL = 10.0
OVERPASS_URLS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]


def water_areas(place):
    """OSM water areas around the place, each a list of rings' (lat, lon)
    point lists (cached)."""
    path = CACHE / "osm" / f"{place.key}-water.json"
    if not path.exists():
        h = place.half + 500
        lat, lon = place.lat_lon(np.array([-h, h, -h, h]), np.array([-h, -h, h, h]))
        bbox = f"{lat.min():.5f},{lon.min():.5f},{lat.max():.5f},{lon.max():.5f}"
        query = (f"[out:json][timeout:120];(way[natural=water]({bbox});relation[natural=water]({bbox});"
                 f"way[waterway=riverbank]({bbox});relation[waterway=riverbank]({bbox}););out geom;")
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(6):
            url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
            try:
                request = urllib.request.Request(url, data=("data=" + urllib.parse.quote(query)).encode(),
                                                 headers={"User-Agent": AGENT})
                with urllib.request.urlopen(request, timeout=180) as response:
                    path.write_bytes(response.read())
                break
            except Exception as error:  # noqa: BLE001
                print(f"[water] {url}: {error}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))
    areas = []
    for element in json.loads(path.read_text(encoding="utf-8"))["elements"]:
        if element["type"] == "way":
            rings = [element.get("geometry", [])]
        else:
            rings = [m.get("geometry", []) for m in element.get("members", []) if m.get("type") == "way"]
        rings = [[(p["lat"], p["lon"]) for p in ring] for ring in rings if len(ring) > 1]
        if rings:
            areas.append(rings)
    return areas


def engine_xz(place, lat, lon):
    """Degrees to engine (x, z): Place.lat_lon inverted."""
    north = np.radians(lat - place.lat) * EARTH
    east = np.radians(lon - place.lon) * EARTH * math.cos(math.radians(place.lat))
    s, c = math.sin(place.heading), math.cos(place.heading)
    x = east * c - north * s
    along = east * s + north * c
    return x, RUNWAY_CENTER_Z - along


def fill_rings(rings, n, half, cell):
    """Cells whose centre is inside the rings (even-odd), (n, n) bool. Each
    ring is engine (x, z) arrays; unclosed member ways together close."""
    flips = np.zeros((n, n + 1), np.int32)
    for x, z in rings:
        cx, cz = (x + half) / cell - 0.5, (z + half) / cell - 0.5
        for i in range(len(cx) - 1):
            x0, z0, x1, z1 = cx[i], cz[i], cx[i + 1], cz[i + 1]
            if z0 == z1:
                continue
            lo, hi = min(z0, z1), max(z0, z1)
            rows = np.arange(max(math.ceil(lo), 0), min(math.ceil(hi), n))
            if len(rows) == 0:
                continue
            xs = x0 + (rows - z0) * (x1 - x0) / (z1 - z0)
            cols = np.clip(np.ceil(xs).astype(int), 0, n)
            np.add.at(flips, (rows, cols), 1)
    return (np.cumsum(flips, 1)[:, :n] % 2).astype(bool)


def water_map(place, imagery, ox, oy, debug=None):
    half, cell = FOREST_HALF, WATER_CELL
    n = int(round(2 * half / cell))
    # Filled at a finer grid and averaged, so each cell holds the share of it
    # that is water and the shore can be traced smoothly between cells.
    fine = np.zeros((n * WATER_SUPERSAMPLE, n * WATER_SUPERSAMPLE), bool)
    for area in water_areas(place):
        rings = [engine_xz(place, np.array([p[0] for p in r]), np.array([p[1] for p in r])) for r in area]
        fine |= fill_rings(rings, n * WATER_SUPERSAMPLE, half, cell / WATER_SUPERSAMPLE)
    share = fine.reshape(n, WATER_SUPERSAMPLE, n, WATER_SUPERSAMPLE).mean((1, 3))
    mask = share >= 0.5
    print(f"[water] {share.sum() * cell ** 2 / 1e6:.2f} km² of water", flush=True)
    if debug:
        image = np.clip(cell_colours(place, imagery, ox, oy, half, cell), 0, 255).astype(np.uint8)
        image[mask] = (255, 0, 255)
        write_bmp(debug + "-mask.bmp", image)
    return np.round(share * 255).astype(np.uint8)


WATER_SUPERSAMPLE = 4


def main():
    key = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "innsbruck"
    if "--water" in sys.argv:
        return water_only(key)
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
        elevation=elevation, tiles=dict(levels=TILE_LEVELS, cells=TILE_CELLS)), indent=2) + "\n")

    dx0, dx1, dz0, dz1 = detail_area(place)
    imagery, ox, oy = mosaic(place, IMAGE_ZOOM, IMAGE_URL, "imagery", raw=False)
    for old in [*out.glob("terrain-*.cheetmesh"), *out.glob("tile-*.cheetmesh")]:
        old.unlink()
    assert (n - 1) % (TILE_CELLS << (TILE_LEVELS - 1)) == 0, "the height grid must split into whole tiles"
    for level in range(TILE_LEVELS):
        across = 1 << level
        span = (n - 1) // across
        stride = span // TILE_CELLS
        leaf = level == TILE_LEVELS - 1
        for tz in range(across):
            for tx in range(across):
                rows = slice(tz * span, (tz + 1) * span + 1, stride)
                cols = slice(tx * span, (tx + 1) * span + 1, stride)
                xa, za = axis[cols], axis[rows]
                texture = texture_for(place, imagery, ox, oy, IMAGE_ZOOM, xa, za, LEAF_TEXTURE if leaf else TILE_TEXTURE)
                keep = None
                if leaf:
                    # Cells under the sharp patches are theirs: the game
                    # always draws the leaves around them.
                    mx, mz = (xa[:-1] + xa[1:]) / 2, (za[:-1] + za[1:]) / 2
                    inside_x = (mx > dx0) & (mx < dx1)
                    inside_z = (mz > dz0) & (mz < dz1)
                    keep = ~(inside_z[:, None] & inside_x[None, :])
                write_chunk(out / f"tile-{level}-{tz}-{tx}.cheetmesh", grid[rows, cols], normals[rows, cols], xa, za,
                            texture, keep, skirt=SKIRT_CELLS * STEP * stride)
    # The reflections' stand-in: no texture, each vertex the imagery's mean
    # colour around it (a picture of the place, averaged down to cells
    # about the vertices' spacing, read between them).
    picture = texture_for(place, imagery, ox, oy, IMAGE_ZOOM, axis[[0, -1]], axis[[0, -1]], 2048).astype(np.float32)
    block = 8
    picture = picture.reshape(2048 // block, block, 2048 // block, block, 3).mean((1, 3))
    samples = axis[::REFLECT_STRIDE]
    at = np.arange(len(samples)) / (len(samples) - 1) * picture.shape[0]
    py, px = np.meshgrid(at, at, indexing="ij")
    colors = np.clip(bilinear(picture, px, py), 0, 255).astype(np.uint8)
    every = slice(0, n, REFLECT_STRIDE)
    write_chunk(out / "reflect.cheetmesh", grid[every, every], normals[every, every], samples, samples, None, colors=colors)
    (out / "forest.bin").write_bytes(forest_map(place, imagery, ox, oy, grid).tobytes())
    (out / "water.bin").write_bytes(water_map(place, imagery, ox, oy).tobytes())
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
    info["detail_area"] = [dx0, dz0, dx1, dz1]
    info["forest"] = dict(half_extent=FOREST_HALF, cell=FOREST_CELL)
    info["water"] = dict(half_extent=FOREST_HALF, cell=WATER_CELL)
    (out / "place.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"[done] {out}", flush=True)


def water_only(key):
    """Remake only water.bin, from the cached imagery and heights.bin."""
    places = json.loads((ROOT / "tools" / "places.json").read_text(encoding="utf-8-sig"))
    place = Place(key, places[key])
    out = ROOT / "assets" / "terrain" / key
    info = json.loads((out / "place.json").read_text())
    imagery, ox, oy = mosaic(place, IMAGE_ZOOM, IMAGE_URL, "imagery", raw=False)
    debug = sys.argv[sys.argv.index("--water") + 1] if len(sys.argv) > sys.argv.index("--water") + 1 else None
    (out / "water.bin").write_bytes(water_map(place, imagery, ox, oy, debug).tobytes())
    info["water"] = dict(half_extent=FOREST_HALF, cell=WATER_CELL)
    (out / "place.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"[done] {out / 'water.bin'}", flush=True)


main()
