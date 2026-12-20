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
OVERPASS_URLS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
                 "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]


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


# Buildings: OpenStreetMap's footprints (ODbL), raised to the heights Land
# Tirol's airborne laser scan measures over them (CC BY 4.0, © Land Tirol):
# the surface model, roofs and all, less the bare ground beneath. Within each
# footprint the scan gives the eaves (a low percentile), the ridge (a high
# one), and whether the roof is flat or pitched and which way its ridge runs:
# whichever of the footprint's two axes the heights fall away from best.
# Written as buildings.bin, the footprints in engine (x, z), which the game
# raises into walls and roofs.
BUILDING_HALF = FOREST_HALF
ALS_WCS = "https://gis.tirol.gv.at/arcgis/services/Service_Public/terrain/MapServer/WCSServer"
# The scan in tiles this many degrees across (about 750 m), at about 1 m.
ALS_TILE = (0.007, 0.01)
ALS_PIXELS = (780, 755)
# Roof colours the imagery's are matched to (sRGB): tiled, weathered,
# slate, metal, gravel, and the dark of a tar roof.
ROOF_PALETTE = np.array([(150, 78, 58), (112, 74, 60), (92, 92, 96), (140, 142, 144), (175, 170, 160), (70, 68, 66)], np.float32)


def overpass(query, path, label, attempts=9):
    """An Overpass query's elements, cached at path; tiles too large for one
    query are the caller's to split."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["elements"]
    for attempt in range(attempts):
        url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
        try:
            request = urllib.request.Request(url, data=("data=" + urllib.parse.quote(query)).encode(),
                                             headers={"User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=400) as response:
                body = response.read()
            elements = json.loads(body)["elements"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            return elements
        except Exception as error:  # noqa: BLE001
            print(f"[{label}] {url}: {str(error)[:100]}", flush=True)
            if attempt + 1 < attempts:
                time.sleep(5 + 5 * attempt)
    raise RuntimeError(f"[{label}] Overpass failed")


GEOFABRIK_URL = "https://download.geofabrik.de/europe/austria-latest.osm.pbf"


def extract_footprints(place, lat, lon):
    """The buildings in Geofabrik's extract (GEOFABRIK_URL, cached) within
    the degrees' box, read with pyosmium (pip install --target
    assets/terrain/cache/pylib osmium). The public Overpass servers can't
    be relied on for a whole city."""
    sys.path.insert(0, str(CACHE / "pylib"))
    import osmium  # noqa: PLC0415
    path = fetch(GEOFABRIK_URL, CACHE / "geofabrik" / GEOFABRIK_URL.rsplit("/", 1)[1])
    box = (lat.min(), lat.max(), lon.min(), lon.max())
    out = []

    class Buildings(osmium.SimpleHandler):
        def area(self, a):
            if "building" not in a.tags:
                return
            for ring in a.outer_rings():
                points = [(n.lat, n.lon) for n in ring if n.location.valid()]
                if len(points) < 4:
                    continue
                la = np.array([p[0] for p in points])
                lo = np.array([p[1] for p in points])
                if box[0] <= la.mean() <= box[1] and box[2] <= lo.mean() <= box[3]:
                    out.append((la, lo, {k.k: k.v for k in a.tags}))

    print(f"[buildings] reading {path.name}", flush=True)
    Buildings().apply_file(str(path), locations=True, idx="flex_mem")
    return out


def building_footprints(place):
    """OSM buildings around the place: (outer ring as (lat, lon) arrays, tags)."""
    h = BUILDING_HALF + 500
    lat, lon = place.lat_lon(np.array([-h, h, -h, h]), np.array([-h, -h, h, h]))
    if (CACHE / "pylib" / "osmium").exists():
        return extract_footprints(place, lat, lon)
    split = 4
    la = np.linspace(lat.min(), lat.max(), split + 1)
    lo = np.linspace(lon.min(), lon.max(), split + 1)
    seen = {}

    def area(name, la0, la1, lo0, lo1, depth):
        # A tile the servers can't answer in one go (the city's centre),
        # in quarters.
        bbox = f"{la0:.5f},{lo0:.5f},{la1:.5f},{lo1:.5f}"
        query = f"[out:json][timeout:180];(way[building]({bbox});relation[building]({bbox}););out tags geom;"
        try:
            elements = overpass(query, CACHE / "osm" / f"{place.key}-buildings-{name}.json", "buildings", 3 if depth < 2 else 9)
        except RuntimeError:
            if depth >= 2:
                raise
            ma, mo = (la0 + la1) / 2, (lo0 + lo1) / 2
            for q, (a0, a1, o0, o1) in enumerate([(la0, ma, lo0, mo), (la0, ma, mo, lo1), (ma, la1, lo0, mo), (ma, la1, mo, lo1)]):
                area(f"{name}-{q}", a0, a1, o0, o1, depth + 1)
            return
        for e in elements:
            seen[(e["type"], e["id"])] = e

    for i in range(split):
        for j in range(split):
            area(f"{i}-{j}", la[i], la[i + 1], lo[j], lo[j + 1], 0)
    out = []
    for e in seen.values():
        if e["type"] == "way":
            rings = [e.get("geometry", [])]
        else:
            rings = [m.get("geometry", []) for m in e.get("members", []) if m.get("type") == "way" and m.get("role") == "outer"]
        for ring in rings:
            if len(ring) >= 4:
                out.append((np.array([p["lat"] for p in ring]), np.array([p["lon"] for p in ring]), e.get("tags", {})))
    return out


def als_tile(key, kind, ti, tj):
    """One tile of the laser scan's ground (7) or surface (8) model, heights
    top-down, and its (lat top, lon left)."""
    lat0, lon0 = ti * ALS_TILE[0], tj * ALS_TILE[1]
    lat1, lon1 = lat0 + ALS_TILE[0], lon0 + ALS_TILE[1]
    url = (f"{ALS_WCS}?service=WCS&version=1.0.0&request=GetCoverage&coverage={kind}&crs=EPSG:4326&response_crs=EPSG:4326"
           f"&bbox={lon0:.4f},{lat0:.4f},{lon1:.4f},{lat1:.4f}&width={ALS_PIXELS[1]}&height={ALS_PIXELS[0]}&format=GeoTIFF")
    path = fetch(url, CACHE / "als" / f"{kind}-{ti}-{tj}.tif")
    return read_tiff(path.read_bytes()), lat1, lon0


def read_tiff(b):
    """An uncompressed single-band GeoTIFF's samples, as float32 rows."""
    if b[:4] != b"II*\0":
        raise RuntimeError(f"not a TIFF: {b[:80]!r}")
    off = struct.unpack_from("<I", b, 4)[0]
    tags = {}
    size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 11: 4, 12: 8, 16: 8}
    fmt = {1: "B", 3: "H", 4: "I", 11: "f", 12: "d", 16: "Q"}
    for i in range(struct.unpack_from("<H", b, off)[0]):
        tag, typ, count, value = struct.unpack_from("<HHII", b, off + 2 + 12 * i)
        if typ in fmt:
            at = off + 2 + 12 * i + 8 if size[typ] * count <= 4 else value
            tags[tag] = struct.unpack_from("<" + fmt[typ] * count, b, at)
    w, h = tags[256][0], tags[257][0]
    if tags.get(259, (1,))[0] != 1:
        raise RuntimeError("compressed TIFF")
    dtype = {(32, 3): "<f4", (16, 2): "<i2", (32, 2): "<i4", (16, 1): "<u2"}[(tags[258][0], tags.get(339, (1,))[0])]
    if 273 in tags:
        data = b"".join(b[o:o + c] for o, c in zip(tags[273], tags[279]))
        return np.frombuffer(data, dtype).reshape(h, w).astype(np.float32)
    tw, th = tags[322][0], tags[323][0]
    across = (w + tw - 1) // tw
    a = np.zeros((((h + th - 1) // th) * th, across * tw), dtype)
    for k, (o, c) in enumerate(zip(tags[324], tags[325])):
        r, q = divmod(k, across)
        a[r * th:(r + 1) * th, q * tw:(q + 1) * tw] = np.frombuffer(b[o:o + c], dtype).reshape(th, tw)
    return a[:h, :w].astype(np.float32)


def polygon_mask(px, py, w, h):
    """Pixels (w, h) whose centre is inside the ring of pixel coordinates."""
    flips = np.zeros((h, w + 1), np.int32)
    for i in range(len(px) - 1):
        x0, y0, x1, y1 = px[i] - 0.5, py[i] - 0.5, px[i + 1] - 0.5, py[i + 1] - 0.5
        if y0 == y1:
            continue
        rows = np.arange(max(math.ceil(min(y0, y1)), 0), min(math.ceil(max(y0, y1)), h))
        if len(rows):
            xs = x0 + (rows - y0) * (x1 - x0) / (y1 - y0)
            np.add.at(flips, (rows, np.clip(np.ceil(xs).astype(int), 0, w)), 1)
    return (np.cumsum(flips, 1)[:, :w] % 2).astype(bool)


def buildings(place, imagery, ox, oy):
    """buildings.bin: per building, its kind, heights, colours and ring."""
    footprints = building_footprints(place)
    metres_lat = math.radians(1) * EARTH
    metres_lon = metres_lat * math.cos(math.radians(place.lat))
    # Group by scan tile, so each tile is read once.
    by_tile = {}
    for k, (lat, lon, tags) in enumerate(footprints):
        x, z = engine_xz(place, lat, lon)
        if np.abs(x).max() > BUILDING_HALF or np.abs(z).max() > BUILDING_HALF:
            continue
        by_tile.setdefault((int(math.floor(lat.mean() / ALS_TILE[0])), int(math.floor(lon.mean() / ALS_TILE[1]))), []).append(k)
    print(f"[buildings] {len(footprints)} footprints, {sum(map(len, by_tile.values()))} in range over {len(by_tile)} scan tiles", flush=True)
    records = []
    kinds = [0, 0, 0]
    for done, ((ti, tj), members) in enumerate(sorted(by_tile.items())):
        try:
            (ground, top, left), (surface, _, _) = als_tile(place.key, 7, ti, tj), als_tile(place.key, 8, ti, tj)
        except Exception as error:  # noqa: BLE001
            print(f"[buildings] scan tile {ti},{tj}: {error}", flush=True)
            ground = surface = None
        if ground is not None:
            above = surface - ground
            above[~np.isfinite(above) | (np.abs(above) > 400)] = np.nan
            sy, sx = ALS_TILE[0] / ALS_PIXELS[0], ALS_TILE[1] / ALS_PIXELS[1]
        for k in members:
            lat, lon, tags = footprints[k]
            x, z = engine_xz(place, lat, lon)
            # The footprint's own axes: the longest edge's direction, and
            # across it, in metres east and north.
            east, north = (lon - lon.mean()) * metres_lon, (lat - lat.mean()) * metres_lat
            edges = np.hypot(np.diff(east), np.diff(north))
            e = int(np.argmax(edges))
            angle = math.atan2(north[e + 1] - north[e], east[e + 1] - east[e])
            area = abs(np.sum(east[:-1] * north[1:] - east[1:] * north[:-1])) / 2
            if area < 12:
                continue
            eave, ridge, kind, along = 0.0, 0.0, 0, True
            if ground is not None:
                px, py = (lon - left) / sx, (top - lat) / sy
                c0, c1 = max(int(px.min()) - 1, 0), min(int(px.max()) + 2, above.shape[1])
                r0, r1 = max(int(py.min()) - 1, 0), min(int(py.max()) + 2, above.shape[0])
                if c1 - c0 > 1 and r1 - r0 > 1:
                    mask = polygon_mask(px - c0, py - r0, c1 - c0, r1 - r0)
                    # A pixel in from the walls, so eaves and gutters' edges
                    # don't read as ground.
                    inner = mask.copy()
                    inner[1:-1, 1:-1] &= mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
                    if inner.sum() >= 6:
                        mask = inner
                    values = above[r0:r1, c0:c1][mask]
                    ok = np.isfinite(values)
                    if ok.sum() >= 4:
                        v = values[ok]
                        eave, ridge = float(np.percentile(v, 15)), float(np.percentile(v, 97))
                        # Which axis the roof falls across: the heights'
                        # spread explained by distance from each midline.
                        yy, xx = np.nonzero(mask)
                        yy, xx = yy[ok], xx[ok]
                        pe = (xx + c0 + 0.5) * sx + left
                        pn = top - (yy + r0 + 0.5) * sy
                        de = (pe - lon.mean()) * metres_lon
                        dn = (pn - lat.mean()) * metres_lat
                        u = de * math.cos(angle) + dn * math.sin(angle)
                        w = -de * math.sin(angle) + dn * math.cos(angle)
                        def fit(d):
                            d = np.abs(d - (d.max() + d.min()) / 2)
                            if np.ptp(d) < 1:
                                return 0.0
                            return float(abs(np.corrcoef(d, v)[0, 1])) if np.std(v) > 0 else 0.0
                        fu, fw = fit(u), fit(w)
                        pitched = ridge - eave > 1.2 and max(fu, fw) > 0.45 and area < 2500
                        shape = tags.get("roof:shape")
                        if shape == "flat":
                            pitched = False
                        elif shape in ("gabled", "hipped", "half-hipped") and ridge - eave > 0.8:
                            pitched = True
                        kind = 1 if pitched else 0
                        along = fw >= fu
                        if not pitched:
                            eave = ridge = float(np.percentile(v, 60))
            if eave < 2.0:
                # No scan, or the scan sees only ground (a building since
                # torn down, or mapped where none stands yet): from the tags.
                levels = tags.get("building:levels", "")
                height = tags.get("height", "").replace("m", "").strip()
                try:
                    eave = ridge = float(height) if height else 3.0 * float(levels) + 1.0
                except ValueError:
                    eave = ridge = 7.0 if area > 60 else 3.0
                kind = 0
            kinds[kind] += 1
            # Roof colour: the imagery's mean over the footprint, matched to
            # the palette.
            mx, my = mercator(lat, lon, IMAGE_ZOOM)
            ix = np.clip((mx - ox).astype(int), 0, imagery.shape[1] - 1)
            iy = np.clip((my - oy).astype(int), 0, imagery.shape[0] - 1)
            box = imagery[iy.min():iy.max() + 1, ix.min():ix.max() + 1].reshape(-1, 3).astype(np.float32)
            mean = box.mean(0) if len(box) else ROOF_PALETTE[2]
            roof = int(np.argmin(np.sum((ROOF_PALETTE - mean) ** 2, 1) / np.maximum(ROOF_PALETTE.sum(1), 1)))
            wall = k % 4
            ring = np.stack([x, z], 1).astype("<f4")
            if np.allclose(ring[0], ring[-1]):
                ring = ring[:-1]
            # Counter-clockwise seen from above (+y): in (x, z), clockwise.
            signed = np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
            if signed > 0:
                ring = ring[::-1]
            # Ridge direction in engine (x, z): the footprint's axis.
            ax, az = engine_xz(place, lat.mean() + math.sin(angle) / metres_lat, lon.mean() + math.cos(angle) / metres_lon)
            cx, cz = engine_xz(place, lat.mean(), lon.mean())
            direction = math.atan2(float(az - cz), float(ax - cx)) + (0 if along else math.pi / 2)
            records.append(struct.pack("<HBBBxff f", len(ring), kind, roof, wall, eave, ridge, direction) + ring.tobytes())
        if done % 20 == 0:
            print(f"[buildings] {done + 1}/{len(by_tile)} scan tiles, {len(records)} buildings", flush=True)
    print(f"[buildings] {len(records)} buildings: {kinds[0]} flat, {kinds[1]} pitched", flush=True)
    return b"BLDG" + struct.pack("<II", 1, len(records)) + b"".join(records)


def buildings_only(key):
    """Remake only buildings.bin."""
    places = json.loads((ROOT / "tools" / "places.json").read_text(encoding="utf-8-sig"))
    place = Place(key, places[key])
    out = ROOT / "assets" / "terrain" / key
    imagery, ox, oy = mosaic(place, IMAGE_ZOOM, IMAGE_URL, "imagery", raw=False)
    (out / "buildings.bin").write_bytes(buildings(place, imagery, ox, oy))
    print(f"[done] {out / 'buildings.bin'}", flush=True)


def main():
    key = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "innsbruck"
    if "--water" in sys.argv:
        return water_only(key)
    if "--buildings" in sys.argv:
        return buildings_only(key)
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
    (out / "buildings.bin").write_bytes(buildings(place, imagery, ox, oy))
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
