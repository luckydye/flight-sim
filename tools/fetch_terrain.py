"""Real-world terrain for one place in tools/places.json.

Run with Blender's Python (it has numpy and reads PNG and JPEG):

    blender --background --factory-startup --python tools/fetch_terrain.py -- innsbruck

Downloads and caches, under assets/terrain/cache:
  - elevation: AWS Open Data Terrain Tiles (Terrarium PNG encoding),
  - imagery: Esri World Imagery tiles.

Writes assets/terrain/<place>/:
  - heights.bin + place.json: the ground as a height grid, for the flight
    model and for the game to build the meshes from, under the aerial imagery
    it downloads itself (crates/flight-cockpit/src/imagery.rs);
  - relief.bin: how that ground is turned and how open to the sky, in finer
    cells, for its light. `-- innsbruck --relief` remakes only this;
  - forest.bin, water.bin, buildings.bin, streets.bin: what stands and lies
    on it. `-- innsbruck --streets` remakes only the last, and heights.bin,
    whose ground is graded for the streets.

Engine frame: metres, +X right of the runway heading, +Y up, -Z along the
heading (the takeoff direction), Y = 0 at the runway, whose centre lies at
z = RUNWAY_CENTER_Z so the aircraft's start on the greybox runway is on it.
The runway and the land around it are flattened to Y = 0.

The downloaded imagery is © Esri and its providers: keep it local.
"""
import bpy
import json
import math
import struct
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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
TILE_LEVELS = 4
TILE_CELLS = 60
# Around the runway, sharper imagery in square patches, cut out of the chunks
# beneath: half its width across the runway, and how far past its ends.
DETAIL_PATCH = 800.0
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


def elevations(place, x, z):
    """The ground at engine (x, z) by the elevation tiles, metres above the
    sea, and the runway's."""
    dem, ox, oy = mosaic(place, DEM_ZOOM, DEM_URL, "dem", raw=True)
    metres = (dem[..., 0].astype(np.float32) * 256 + dem[..., 1] + dem[..., 2] / 256.0 - 32768.0)[..., None]
    lat, lon = place.lat_lon(x, z)
    px, py = mercator(lat, lon, DEM_ZOOM)
    y = bilinear(metres, px - ox, py - oy)[..., 0]
    # The runway's own height: the median along its centreline.
    line = np.linspace(RUNWAY_CENTER_Z - place.length / 2, RUNWAY_CENTER_Z + place.length / 2, 41)
    rlat, rlon = place.lat_lon(np.zeros_like(line), line)
    rpx, rpy = mercator(rlat, rlon, DEM_ZOOM)
    return y, float(np.median(bilinear(metres, rpx - ox, rpy - oy)))


def relief_share(place, x, z):
    """How much of its relief the ground keeps: none at the runway, all of it
    FLATTEN_BLEND further out."""
    dx = np.maximum(np.abs(x) - (place.width / 2 + 60), 0)
    dz = np.maximum(np.abs(z - RUNWAY_CENTER_Z) - (place.length / 2 + 150), 0)
    t = np.clip(np.hypot(dx, dz) / FLATTEN_BLEND, 0, 1)
    return t * t * (3 - 2 * t)


def heights(place):
    n = int(round(2 * place.half / STEP)) + 1
    axis = np.linspace(-place.half, place.half, n)
    x, z = np.meshgrid(axis, axis)
    y, elevation = elevations(place, x, z)
    y = (y - elevation) * relief_share(place, x, z)
    print(f"[dem] runway at {elevation:.0f} m; relief {y.min():.0f} to {y.max():.0f} m", flush=True)
    return y.astype(np.float32), elevation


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


# The forest map: where trees stand, over a square this far out from the
# start, in cells this big. Each cell holds the share of it under tree crowns,
# 0 to 255: what Land Tirol's laser scan (see the buildings) finds standing
# higher than a bush over the ground, less the buildings. The imagery's colour
# can't tell a wood in shade from rock in shade.
FOREST_HALF = 8000.0
FOREST_CELL = 10.0
FOREST_SUPERSAMPLE = 4
# Crowns' heights, metres: lower is scrub and cars, higher is masts and cables.
CROWN_HEIGHTS = (3.0, 55.0)
# The scan in tiles this many degrees across (about 5.4 km), at about 5 m.
CANOPY_TILE = (0.049, 0.07)
CANOPY_PIXELS = (1090, 1060)


def building_rings(data):
    """buildings.bin's footprints, each closed, as engine (x, z) arrays."""
    magic, version, count = struct.unpack_from("<4sII", data)
    assert (magic, version) == (b"BLDG", 2), "not a buildings.bin of today's"
    at, rings = 12, []
    for _ in range(count):
        points = struct.unpack_from("<H", data, at)[0]
        at += struct.calcsize(BUILDING_RECORD)
        ring = np.frombuffer(data, "<f4", points * 2, at).reshape(points, 2).astype(np.float64)
        at += points * 8
        rings.append((np.append(ring[:, 0], ring[0, 0]), np.append(ring[:, 1], ring[0, 1])))
    return rings


def canopy_scan(kind, ti, tj):
    """One tile of the laser scan's ground (7) or surface (8), top-down."""
    lat, lon = ti * CANOPY_TILE[0], tj * CANOPY_TILE[1]
    return als_scan(CACHE / "als" / f"canopy-{kind}-{ti}-{tj}.tif", kind, lat, lon, CANOPY_TILE, CANOPY_PIXELS)


def canopy_tile(ti, tj):
    """Where one tile of the laser scan finds crowns, top-down, bool."""
    above = canopy_scan(8, ti, tj) - canopy_scan(7, ti, tj)
    return (above > CROWN_HEIGHTS[0]) & (above < CROWN_HEIGHTS[1])


def scanned(place, tile):
    """What `tile` makes of each of the scan's tiles over the square within
    FOREST_HALF, stitched, and the latitude of its top and longitude of its
    left edge."""
    h = FOREST_HALF
    lat, lon = place.lat_lon(np.array([-h, h, -h, h]), np.array([-h, -h, h, h]))
    rows = range(math.floor(lat.min() / CANOPY_TILE[0]), math.floor(lat.max() / CANOPY_TILE[0]) + 1)
    cols = range(math.floor(lon.min() / CANOPY_TILE[1]), math.floor(lon.max() / CANOPY_TILE[1]) + 1)
    print(f"[scan] {len(rows) * len(cols)} tiles", flush=True)
    with ThreadPoolExecutor(4) as pool:
        strips = [[pool.submit(tile, ti, tj) for tj in cols] for ti in reversed(rows)]
        scan = np.block([[part.result() for part in strip] for strip in strips])
    return scan, (rows[-1] + 1) * CANOPY_TILE[0], cols[0] * CANOPY_TILE[1]


# The relief map: how the ground is turned and how much of the sky it sees,
# far finer than the height grid, for its light. Cells this big, all over it.
RELIEF_CELL = 10.0
# The scan gives way to the elevation tiles over this much inside its edge.
RELIEF_BLEND = 600.0
# How far off, in cells, what stands above the ground is looked for.
RELIEF_STEPS = (1, 2, 4, 8, 16, 32, 64)
# How much of the sky closed crowns hide from the ground under them.
CANOPY_SHADE = 0.65


def relief(place, forest):
    """(n, n, 3) bytes: the ground's normal along x and z, -1 to 1 as 0 to 254,
    and the share of the sky that what rises around it and the crowns of
    `forest`, forest_map's, leave open."""
    n = int(round(2 * place.half / RELIEF_CELL))
    axis = -place.half + (np.arange(n) + 0.5) * RELIEF_CELL
    x, z = np.meshgrid(axis, axis)
    y, elevation = elevations(place, x, z)
    scan, top, left = scanned(place, lambda ti, tj: canopy_scan(7, ti, tj))
    # Within the square the scan covers, the mean of four of its samples a cell.
    inside = np.abs(axis) < FOREST_HALF
    square = np.ix_(inside, inside)
    fine = np.zeros((inside.sum(), inside.sum()), np.float32)
    for dz in (-0.25, 0.25):
        for dx in (-0.25, 0.25):
            lat, lon = place.lat_lon(x[square] + dx * RELIEF_CELL, z[square] + dz * RELIEF_CELL)
            fine += bilinear(scan[..., None], (lon - left) / CANOPY_TILE[1] * CANOPY_PIXELS[1],
                             (top - lat) / CANOPY_TILE[0] * CANOPY_PIXELS[0])[..., 0] / 4
    apart = np.abs(fine - y[square])
    print(f"[relief] scan and elevation tiles differ by {np.median(apart):.1f} m, at most {apart.max():.0f} m", flush=True)
    assert np.median(apart) < 10, "the scan is not of the same ground"
    edge = FOREST_HALF - np.maximum(np.abs(x[square]), np.abs(z[square]))
    y[square] += (fine - y[square]) * np.clip(edge / RELIEF_BLEND, 0, 1)
    y = (y - elevation) * relief_share(place, x, z)
    slope_z, slope_x = np.gradient(y, RELIEF_CELL)
    sky = np.zeros_like(y)
    reach = RELIEF_STEPS[-1]
    wide = np.pad(y, reach, mode="edge")
    around = [(dx, dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dz]
    for dx, dz in around:
        length = math.hypot(dx, dz)
        # Over the ground's own slope: that already turns it from the sky.
        own = np.arctan((slope_x * dx + slope_z * dz) / length)
        rise = np.full_like(y, -np.inf)
        for step in RELIEF_STEPS:
            r, c = reach + dz * step, reach + dx * step
            rise = np.maximum(rise, (wide[r:r + n, c:c + n] - y) / (step * length * RELIEF_CELL))
        sky += (1 - np.sin(np.clip(np.arctan(rise) - own, 0, math.pi / 2))) / len(around)
    assert FOREST_CELL == RELIEF_CELL, "the forest's cells are the relief's"
    sky[square] *= 1 - CANOPY_SHADE * forest.astype(np.float32) / 255
    upward = 1 / np.sqrt(1 + slope_x ** 2 + slope_z ** 2)
    print(f"[relief] open sky {np.percentile(sky, 1):.2f} to {sky.max():.2f}, steepest {math.degrees(math.acos(upward.min())):.0f} degrees", flush=True)
    return np.round(np.stack([127 - 127 * slope_x * upward, 127 - 127 * slope_z * upward, 255 * sky], -1)).astype(np.uint8)


def forest_map(place, buildings_data):
    n = int(round(2 * FOREST_HALF / FOREST_CELL))
    fine, step = n * FOREST_SUPERSAMPLE, FOREST_CELL / FOREST_SUPERSAMPLE
    scan, top, left = scanned(place, canopy_tile)
    # Roofs, and the eaves around them.
    roofs = fill_rings(building_rings(buildings_data), fine, FOREST_HALF, step)
    eaves = roofs.copy()
    eaves[1:] |= roofs[:-1]
    eaves[:-1] |= roofs[1:]
    eaves[:, 1:] |= roofs[:, :-1]
    eaves[:, :-1] |= roofs[:, 1:]
    centres = -FOREST_HALF + (np.arange(fine) + 0.5) * step
    out = np.zeros((n, n), np.uint8)
    band = 100
    for r in range(0, n, band):
        part = slice(r * FOREST_SUPERSAMPLE, (r + band) * FOREST_SUPERSAMPLE)
        x, z = np.meshgrid(centres, centres[part])
        lat, lon = place.lat_lon(x, z)
        iy = ((top - lat) / CANOPY_TILE[0] * CANOPY_PIXELS[0]).astype(int)
        ix = ((lon - left) / CANOPY_TILE[1] * CANOPY_PIXELS[1]).astype(int)
        crowns = scan[iy, ix] & ~eaves[part]
        share = crowns.reshape(-1, FOREST_SUPERSAMPLE, n, FOREST_SUPERSAMPLE).mean((1, 3))
        out[r:r + band] = np.round(share * 255).astype(np.uint8)
    print(f"[forest] {out.sum() / 255 * FOREST_CELL ** 2 / 1e6:.0f} km² under trees", flush=True)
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
    h = place.half + 500
    lat, lon = place.lat_lon(np.array([-h, h, -h, h]), np.array([-h, -h, h, h]))
    bbox = f"{lat.min():.5f},{lon.min():.5f},{lat.max():.5f},{lon.max():.5f}"
    query = (f"[out:json][timeout:120];(way[natural=water]({bbox});relation[natural=water]({bbox});"
             f"way[waterway=riverbank]({bbox});relation[waterway=riverbank]({bbox}););out geom;")
    areas = []
    for element in overpass(query, CACHE / "osm" / f"{place.key}-water.json", "water"):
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
# Points, kind, roof, wall, eave, ridge, direction; the ring follows.
# Corners, kind (1 pitched), what it is used as, the roof's colour and the
# walls', eave, ridge and the ridge's direction.
BUILDING_RECORD = "<HBB3B3Bfff"
ALS_WCS = "https://gis.tirol.gv.at/arcgis/services/Service_Public/terrain/MapServer/WCSServer"
# The scan in tiles this many degrees across (about 750 m), at about 1 m.
ALS_TILE = (0.007, 0.01)
ALS_PIXELS = (780, 755)
# What buildings are used as, which says how their walls look
# (flight_core::scenery::Use), by their tag.
HOUSE, APARTMENT, OLD_TOWN, OFFICE, HALL, SHED, PLAIN = range(7)
USES = {
    HOUSE: "detached house semidetached_house farm cabin allotment_house bungalow kindergarten",
    OFFICE: "office commercial university school hospital college government public civic train_station transportation fire_station",
    HALL: "industrial warehouse hangar sports_centre sports_hall retail supermarket parking grandstand greenhouse",
    SHED: "shed hut barn farm_auxiliary stable cowshed sty carport roof",
    PLAIN: "garage garages service container church chapel cathedral wayside_shrine wayside_chapel monastery castle tower transformer_tower "
           "silo bridge ruins toilets kiosk bunker",
}
USE_OF = {tag: use for use, tags in USES.items() for tag in tags.split()}
# Walls' colours (sRGB), paler than they look once the game grades them, those there are most of more than once.
PASTELS = [(230, 224, 210), (224, 210, 179), (216, 196, 176), (210, 185, 173), (205, 209, 196), (201, 209, 214), (234, 233, 229), (213, 204, 189)]
WHITES = [(238, 237, 232), (238, 237, 232), (233, 229, 218), (226, 220, 206), (231, 223, 199), (224, 221, 217)]
GREYS = [(226, 226, 222), (208, 208, 206), (190, 192, 194), (232, 228, 218)]
WOODS = [(141, 118, 97), (121, 104, 89), (103, 86, 72), (154, 140, 123)]
WALL_COLOURS = {HOUSE: WHITES, APARTMENT: WHITES + PASTELS[:2], OLD_TOWN: PASTELS, OFFICE: GREYS, HALL: GREYS, SHED: WOODS, PLAIN: WHITES}
# The named colours that walls and roofs are tagged with, as they weather.
NAMED = dict(white=(241, 239, 236), yellow=(222, 205, 156), beige=(225, 218, 201), red=(160, 107, 97), grey=(178, 178, 177), gray=(178, 178, 177),
             lightyellow=(234, 225, 195), green=(167, 181, 157), tan=(203, 188, 165), brown=(127, 105, 90), lightgrey=(212, 212, 211),
             orange=(206, 169, 134), blue=(160, 176, 190), pink=(219, 193, 187), black=(60, 60, 61))


def tagged_colour(text):
    """The colour an OSM tag names, as it weathers, or None for one that isn't
    known."""
    text = (text or "").strip().lower()
    if len(text) == 7 and text[0] == "#" and all(c in "0123456789abcdef" for c in text[1:]):
        colour = np.array([int(text[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        grey = colour.mean()
        colour -= grey
        return tuple(max(grey, 60) + colour * min(1, 30 / max(np.abs(colour).max(), 1)))
    return NAMED.get(text)


def building_use(tags, area, eave, pitched, joined):
    """What a building's walls look like: by its tag, or else its size;
    `joined` if it is built against another."""
    tag = tags["building"]
    use = USE_OF.get(tag)
    if use is None:
        if area < 40 and eave < 4:
            use = SHED if pitched else PLAIN
        elif eave < 8 and area < 400 and tag != "apartments":
            use = HOUSE
        elif eave < 11 and area > 1500 and tag != "apartments":
            use = HALL
        elif joined and pitched and eave > 8:
            use = OLD_TOWN
        elif area > 900 and tag not in ("apartments", "residential", "dormitory", "hotel"):
            use = OFFICE
        else:
            use = APARTMENT
    return use


# Roofs of tiles (sRGB): of concrete or slate, and of clay.
SLATE, CLAY = np.array([98, 95, 93]), np.array([142, 98, 82])


def roof_colour(imagery, px, py, pitched):
    """A roof's colour, by the imagery inside its footprint (its pixels').
    Small ones are blurred into the gardens around them, so a pitched one is of
    the tiles it is nearest to."""
    x0, y0 = int(px.min()), int(py.min())
    mask = polygon_mask(px - x0, py - y0, int(px.max()) + 1 - x0, int(py.max()) + 1 - y0)
    inside = imagery[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]][mask].astype(np.float32)
    if len(inside) == 0:
        inside = bilinear(imagery, px.mean(keepdims=True), py.mean(keepdims=True))
    # The darkest of it is in shadow.
    light = inside.sum(1)
    colour = inside[light >= np.median(light)].mean(0)
    grey = max(colour.mean(), 1)
    if pitched:
        warm = np.clip(((colour[0] - colour[1]) / grey + 0.03) / 0.12, 0, 1)
        return (SLATE + (CLAY - SLATE) * warm) * np.clip(grey / 165, 0.7, 1.1)
    # Neither black in shadow nor white in the sun.
    return np.clip(grey * 0.85, 70, 160) + (colour - grey) * 0.4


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


def als_scan(path, kind, lat, lon, tile, pixels):
    """The laser scan's ground (7) or surface (8) model over the box `tile`
    degrees (lat, lon) across from its south-west corner, heights top-down,
    cached at path."""
    url = (f"{ALS_WCS}?service=WCS&version=1.0.0&request=GetCoverage&coverage={kind}&crs=EPSG:4326&response_crs=EPSG:4326"
           f"&bbox={lon:.4f},{lat:.4f},{lon + tile[1]:.4f},{lat + tile[0]:.4f}&width={pixels[1]}&height={pixels[0]}&format=GeoTIFF")
    return read_tiff(fetch(url, path).read_bytes())


def als_tile(key, kind, ti, tj):
    """One of the buildings' scan tiles, and its (lat top, lon left)."""
    lat, lon = ti * ALS_TILE[0], tj * ALS_TILE[1]
    return als_scan(CACHE / "als" / f"{kind}-{ti}-{tj}.tif", kind, lat, lon, ALS_TILE, ALS_PIXELS), lat + ALS_TILE[0], lon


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
    # The walls that two buildings share, by their ends.
    walls = {}
    for lat, lon, _ in footprints:
        ends = [(round(a, 6), round(o, 6)) for a, o in zip(lat, lon)]
        for wall in {frozenset(pair) for pair in zip(ends, ends[1:])}:
            walls[wall] = walls.get(wall, 0) + 1
    records = []
    kinds = [0, 0]
    uses = [0] * 7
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
            ends = [(round(a, 6), round(o, 6)) for a, o in zip(lat, lon)]
            joined = any(walls[frozenset(pair)] > 1 for pair in zip(ends, ends[1:]))
            use = building_use(tags, area, eave, kind == 1, joined)
            uses[use] += 1
            mx, my = mercator(lat, lon, IMAGE_ZOOM)
            roof = tagged_colour(tags.get("roof:colour")) or roof_colour(imagery, mx - ox, my - oy, kind == 1)
            colours = WALL_COLOURS[use]
            wall = tagged_colour(tags.get("building:colour")) or colours[k * 7919 % 104729 % len(colours)]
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
            records.append(struct.pack(BUILDING_RECORD, len(ring), kind, use, *map(int, roof), *map(int, wall), eave, ridge, direction) + ring.tobytes())
        if done % 20 == 0:
            print(f"[buildings] {done + 1}/{len(by_tile)} scan tiles, {len(records)} buildings", flush=True)
    print(f"[buildings] {len(records)} buildings: {kinds[0]} flat, {kinds[1]} pitched; by use {uses}", flush=True)
    return b"BLDG" + struct.pack("<II", 2, len(records)) + b"".join(records)


# Streets: OpenStreetMap's ways (ODbL) as centre lines, which the game paves
# (flight_core::streets). Written as streets.bin: per street its points, type,
# flags and half the width of what is driven on; the points follow, in engine
# (x, z) and how high the street lies there, which on bridges is the game's to say.
STREET_HALF = FOREST_HALF
STREET_RECORD = "<HBBf"
TRACK, LANE, COUNTRY, VILLAGE, _, MOTORWAY = range(6)  # flight_core::streets::Kind
LIT, BRIDGE = 1, 2
# Per class, how wide one without a width or lanes is, metres.
STREET_WIDTHS = dict(
    motorway=10.2, trunk=8.5, primary=7.5, secondary=7.0, tertiary=6.5, motorway_link=5.5, trunk_link=5.5,
    primary_link=5.0, secondary_link=5.0, tertiary_link=5.0, unclassified=5.5, residential=5.5, living_street=5.0,
    pedestrian=5.0, service=3.5, track=3.0)
MAJOR = ("trunk", "primary", "secondary", "tertiary")
# Bends are rounded off from this far before to as far after, and the points no
# further apart than this, metres.
STREET_BEND = 15.0
STREET_CUT = 16.0
# Per type, over about how many metres a street evens out the ground's bumps.
STREET_EVEN = np.array([12.0, 30.0, 60.0, 50.0, 0.0, 110.0])
# How firmly the ground stays as surveyed against the streets' pull on it, and
# how far around the runway it stays for good.
GROUND_HOLD = 4.0
RUNWAY_CLEAR = 300.0


def number(text):
    try:
        return float(text.replace(",", ".").removesuffix("m").strip())
    except ValueError:
        return None


def street_type(tags):
    """A way's (type, flags, half width, whether it runs one way), or none for
    one that is not a street to pave."""
    road = tags["highway"]
    if tags.get("area") == "yes" or tags.get("tunnel", "no") != "no" or tags.get("covered") == "yes":
        return None
    if tags.get("service") in ("driveway", "parking_aisle", "drive-through"):
        return None
    one_way = road == "motorway" or tags.get("oneway") in ("yes", "1", "true") or tags.get("junction") == "roundabout"
    speed = number(tags.get("maxspeed", ""))
    town = tags.get("lit") == "yes" or tags.get("sidewalk") in ("both", "left", "right") or (speed is not None and speed <= 50)
    if road == "track":
        kind = TRACK
    elif road == "motorway" or (road == "trunk" and one_way):
        kind = MOTORWAY
    elif one_way or road.endswith("_link"):
        kind = LANE
    elif road in MAJOR:
        kind = VILLAGE if town else COUNTRY
    else:
        kind = VILLAGE if tags.get("sidewalk") == "both" else LANE
    lanes = number(tags.get("lanes", ""))
    width = number(tags.get("width", ""))
    if width is None:
        # A motorway's lanes, with its shoulder and the margin on the left.
        width = STREET_WIDTHS[road] if lanes is None else lanes * 3.6 + 3.0 if kind == MOTORWAY else max(lanes * 3.0, 3.5)
    flags = (LIT if tags.get("lit") == "yes" else 0) | (BRIDGE if tags.get("bridge", "no") != "no" else 0)
    return kind, flags, min(max(width, 2.5), 18.0) / 2, one_way


def chained(ways):
    """Ways [(key, one way, node ids)] with those that go on as each other,
    alike in their key, joined end to end."""
    ways = dict(enumerate(ways))
    ends = {}
    for i, (key, _, nodes) in ways.items():
        for node in {nodes[0], nodes[-1]}:
            ends.setdefault((key, node), set()).add(i)
    for (key, node), members in sorted(ends.items(), key=lambda item: str(item[0])):
        if len(members) != 2:
            continue
        i, j = sorted(members)
        (_, one_way, a), (_, _, b) = ways[i], ways[j]
        if a[0] == a[-1] or b[0] == b[-1]:
            continue
        # Two ways that meet only to run back over each other stay apart.
        if set(a[1:-1] + [a[0], a[-1]]) & set(b) != {node}:
            continue
        if one_way:
            if a[-1] != node:
                i, j, a, b = j, i, b, a
            if a[-1] != node or b[0] != node:
                continue
        else:
            a = a if a[-1] == node else a[::-1]
            b = b if b[0] == node else b[::-1]
        ways[i] = (key, one_way, a + b[1:])
        del ways[j]
        far = ends[(key, b[-1])]
        far.discard(j)
        far.add(i)
        members.clear()
    return list(ways.values())


def rounded(points, held):
    """`points` with their bends rounded off, but for those `held`, and cut
    finely."""
    bends = [points[:1]]
    for a, corner, b, hold in zip(points, points[1:], points[2:], held[1:]):
        before, after = corner - a, b - corner
        lengths = np.hypot(*before), np.hypot(*after)
        turn = math.acos(np.clip(before @ after / (lengths[0] * lengths[1]), -1, 1))
        if hold or turn < 0.06:
            bends.append(corner[None])
            continue
        reach = min(STREET_BEND, lengths[0] / 2, lengths[1] / 2)
        a, b = corner - before / lengths[0] * reach, corner + after / lengths[1] * reach
        t = np.linspace(0, 1, min(math.ceil(turn / 0.15), 8) + 1)[:, None]
        bends.append(a * (1 - t) ** 2 + corner * 2 * t * (1 - t) + b * t ** 2)
    points = np.concatenate(bends + [points[-1:]])
    cut = [a + (b - a) * np.arange(parts)[:, None] / parts for a, b in zip(points, points[1:])
           for parts in [max(1, math.ceil(np.hypot(*(b - a)) / STREET_CUT))]]
    points = np.concatenate(cut + [points[-1:]]).astype("<f4")
    # Halfway between two bends, both may have the same point.
    return points[np.concatenate([[True], np.hypot(*np.diff(points, axis=0).T) > 0.1])]


def conjugate_gradients(apply, rhs, diagonal, least, attempts=2000):
    """x where apply(x) = rhs, to within `least` of its last step."""
    x = np.zeros_like(rhs)
    rest, step = rhs.copy(), rhs / diagonal
    size = rest @ step
    for _ in range(attempts):
        if np.abs(rest / diagonal).max() < least:
            return x
        pushed = apply(step)
        share = size / (step @ pushed)
        x += share * step
        rest -= share * pushed
        size, before = rest @ (rest / diagonal), size
        step = rest / diagonal + size / before * step
    raise RuntimeError("the streets' heights do not settle")


def graded(place, grid, lines):
    """How high the streets `lines` [(type, bridge, points)] lie at each of
    their points: evenly, as they are built, not over every bump. And the ground
    `grid` brought closer to that, as far as its samples can."""
    n = grid.shape[0]
    points, index = np.unique(np.concatenate([line for _, _, line in lines]), axis=0, return_inverse=True)
    index = index.ravel()
    starts = np.cumsum([0] + [len(line) for _, _, line in lines])
    ends = np.array([(a, b, kind) for (kind, bridge, _), first, last in zip(lines, starts, starts[1:]) if not bridge
                     for a, b in zip(index[first:last], index[first + 1:last]) if a != b])
    a, b, kind = ends.T
    count = len(points)
    away = np.hypot(*(points[a] - points[b]).T)
    # Each point stands for the street halfway to those beside it.
    mass = np.bincount(a, away / 2, count) + np.bincount(b, away / 2, count)
    lone = mass == 0
    mass[lone] = 1.0
    pull = STREET_EVEN[kind] ** 2 / away

    # The samples a point's height is of, and their shares: see
    # cheet_core::terrain::Terrain::height.
    at = np.clip((points.astype(float) + place.half) / STEP, 0, n - 1.001)
    cell = at.astype(int)
    (u, v), (column, row) = (at - cell).T, cell.T
    upper = v >= u
    samples = np.stack([row * n + column, row * n + column + 1, (row + 1) * n + column, (row + 1) * n + column + 1], 1)
    shares = np.stack([np.where(upper, 1 - v, 1 - u), np.where(upper, 0, u - v), np.where(upper, v - u, 0), np.where(upper, u, v)], 1)
    ground = grid.astype(float).ravel()
    over = lambda heights: (heights[samples] * shares).sum(1)
    onto = lambda values: np.bincount(samples.ravel(), (shares * (mass * values)[:, None]).ravel(), n * n)

    def even(heights):
        flow = lambda x: pull * (x[a] - x[b])
        apply = lambda x: mass * x + np.bincount(a, flow(x), count) - np.bincount(b, flow(x), count)
        diagonal = mass + np.bincount(a, pull, count) + np.bincount(b, pull, count)
        return heights + conjugate_gradients(apply, mass * heights - apply(heights), diagonal, 1e-3)

    x, z = np.meshgrid(np.arange(n) * STEP - place.half, np.arange(n) * STEP - place.half)
    z = z - RUNWAY_CENTER_Z
    free = ((np.abs(x) > RUNWAY_CLEAR) | (np.abs(z) > place.length / 2 + RUNWAY_CLEAR)).ravel()
    before = ground.copy()
    diagonal = np.bincount(samples.ravel(), (shares ** 2 * mass[:, None]).ravel(), n * n) + GROUND_HOLD
    for _ in range(4):
        short = np.where(lone, 0, even(over(ground)) - over(ground))
        ground += conjugate_gradients(lambda x: free * onto(over(x)) + GROUND_HOLD * x, free * onto(short), diagonal, 1e-3)
    ground = ground.astype("<f4")
    heights = even(over(ground.astype(float)))
    moved, off = np.abs(ground - before), (over(ground.astype(float)) - heights)[~lone]
    print(f"[streets] the ground moved by up to {moved.max():.1f} m, by {np.percentile(moved[moved > 0.1], 95):.1f} m at most in 95% of where it did; "
          f"it lies {np.percentile(off, 99):.1f} m over to {-np.percentile(off, 1):.1f} m under the streets in 98% of places", flush=True)
    each = [heights[index[first:last]].astype("<f4") for first, last in zip(starts, starts[1:])]
    return each, ground.reshape(n, n)


def streets(place, grid):
    """streets.bin, from the ways within STREET_HALF, and the ground `grid`
    graded for them."""
    h = STREET_HALF
    lat, lon = place.lat_lon(np.array([-h, h, -h, h]), np.array([-h, -h, h, h]))
    la, lo = np.linspace(lat.min(), lat.max(), 4), np.linspace(lon.min(), lon.max(), 4)
    classes = "|".join(STREET_WIDTHS)
    found = {}
    for i in range(3):
        for j in range(3):
            bbox = f"{la[i]:.5f},{lo[j]:.5f},{la[i + 1]:.5f},{lo[j + 1]:.5f}"
            query = f'[out:json][timeout:180];way[highway~"^({classes})$"]({bbox});out body geom;'
            for way in overpass(query, CACHE / "osm" / f"{place.key}-streets-{i}-{j}.json", "streets"):
                found[way["id"]] = way
    at, ways = {}, []
    for way in found.values():
        paved = street_type(way["tags"])
        if paved is None:
            continue
        kind, flags, half, one_way = paved
        x, z = engine_xz(place, np.array([p["lat"] for p in way["geometry"]]), np.array([p["lon"] for p in way["geometry"]]))
        at.update(zip(way["nodes"], zip(x, z)))
        # Only its runs inside the square.
        run = []
        for node, inside in zip(way["nodes"] + [None], [*((np.abs(x) < h) & (np.abs(z) < h)), False]):
            # Nor does a street double back on itself.
            if inside and node not in run[-2:]:
                run.append(node)
                continue
            if len(run) > 1:
                ways.append(((kind, flags, half), one_way, run))
            run = [run[-1], node] if inside and run[-1] != node else []
    ways = chained(ways)
    met = {}
    for node in (node for _, _, nodes in ways for node in nodes):
        met[node] = met.get(node, 0) + 1
    lines = []
    for (kind, flags, half), _, nodes in ways:
        points = np.array([at[node] for node in nodes])
        # One this short is lost in what it joins.
        if np.hypot(*np.diff(points, axis=0).T).sum() >= 1.0:
            lines.append((kind, flags, half, rounded(points, [met[node] > 1 for node in nodes])))
    heights, grid = graded(place, grid, [(kind, flags & BRIDGE, points) for kind, flags, _, points in lines])
    records = [struct.pack(STREET_RECORD, len(points), kind, flags, half) + np.column_stack([points, height]).astype("<f4").tobytes()
               for (kind, flags, half, points), height in zip(lines, heights)]
    print(f"[streets] {len(found)} ways, {len(records)} streets", flush=True)
    return b"STRT" + struct.pack("<II", 3, len(records)) + b"".join(records), grid


def streets_only(key):
    """Remake only streets.bin, and heights.bin, graded for them."""
    places = json.loads((ROOT / "tools" / "places.json").read_text(encoding="utf-8-sig"))
    place = Place(key, places[key])
    out = ROOT / "assets" / "terrain" / key
    grid, _ = heights(place)
    laid, grid = streets(place, grid)
    (out / "streets.bin").write_bytes(laid)
    (out / "heights.bin").write_bytes(grid.tobytes())
    print(f"[done] {out / 'streets.bin'}, {out / 'heights.bin'}", flush=True)


def buildings_only(key):
    """Remake only buildings.bin."""
    places = json.loads((ROOT / "tools" / "places.json").read_text(encoding="utf-8-sig"))
    place = Place(key, places[key])
    out = ROOT / "assets" / "terrain" / key
    imagery, ox, oy = mosaic(place, IMAGE_ZOOM, IMAGE_URL, "imagery", raw=False)
    (out / "buildings.bin").write_bytes(buildings(place, imagery, ox, oy))
    print(f"[done] {out / 'buildings.bin'}", flush=True)


def forest_only(key):
    """Remake only forest.bin, around buildings.bin."""
    places = json.loads((ROOT / "tools" / "places.json").read_text(encoding="utf-8-sig"))
    out = ROOT / "assets" / "terrain" / key
    (out / "forest.bin").write_bytes(forest_map(Place(key, places[key]), (out / "buildings.bin").read_bytes()).tobytes())
    print(f"[done] {out / 'forest.bin'}", flush=True)


def relief_only(key):
    """Remake only relief.bin, around forest.bin."""
    places = json.loads((ROOT / "tools" / "places.json").read_text(encoding="utf-8-sig"))
    out = ROOT / "assets" / "terrain" / key
    n = int(round(2 * FOREST_HALF / FOREST_CELL))
    forest = np.frombuffer((out / "forest.bin").read_bytes(), np.uint8).reshape(n, n)
    (out / "relief.bin").write_bytes(relief(Place(key, places[key]), forest).tobytes())
    info = json.loads((out / "place.json").read_text())
    info["relief"] = dict(cell=RELIEF_CELL)
    (out / "place.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"[done] {out / 'relief.bin'}", flush=True)


def main():
    key = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "innsbruck"
    if "--water" in sys.argv:
        return water_only(key)
    if "--forest" in sys.argv:
        return forest_only(key)
    if "--relief" in sys.argv:
        return relief_only(key)
    if "--streets" in sys.argv:
        return streets_only(key)
    if "--buildings" in sys.argv:
        return buildings_only(key)
    places = json.loads((ROOT / "tools" / "places.json").read_text(encoding="utf-8-sig"))
    place = Place(key, places[key])
    out = ROOT / "assets" / "terrain" / key
    out.mkdir(parents=True, exist_ok=True)

    grid, elevation = heights(place)
    n = grid.shape[0]
    laid, grid = streets(place, grid)
    (out / "streets.bin").write_bytes(laid)
    (out / "heights.bin").write_bytes(grid.tobytes())
    (out / "place.json").write_text(json.dumps(dict(
        name=places[key]["name"], lat=place.lat, lon=place.lon,
        heading=places[key]["heading"], size=n, step=STEP, half_extent=place.half,
        elevation=elevation, tiles=dict(levels=TILE_LEVELS, cells=TILE_CELLS)), indent=2) + "\n")

    dx0, dx1, dz0, dz1 = detail_area(place)
    imagery, ox, oy = mosaic(place, IMAGE_ZOOM, IMAGE_URL, "imagery", raw=False)
    assert (n - 1) % (TILE_CELLS << (TILE_LEVELS - 1)) == 0, "the height grid must split into whole tiles"
    (out / "water.bin").write_bytes(water_map(place, imagery, ox, oy).tobytes())

    info = json.loads((out / "place.json").read_text())
    info["detail_area"] = [dx0, dz0, dx1, dz1]
    info["forest"] = dict(half_extent=FOREST_HALF, cell=FOREST_CELL)
    info["water"] = dict(half_extent=FOREST_HALF, cell=WATER_CELL)
    info["relief"] = dict(cell=RELIEF_CELL)
    (out / "place.json").write_text(json.dumps(info, indent=2) + "\n")
    # Late, as the slowest: Overpass takes minutes a query.
    (out / "buildings.bin").write_bytes(buildings(place, imagery, ox, oy))
    forest = forest_map(place, (out / "buildings.bin").read_bytes())
    (out / "forest.bin").write_bytes(forest.tobytes())
    (out / "relief.bin").write_bytes(relief(place, forest).tobytes())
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
