//! Aerial imagery of a real place, from basemap.at, Austria's official base
//! map (CC BY 4.0, credited as "basemap.at"): downloaded once, as the map's
//! own tiles, and read in the engine's coordinates.
use crate::geometry::{RUNWAY_FAR_Z, RUNWAY_NEAR_Z};
use flight_core::streets::Network;
use glam::Vec2;
use std::fmt::Write as _;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const SERVER: &str = "https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857";
const CACHE: &str = "assets/terrain/cache/basemap";
/// The pictures made from the tiles, RGB as they are in memory.
const PICTURES: &str = "assets/terrain/cache/pictures";
/// Tiles one curl fetches; an interrupted download keeps the ones before.
const BATCH: usize = 100;
/// The whole place's zoom level, about 3 m a pixel, and the airport's.
pub const PLACE_ZOOM: u32 = 15;
pub const DETAIL_ZOOM: u32 = 18;
/// A map tile's side, pixels.
const TILE: usize = 256;
const EARTH: f64 = 6_378_137.0;

/// The photographed streets lie beside the drawn ones by up to some metres. So
/// far past what is driven on they are painted over, less and less between the
/// two, with what lies `BEYOND` or further.
const GHOSTS: [f32; 2] = [4.5, 7.0];
const BEYOND: f32 = 7.5;
/// How far off that is looked for, metres.
const SEARCHED: f32 = 26.0;

/// A rectangle of the engine's ground: x0, z0, x1, z1.
pub type Area = [f32; 4];

/// Where on Earth a place lies, as tools/fetch_terrain.py has it.
#[derive(Clone, Copy)]
pub struct Site {
    lat: f64,
    lon: f64,
    /// The runway's heading, radians.
    heading: f64,
}

impl Site {
    /// From a place's place.json.
    pub fn new(info: &serde_json::Value) -> Result<Self, String> {
        let number = |key: &str| info[key].as_f64().ok_or(format!("place.json: no {key}"));
        Ok(Self { lat: number("lat")?, lon: number("lon")?, heading: number("heading")?.to_radians() })
    }

    /// Engine (x, z) to the map's pixel coordinates at `zoom` (Web Mercator).
    fn pixel(&self, x: f64, z: f64, zoom: u32) -> (f64, f64) {
        let along = f64::from(RUNWAY_NEAR_Z + RUNWAY_FAR_Z) / 2.0 - z;
        let (s, c) = self.heading.sin_cos();
        let (east, north) = (x * c + along * s, -x * s + along * c);
        let lat = self.lat.to_radians() + north / EARTH;
        let lon = self.lon + (east / (EARTH * self.lat.to_radians().cos())).to_degrees();
        let scale = TILE as f64 * f64::from(1u32 << zoom);
        let mercator = (lat.tan() + 1.0 / lat.cos()).ln();
        ((lon + 180.0) / 360.0 * scale, (1.0 - mercator / std::f64::consts::PI) / 2.0 * scale)
    }

    /// The map's tiles over `area`: the first and last column, and row.
    fn tiles(&self, area: Area, zoom: u32) -> [usize; 4] {
        let [x0, z0, x1, z1] = area.map(f64::from);
        let corners = [(x0, z0), (x1, z0), (x0, z1), (x1, z1)].map(|(x, z)| self.pixel(x, z, zoom));
        let tile = |v: f64| v as usize / TILE;
        let (mut left, mut right, mut top, mut bottom) = (usize::MAX, 0, usize::MAX, 0);
        for (x, y) in corners {
            (left, right) = (left.min(tile(x)), right.max(tile(x)));
            (top, bottom) = (top.min(tile(y)), bottom.max(tile(y)));
        }
        [left, right, top, bottom]
    }
}

fn tile_name(zoom: u32, x: usize, y: usize) -> String {
    format!("{zoom}-{y}-{x}.jpeg")
}

/// The whole place, and the sharp patches' rectangle around its airport.
pub fn areas(info: &serde_json::Value) -> Result<(Area, Area), String> {
    let half = info["half_extent"].as_f64().ok_or("place.json: no half_extent")? as f32;
    let mut detail = [0.0; 4];
    for (i, edge) in detail.iter_mut().enumerate() {
        *edge = info["detail_area"][i].as_f64().ok_or("place.json: no detail_area")? as f32;
    }
    Ok(([-half, -half, half, half], detail))
}

/// Downloads the tiles the place in `dir` needs and the cache lacks. Each is
/// put there whole or not at all, so a download broken off goes on from there.
/// `progress` hears how many are there, of how many that were missing.
pub fn download(dir: &Path, progress: impl Fn(usize, usize)) -> Result<(), String> {
    let file = dir.join("place.json");
    let info = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let info: serde_json::Value = serde_json::from_slice(&info).map_err(|e| format!("{}: {e}", file.display()))?;
    let site = Site::new(&info)?;
    let (place, detail) = areas(&info)?;
    let mut missing = Vec::new();
    for (area, zoom) in [(place, PLACE_ZOOM), (detail, DETAIL_ZOOM)] {
        let [left, right, top, bottom] = site.tiles(area, zoom);
        for y in top..=bottom {
            for x in left..=right {
                if !Path::new(CACHE).join(tile_name(zoom, x, y)).exists() {
                    missing.push((zoom, x, y));
                }
            }
        }
    }
    std::fs::create_dir_all(CACHE).map_err(|e| format!("{CACHE}: {e}"))?;
    for (i, batch) in missing.chunks(BATCH).enumerate() {
        progress(i * BATCH, missing.len());
        fetch(batch)?;
    }
    Ok(())
}

/// By the system's curl, which macOS and Windows both have. It gives up on a
/// server that stalls for half a minute.
fn fetch(tiles: &[(u32, usize, usize)]) -> Result<(), String> {
    // Under this process's own names until they are whole.
    let part = |name: &str| format!("{CACHE}/{name}.{}.part", std::process::id());
    let mut config = String::new();
    for &(zoom, x, y) in tiles {
        let part = part(&tile_name(zoom, x, y));
        writeln!(config, "url = \"{SERVER}/{zoom}/{y}/{x}.jpeg\"\noutput = \"{part}\"").expect("a string takes any text");
    }
    let mut curl = Command::new("curl")
        .args(["--fail", "--fail-early", "--silent", "--show-error", "--parallel", "--parallel-max", "8"])
        .args(["--retry", "3", "--connect-timeout", "10", "--speed-limit", "100", "--speed-time", "30", "--config", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("curl: {e}"))?;
    // Dropped once written, which ends curl's reading.
    curl.stdin.take().expect("curl's input is piped").write_all(config.as_bytes()).map_err(|e| format!("curl: {e}"))?;
    let output = curl.wait_with_output().map_err(|e| format!("curl: {e}"))?;
    if !output.status.success() {
        return Err(format!("{SERVER}: {}", String::from_utf8_lossy(&output.stderr).trim()));
    }
    for &(zoom, x, y) in tiles {
        let name = tile_name(zoom, x, y);
        std::fs::rename(part(&name), Path::new(CACHE).join(&name)).map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(())
}

/// A picture, top row first, RGB.
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl Picture {
    /// The colour at fractional pixel coordinates, between the pixels'
    /// centres; past the edge, the edge's.
    pub fn sample(&self, x: f64, y: f64) -> [f32; 3] {
        let x = (x - 0.5).clamp(0.0, self.width as f64 - 1.001);
        let y = (y - 0.5).clamp(0.0, self.height as f64 - 1.001);
        let (ix, iy) = (x as usize, y as usize);
        let (fx, fy) = ((x - ix as f64) as f32, (y - iy as f64) as f32);
        let at = |x: usize, y: usize, c: usize| f32::from(self.pixels[(y * self.width + x) * 3 + c]);
        std::array::from_fn(|c| {
            let top = at(ix, iy, c) * (1.0 - fx) + at(ix + 1, iy, c) * fx;
            let bottom = at(ix, iy + 1, c) * (1.0 - fx) + at(ix + 1, iy + 1, c) * fx;
            top * (1.0 - fy) + bottom * fy
        })
    }

    /// Averaged down to one pixel for every `block` by `block`, as light, as
    /// the renderer's own smaller copies of a texture are.
    pub fn shrunk(&self, block: usize) -> Self {
        let linear: Vec<f32> = (0..256).map(|v| (v as f32 / 255.0).powf(2.2)).collect();
        let (width, height) = (self.width / block, self.height / block);
        let mut pixels = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                for c in 0..3 {
                    let sum: f32 = (0..block * block)
                        .map(|i| linear[usize::from(self.pixels[((y * block + i / block) * self.width + x * block + i % block) * 3 + c])])
                        .sum();
                    pixels.push(((sum / (block * block) as f32).powf(1.0 / 2.2) * 255.0).round() as u8);
                }
            }
        }
        Self { width, height, pixels }
    }

    /// As the renderer takes it: RGBA.
    pub fn rgba(&self) -> Vec<u8> {
        self.pixels.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect()
    }
}

/// A site's imagery at a zoom level of the map. Each picture of it is made
/// once, from the downloaded tiles, and read from disk from then on.
pub struct Imagery {
    pub site: Site,
    pub zoom: u32,
    /// All there is of it.
    pub area: Area,
}

impl Imagery {
    /// `area` seen from above, `size` pixels square, its first row at z0, each
    /// pixel the mean of `block` by `block`. Around `streets`, which are drawn
    /// over it, without those in it.
    pub fn picture(&self, area: Area, size: usize, block: usize, streets: Option<&Network>) -> Result<Picture, String> {
        // Named by all it is made from, so a place moved or cut up otherwise
        // gets pictures of its own.
        let Site { lat, lon, heading } = self.site;
        let folder = Path::new(PICTURES).join(format!("{lat}_{lon}_{heading}"));
        let [x0, z0, x1, z1] = area;
        let file = folder.join(format!("{}_{x0}_{z0}_{x1}_{z1}_{size}x{block}{}.rgb", self.zoom, streets.map_or(String::new(), |streets| format!("_{:x}", fingerprint(streets)))));
        let fail = |e: std::io::Error| format!("{}: {e}", file.display());
        if file.exists() {
            let pixels = std::fs::read(&file).map_err(fail)?;
            if pixels.len() != size * size * 3 {
                return Err(format!("{}: not {size} pixels square", file.display()));
            }
            return Ok(Picture { width: size, height: size, pixels });
        }
        let picture = {
            let around = [area[0] - SEARCHED, area[1] - SEARCHED, area[2] + SEARCHED, area[3] + SEARCHED];
            let [x0, z0, x1, z1] = self.area;
            let around = [around[0].max(x0), around[1].max(z0), around[2].min(x1), around[3].min(z1)];
            Tiles::open(self.site, around, self.zoom)?.picture(area, size * block, streets)
        }.shrunk(block);
        std::fs::create_dir_all(&folder).map_err(fail)?;
        // Under this process's own name until it is whole.
        let part = file.with_extension(format!("{}.part", std::process::id()));
        std::fs::write(&part, &picture.pixels).map_err(fail)?;
        std::fs::rename(&part, &file).map_err(fail)?;
        Ok(picture)
    }
}

/// The downloaded tiles over an area, stitched.
struct Tiles {
    site: Site,
    zoom: u32,
    picture: Picture,
    /// The picture's top left corner in the map's pixel coordinates.
    corner: (f64, f64),
}

impl Tiles {
    fn open(site: Site, area: Area, zoom: u32) -> Result<Self, String> {
        let [left, right, top, bottom] = site.tiles(area, zoom);
        let (width, height) = ((right - left + 1) * TILE, (bottom - top + 1) * TILE);
        let mut pixels = vec![0; width * height * 3];
        for y in top..=bottom {
            for x in left..=right {
                let tile = decode(&Path::new(CACHE).join(tile_name(zoom, x, y)))?;
                for (row, line) in tile.chunks_exact(TILE * 3).enumerate() {
                    let at = (((y - top) * TILE + row) * width + (x - left) * TILE) * 3;
                    pixels[at..at + TILE * 3].copy_from_slice(line);
                }
            }
        }
        Ok(Self { site, zoom, picture: Picture { width, height, pixels }, corner: ((left * TILE) as f64, (top * TILE) as f64) })
    }

    /// See [`Imagery::picture`].
    fn picture(&self, area: Area, size: usize, streets: Option<&Network>) -> Picture {
        let [x0, z0, x1, z1] = area.map(f64::from);
        let mut pixels = vec![0; size * size * 3];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let band = size.div_ceil(threads);
        std::thread::scope(|scope| {
            for (n, rows) in pixels.chunks_mut(band * size * 3).enumerate() {
                scope.spawn(move || {
                    for (i, pixel) in rows.chunks_exact_mut(3).enumerate() {
                        let (column, row) = (i % size, n * band + i / size);
                        let x = x0 + (column as f64 + 0.5) / size as f64 * (x1 - x0);
                        let z = z0 + (row as f64 + 0.5) / size as f64 * (z1 - z0);
                        let at = Vec2::new(x as f32, z as f32);
                        let color = streets.map_or_else(|| self.color(at), |streets| self.cleared(at, streets));
                        pixel.copy_from_slice(&color.map(|v| v as u8));
                    }
                });
            }
        });
        Picture { width: size, height: size, pixels }
    }

    fn color(&self, at: Vec2) -> [f32; 3] {
        let (x, y) = self.site.pixel(f64::from(at.x), f64::from(at.y), self.zoom);
        self.picture.sample(x - self.corner.0, y - self.corner.1)
    }

    /// The colour at `at`, or where a street in the picture shows beside one of
    /// `streets`, that of what grows beyond it.
    fn cleared(&self, at: Vec2, streets: &Network) -> [f32; 3] {
        let color = self.color(at);
        let nearest = |at: Vec2| streets.nearest(at.to_array(), |street| !streets.streets[street].bridge);
        let Some((away, middle)) = nearest(at).filter(|(away, _)| *away < GHOSTS[1]) else { return color };
        let out = (at - Vec2::from_array(middle)).normalize_or(Vec2::X);
        // On its own side of the street, or else across it.
        let clear = |way: Vec2| {
            (1..=SEARCHED as usize * 2).map(|step| at + way * (step as f32 * 0.5)).find(|&at| nearest(at).is_none_or(|(away, _)| away >= BEYOND))
        };
        let Some(beyond) = clear(out).or_else(|| clear(-out)) else { return color };
        let grown = self.color(beyond);
        // Only what is greener is painted over it: no roofs, and no fields.
        let green = |[r, g, b]: [f32; 3]| (g - (r + b) * 0.5) / (r + g + b + 1.0);
        let greener = ((green(grown) - green(color)) / 0.03).clamp(0.0, 1.0);
        let share = greener * ((GHOSTS[1] - away) / (GHOSTS[1] - GHOSTS[0])).clamp(0.0, 1.0);
        std::array::from_fn(|c| color[c] + (grown[c] - color[c]) * share)
    }
}

/// Tells networks of streets that lie otherwise apart.
fn fingerprint(streets: &Network) -> u64 {
    let mut hasher = DefaultHasher::new();
    for street in &streets.streets {
        (street.bridge, street.carriage.to_bits(), street.points.len()).hash(&mut hasher);
        street.points.iter().flatten().for_each(|v| v.to_bits().hash(&mut hasher));
    }
    hasher.finish()
}

/// A downloaded tile's RGB pixels.
fn decode(path: &PathBuf) -> Result<Vec<u8>, String> {
    let fail = |e: String| format!("{}: {e}", path.display());
    let file = std::fs::read(path).map_err(|e| fail(e.to_string()))?;
    let mut decoder = jpeg_decoder::Decoder::new(file.as_slice());
    let pixels = decoder.decode().map_err(|e| fail(e.to_string()))?;
    let info = decoder.info().expect("a decoded picture has its header");
    if (usize::from(info.width), usize::from(info.height), info.pixel_format) != (TILE, TILE, jpeg_decoder::PixelFormat::RGB24) {
        return Err(fail(format!("not a {TILE} pixel colour tile")));
    }
    Ok(pixels)
}
