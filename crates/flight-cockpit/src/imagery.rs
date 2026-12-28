//! Aerial imagery of a real place, from basemap.at, Austria's official base
//! map (CC BY 4.0, credited as "basemap.at"): as the map's own tiles, of the zoom
//! level as sharp as what they are for, and read in the engine's coordinates. A
//! desktop downloads a place's once; a browser fetches each as it comes to it.
use crate::geometry::{RUNWAY_FAR_Z, RUNWAY_NEAR_Z};
use crate::land::{IMAGED, SHAPED, SHARP_TEXTURE, TEXTURE};
use crate::tiles::Tile;
use flight_core::files;
use flight_core::streets::Network;
use flight_core::terrain::place;
use glam::Vec2;
#[cfg(not(target_arch = "wasm32"))]
use std::fmt::Write as _;
#[cfg(not(target_arch = "wasm32"))]
use std::hash::{DefaultHasher, Hash, Hasher};
#[cfg(not(target_arch = "wasm32"))]
use std::io::Write as _;
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::process::{Command, Stdio};

const SERVER: &str = "https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857";
const CACHE: &str = "assets/terrain/cache/basemap";
/// The pictures made from the tiles, RGB as they are in memory.
#[cfg(not(target_arch = "wasm32"))]
const PICTURES: &str = "assets/terrain/cache/pictures";
/// Tiles one curl fetches; an interrupted download keeps the ones before.
#[cfg(not(target_arch = "wasm32"))]
const BATCH: usize = 100;
/// The sharpest zoom level of the whole place, about 3 m a pixel, and of the
/// airport. Each one before has pixels twice as wide.
const PLACE_ZOOM: u32 = 15;
const DETAIL_ZOOM: u32 = 18;
/// The picture of the whole place in reflections, pixels square: half as sharp
/// as the largest tile's.
const REFLECTED: usize = TEXTURE / 2;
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
/// Whole squares of a picture this wide at most, metres, are found to lie clear
/// of all streets, from their middle: the network knows streets that far off.
const CLEAR: f32 = 16.0;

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

/// The zoom level of the whole place as sharp as the pictures of tiles of `size`.
fn place_zoom(size: usize) -> u32 {
    PLACE_ZOOM - size.saturating_sub(IMAGED) as u32
}

/// The map's tiles over `area`: where each is downloaded from, and the file it
/// goes to.
fn map_tiles(site: Site, area: Area, zoom: u32) -> impl Iterator<Item = (String, PathBuf)> {
    let [left, right, top, bottom] = site.tiles(area, zoom);
    (top..=bottom).flat_map(move |y| (left..=right).map(move |x| (format!("{SERVER}/{zoom}/{y}/{x}.jpeg"), Path::new(CACHE).join(tile_name(zoom, x, y)))))
}

/// Those the place in `dir` needs and the cache lacks.
#[cfg(not(target_arch = "wasm32"))]
fn missing(dir: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let file = dir.join("place.json");
    let info: serde_json::Value = serde_json::from_slice(&files::read(&file)?).map_err(|e| format!("{}: {e}", file.display()))?;
    let site = Site::new(&info)?;
    let (whole, sharp) = areas(&info)?;
    let coarsest = place_zoom(Tile::spanning(whole[2] - whole[0])) - 1;
    let levels = (coarsest..=PLACE_ZOOM).map(|zoom| (whole, zoom)).chain((0..=SHAPED as u32).map(|size| (sharp, DETAIL_ZOOM - size)));
    Ok(levels.flat_map(|(area, zoom)| map_tiles(site, area, zoom)).filter(|(_, file)| !files::exists(file)).collect())
}

/// Downloads what is [`missing`]. Each tile is put there whole or not at all, so
/// a download broken off goes on from there. `progress` hears how many are
/// there, of how many that were missing.
#[cfg(not(target_arch = "wasm32"))]
pub fn download(dir: &Path, progress: impl Fn(usize, usize)) -> Result<(), String> {
    let missing = missing(dir)?;
    std::fs::create_dir_all(CACHE).map_err(|e| format!("{CACHE}: {e}"))?;
    for (i, batch) in missing.chunks(BATCH).enumerate() {
        progress(i * BATCH, missing.len());
        fetch(batch)?;
    }
    Ok(())
}

/// By the system's curl, which macOS and Windows both have. It gives up on a
/// server that stalls for half a minute.
#[cfg(not(target_arch = "wasm32"))]
fn fetch(tiles: &[(String, PathBuf)]) -> Result<(), String> {
    // Under this process's own names until they are whole.
    let part = |file: &Path| file.with_extension(format!("{}.part", std::process::id()));
    let mut config = String::new();
    for (url, file) in tiles {
        writeln!(config, "url = \"{url}\"\noutput = \"{}\"", part(file).display()).expect("a string takes any text");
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
    for (_, file) in tiles {
        std::fs::rename(part(file), file).map_err(|e| format!("{}: {e}", file.display()))?;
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

    /// As the renderer takes it: RGBA.
    pub fn rgba(&self) -> Vec<u8> {
        self.pixels.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect()
    }
}

/// A picture to be made of the ground from above, its first row at z0.
pub struct Shot {
    site: Site,
    zoom: u32,
    /// The map's tiles it is made from lie over this.
    around: Area,
    area: Area,
    /// Pixels square.
    size: usize,
    /// Those drawn over it, without which it is made.
    streets: Option<&'static Network>,
}

impl Shot {
    /// The map's tiles it is made from: where each is downloaded from, and the
    /// file it is read as.
    pub fn tiles(&self) -> impl Iterator<Item = (String, PathBuf)> {
        map_tiles(self.site, self.around, self.zoom)
    }

    /// Made of the map's tiles, as `read` has them.
    pub fn develop(&self, read: impl Fn(&Path) -> Result<Vec<u8>, String>) -> Result<Picture, String> {
        Ok(Tiles::open(self.site, self.around, self.zoom, read)?.picture(self.area, self.size, self.streets))
    }

    /// Made once from the downloaded tiles, and read from disk from then on.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn picture(&self) -> Result<Picture, String> {
        // Named by all it is made from, so a place moved or cut up otherwise
        // gets pictures of its own.
        let Self { site: Site { lat, lon, heading }, zoom, area: [x0, z0, x1, z1], size, streets, .. } = *self;
        let folder = Path::new(PICTURES).join(format!("{lat}_{lon}_{heading}"));
        let file = folder.join(format!("{zoom}_{x0}_{z0}_{x1}_{z1}_{size}x1{}.rgb", streets.map_or(String::new(), |streets| format!("_{:x}", fingerprint(streets)))));
        if files::exists(&file) {
            let pixels = files::read(&file)?;
            if pixels.len() != size * size * 3 {
                return Err(format!("{}: not {size} pixels square", file.display()));
            }
            return Ok(Picture { width: size, height: size, pixels });
        }
        let picture = self.develop(files::read)?;
        let fail = |e: std::io::Error| format!("{}: {e}", file.display());
        std::fs::create_dir_all(&folder).map_err(fail)?;
        // Under this process's own name until it is whole.
        let part = file.with_extension(format!("{}.part", std::process::id()));
        std::fs::write(&part, &picture.pixels).map_err(fail)?;
        std::fs::rename(&part, &file).map_err(fail)?;
        Ok(picture)
    }

    /// Made from the tiles the page has fetched. It has nowhere to keep it.
    #[cfg(target_arch = "wasm32")]
    pub fn picture(&self) -> Result<Picture, String> {
        self.develop(files::read)
    }
}

/// The pictures of the open place's ground, which are made without the GPU: in
/// a browser by workers (see `builders`).
pub struct Photographs {
    site: Site,
    whole: Area,
    /// The square around the airport, which there is sharper imagery of.
    sharp: Area,
}

impl Photographs {
    /// By the open place's place.json.
    pub fn new(info: &serde_json::Value) -> Result<Self, String> {
        let (whole, sharp) = areas(info)?;
        Ok(Self { site: Site::new(info)?, whole, sharp })
    }

    pub fn tile(&self, tile: Tile) -> Shot {
        let area = tile.area(&place().ground);
        let [x0, z0, x1, z1] = self.sharp;
        // The tiles up to the size the sharp imagery is cut by lie all inside it
        // or all outside.
        let inside = area[0] >= x0 && area[1] >= z0 && area[2] <= x1 && area[3] <= z1;
        let streets = crate::streets::level(tile.size).map(|_| &place().streets);
        if tile.size <= SHAPED && inside {
            self.shot(DETAIL_ZOOM - tile.size as u32, self.sharp, area, SHARP_TEXTURE, streets)
        } else {
            // As sharp as the imagery is, but no larger than TEXTURE.
            self.shot(place_zoom(tile.size), self.whole, area, TEXTURE >> IMAGED.saturating_sub(tile.size), streets)
        }
    }

    /// The whole place, for reflections.
    pub fn reflected(&self) -> Shot {
        self.shot(place_zoom(Tile::root(&place().ground).size) - 1, self.whole, self.whole, REFLECTED, None)
    }

    /// `area` from the imagery there is `within`.
    fn shot(&self, zoom: u32, within: Area, area: Area, size: usize, streets: Option<&'static Network>) -> Shot {
        let [x0, z0, x1, z1] = within;
        let around = [(area[0] - SEARCHED).max(x0), (area[1] - SEARCHED).max(z0), (area[2] + SEARCHED).min(x1), (area[3] + SEARCHED).min(z1)];
        Shot { site: self.site, zoom, around, area, size, streets }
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
    fn open(site: Site, area: Area, zoom: u32, read: impl Fn(&Path) -> Result<Vec<u8>, String>) -> Result<Self, String> {
        let [left, right, top, bottom] = site.tiles(area, zoom);
        let (width, height) = ((right - left + 1) * TILE, (bottom - top + 1) * TILE);
        let mut pixels = vec![0; width * height * 3];
        for y in top..=bottom {
            for x in left..=right {
                let path = Path::new(CACHE).join(tile_name(zoom, x, y));
                let tile = decode(&path, &read(&path)?)?;
                for (row, line) in tile.chunks_exact(TILE * 3).enumerate() {
                    let at = (((y - top) * TILE + row) * width + (x - left) * TILE) * 3;
                    pixels[at..at + TILE * 3].copy_from_slice(line);
                }
            }
        }
        Ok(Self { site, zoom, picture: Picture { width, height, pixels }, corner: ((left * TILE) as f64, (top * TILE) as f64) })
    }

    /// See [`Shot`].
    fn picture(&self, area: Area, size: usize, streets: Option<&Network>) -> Picture {
        let [x0, z0, x1, z1] = area.map(f64::from);
        let mut pixels = vec![0; size * size * 3];
        let metres = (x1 - x0) as f32 / size as f32;
        let square = ((CLEAR / metres) as usize).clamp(1, size);
        let place = |column: f64, row: f64| Vec2::new((x0 + column / size as f64 * (x1 - x0)) as f32, (z0 + row / size as f64 * (z1 - z0)) as f32);
        // Nearer than that to its middle, a street may show somewhere in one.
        let near = GHOSTS[1] + square as f32 * metres * std::f32::consts::FRAC_1_SQRT_2;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let band = size.div_ceil(threads).next_multiple_of(square);
        crate::builders::together(pixels.chunks_mut(band * size * 3).enumerate().map(|(n, rows)| {
            move || {
                for (m, rows) in rows.chunks_mut(square * size * 3).enumerate() {
                    let first = n * band + m * square;
                    // Per square across, the streets that may show in it.
                    let showing: Vec<Option<&Network>> = (0..size.div_ceil(square))
                        .map(|across| {
                            let middle = place((across as f64 + 0.5) * square as f64, first as f64 + square as f64 * 0.5);
                            streets.filter(|streets| nearest(streets, middle).is_some_and(|(away, _)| away < near))
                        })
                        .collect();
                    for (i, pixel) in rows.chunks_exact_mut(3).enumerate() {
                        let (column, row) = (i % size, first + i / size);
                        let at = place(column as f64 + 0.5, row as f64 + 0.5);
                        let color = showing[column / square].map_or_else(|| self.color(at), |streets| self.cleared(at, streets));
                        pixel.copy_from_slice(&color.map(|v| v as u8));
                    }
                }
            }
        }));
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
        let Some((away, middle)) = nearest(streets, at).filter(|(away, _)| *away < GHOSTS[1]) else { return color };
        let out = (at - Vec2::from_array(middle)).normalize_or(Vec2::X);
        // On its own side of the street, or else across it.
        let clear = |way: Vec2| {
            let mut step = 1;
            while step <= SEARCHED as usize * 2 {
                let at = at + way * (step as f32 * 0.5);
                let Some((away, _)) = nearest(streets, at).filter(|(away, _)| *away < BEYOND) else { return Some(at) };
                // It takes at least as far as that lacks.
                step += (((BEYOND - away) * 2.0).ceil() as usize).max(1);
            }
            None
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

/// How far off the nearest of `streets` on the ground is, and where its middle.
fn nearest(streets: &Network, at: Vec2) -> Option<(f32, [f32; 2])> {
    streets.nearest(at.to_array(), |street| !streets.streets[street].bridge)
}

/// Tells networks of streets that lie otherwise apart.
#[cfg(not(target_arch = "wasm32"))]
fn fingerprint(streets: &Network) -> u64 {
    let mut hasher = DefaultHasher::new();
    for street in &streets.streets {
        (street.bridge, street.carriage.to_bits(), street.points.len()).hash(&mut hasher);
        street.points.iter().flatten().for_each(|v| v.to_bits().hash(&mut hasher));
    }
    hasher.finish()
}

/// A downloaded tile's RGB pixels.
fn decode(path: &Path, file: &[u8]) -> Result<Vec<u8>, String> {
    let fail = |e: String| format!("{}: {e}", path.display());
    let mut decoder = jpeg_decoder::Decoder::new(file);
    let pixels = decoder.decode().map_err(|e| fail(e.to_string()))?;
    let info = decoder.info().expect("a decoded picture has its header");
    if (usize::from(info.width), usize::from(info.height), info.pixel_format) != (TILE, TILE, jpeg_decoder::PixelFormat::RGB24) {
        return Err(fail(format!("not a {TILE} pixel colour tile")));
    }
    Ok(pixels)
}
