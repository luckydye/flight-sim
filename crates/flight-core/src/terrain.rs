//! The ground: one height function the flight model lands on and the world
//! mesh is built from, so what you see is what the wheels touch.
//!
//! World metres, +X east, -Z north (the runway heading), Y up from the
//! airfield's elevation. The airfield and the land around it are flat; past
//! that, rolling farmland rises into hills, and mountains stand along the
//! north and west horizon. A lake lies south-east of the field.

use crate::scenery::{surveyed, Scene, ShareMap};
use crate::streets::Network;
use crate::water::Water;
use cheet_core::terrain::Terrain;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// The square the terrain covers, centred on the airfield: half its side.
pub const TERRAIN_HALF_EXTENT: f32 = 12_000.0;

/// The airfield's flat footprint (x and z ranges), and how far beyond it the
/// land takes to reach its full relief.
const FIELD_X: (f32, f32) = (-260.0, 320.0);
const FIELD_Z: (f32, f32) = (-1_700.0, 520.0);
const FIELD_BLEND: f32 = 900.0;

/// The lake: centre, radii, and its water surface below the airfield.
pub const LAKE_CENTER: (f32, f32) = (2_700.0, 2_400.0);
pub const LAKE_RADII: (f32, f32) = (620.0, 380.0);
pub const LAKE_LEVEL: f32 = -2.0;
const LAKE_DEPTH: f32 = 9.0;

/// Where the mountains' range is centred, and its width.
const RANGE_CENTER: (f32, f32) = (-4_500.0, -7_000.0);

/// The generated ground's grid, as the world mesh is cut.
pub const CELL: f32 = 100.0;

/// A real place's name, its ground, the water in it and what stands on it.
struct Place {
    name: String,
    ground: Arc<Terrain>,
    water: Water,
    streets: Network,
    scene: Scene,
}

static PLACE: OnceLock<Place> = OnceLock::new();

/// Makes the place in `dir` (a folder of assets/terrain, made by
/// tools/fetch_terrain.py) the ground for the rest of the run, instead of the
/// generated one. Called once, before anything stands on the ground.
pub fn open_place(dir: &Path) -> Result<(), String> {
    let read = |file: &str| std::fs::read(dir.join(file)).map_err(|e| format!("{}: {e} (run tools/fetch_terrain.py)", dir.join(file).display()));
    let info: serde_json::Value = serde_json::from_slice(&read("place.json")?).map_err(|e| e.to_string())?;
    let number = |key: &str| info[key].as_f64().ok_or(format!("place.json: no {key}"));
    let ground = Terrain {
        size: number("size")? as usize,
        step: number("step")? as f32,
        half_extent: number("half_extent")? as f32,
        heights: read("heights.bin")?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
    };
    ground.validate()?;
    let forest = ShareMap::new(&info, "forest", read("forest.bin")?)?;
    let water = Water::new(&ShareMap::new(&info, "water", read("water.bin")?)?, &ground);
    let (streets, scene) = surveyed(&ground, &forest, &water, &read("buildings.bin")?, &read("streets.bin")?)?;
    let name = dir.file_name().and_then(|name| name.to_str()).ok_or("the place's folder has no name")?.to_owned();
    PLACE.set(Place { name, ground: Arc::new(ground), water, streets, scene }).map_err(|_| "a place is already open".to_string())
}

/// The name of the open place, or the generated world's.
pub fn place() -> &'static str {
    PLACE.get().map_or(crate::level::GENERATED, |place| &place.name)
}

/// What stands on the open place, if one is.
pub fn place_scene() -> Option<&'static Scene> {
    PLACE.get().map(|place| &place.scene)
}

/// The open place's streets, if one is.
pub fn place_streets() -> Option<&'static Network> {
    PLACE.get().map(|place| &place.streets)
}

/// The open place's rivers and lakes, if one is.
pub fn place_water() -> Option<&'static Water> {
    PLACE.get().map(|place| &place.water)
}

/// The ground as the engine takes it.
pub fn ground() -> Arc<Terrain> {
    static GENERATED: OnceLock<Arc<Terrain>> = OnceLock::new();
    if let Some(place) = PLACE.get() {
        return place.ground.clone();
    }
    GENERATED
        .get_or_init(|| {
            let size = (2.0 * TERRAIN_HALF_EXTENT / CELL) as usize + 1;
            let at = |i: usize| i as f32 * CELL - TERRAIN_HALF_EXTENT;
            let heights = (0..size * size).map(|i| ground_height(at(i % size), at(i / size))).collect();
            Arc::new(Terrain { size, step: CELL, half_extent: TERRAIN_HALF_EXTENT, heights })
        })
        .clone()
}

/// The ground's height at (`x`, `z`).
pub fn ground_height(x: f32, z: f32) -> f32 {
    if let Some(place) = PLACE.get() {
        return place.ground.height(x, z);
    }
    let flat = field_distance(x, z);
    // Near the field the land is flat; the relief comes in over FIELD_BLEND.
    let relief = smoothstep(0.0, FIELD_BLEND, flat);
    let rolling = fbm(x / 2_300.0, z / 2_300.0, 4) * 55.0 + fbm(x / 600.0 + 7.3, z / 600.0 - 2.1, 3) * 9.0;
    // Mountains: a ridged range to the north-west, and lower hills
    // everywhere past a few kilometres.
    let (rx, rz) = (x - RANGE_CENTER.0, z - RANGE_CENTER.1);
    let range = (1.0 - smoothstep(1_200.0, 6_500.0, (rx * rx + rz * rz).sqrt())) * 900.0;
    let far = smoothstep(2_000.0, 7_000.0, (x * x + z * z).sqrt());
    let ridges = ridged(x / 3_100.0, z / 3_100.0) * (range + 260.0 * far);
    let mut height = relief * (rolling.max(-20.0) + 18.0 * relief + ridges);
    // The lake's basin.
    let lake = lake_distance(x, z);
    if lake < 1.6 {
        let shore = smoothstep(1.0, 1.6, lake);
        let basin = LAKE_LEVEL - LAKE_DEPTH * (1.0 - lake.min(1.0) * lake.min(1.0));
        height = basin + (height - basin) * shore;
    }
    height
}

/// How far (`x`, `z`) lies outside the airfield's flat footprint, in metres.
pub fn field_distance(x: f32, z: f32) -> f32 {
    let dx = (FIELD_X.0 - x).max(x - FIELD_X.1).max(0.0);
    let dz = (FIELD_Z.0 - z).max(z - FIELD_Z.1).max(0.0);
    (dx * dx + dz * dz).sqrt()
}

/// The lake's elliptical distance: below 1 is water.
pub fn lake_distance(x: f32, z: f32) -> f32 {
    let (dx, dz) = ((x - LAKE_CENTER.0) / LAKE_RADII.0, (z - LAKE_CENTER.1) / LAKE_RADII.1);
    (dx * dx + dz * dz).sqrt()
}

/// The ground's upward normal at (`x`, `z`).
pub fn ground_normal(x: f32, z: f32) -> glam::Vec3 {
    let e = 2.0;
    let dx = ground_height(x + e, z) - ground_height(x - e, z);
    let dz = ground_height(x, z + e) - ground_height(x, z - e);
    glam::Vec3::new(-dx, 2.0 * e, -dz).normalize()
}

pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A repeatable pseudo-random value in 0..1 for an integer lattice point.
pub fn hash(ix: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x8da6_b343) ^ (iz as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0x00ff_ffff) as f32 / 16_777_216.0
}

/// Smooth value noise in -1..1.
pub fn noise(x: f32, z: f32) -> f32 {
    let (ix, iz) = (x.floor() as i32, z.floor() as i32);
    let (fx, fz) = (x - x.floor(), z - z.floor());
    let (u, v) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
    let corner = |dx: i32, dz: i32| hash(ix + dx, iz + dz, 17) * 2.0 - 1.0;
    let a = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * u;
    let b = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * u;
    a + (b - a) * v
}

/// Fractal noise of `octaves`, about -1..1.
pub fn fbm(x: f32, z: f32, octaves: u32) -> f32 {
    let (mut sum, mut amplitude, mut frequency, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for octave in 0..octaves {
        sum += noise(x * frequency + octave as f32 * 3.7, z * frequency - octave as f32 * 1.3) * amplitude;
        norm += amplitude;
        amplitude *= 0.5;
        frequency *= 2.03;
    }
    sum / norm
}

/// Sharp-crested ridges, 0..1.
fn ridged(x: f32, z: f32) -> f32 {
    let (mut sum, mut amplitude, mut frequency, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for octave in 0..4 {
        let n = 1.0 - noise(x * frequency + 11.0 + octave as f32, z * frequency - 5.0).abs();
        sum += n * n * amplitude;
        norm += amplitude;
        amplitude *= 0.5;
        frequency *= 2.1;
    }
    sum / norm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_airfield_is_flat_and_at_zero() {
        for (x, z) in [(0.0, 0.0), (0.0, -1_350.0), (150.0, -300.0), (-200.0, 400.0)] {
            assert_eq!(ground_height(x, z), 0.0, "at {x}, {z}");
        }
    }

    #[test]
    fn the_land_rises_into_mountains_and_dips_into_the_lake() {
        let peak = (0..60)
            .flat_map(|i| (0..60).map(move |j| (i as f32 * 400.0 - 12_000.0, j as f32 * 400.0 - 12_000.0)))
            .map(|(x, z)| ground_height(x, z))
            .fold(f32::MIN, f32::max);
        assert!(peak > 300.0, "highest ground {peak}");
        assert!(ground_height(LAKE_CENTER.0, LAKE_CENTER.1) < LAKE_LEVEL - 3.0);
    }
}
