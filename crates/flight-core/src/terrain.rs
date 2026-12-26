//! The place flown over: the height of its ground, which the flight model lands
//! on and the world's mesh is built from, so what you see is what the wheels
//! touch, and what stands on it.
//!
//! World metres, +X east, -Z north (the runway heading), Y up from the
//! airfield's elevation.

use crate::scenery::{surveyed, Scene, ShareMap};
use crate::streets::Network;
use crate::water::Water;
use cheet_core::terrain::Terrain;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// A place's name, its ground, the rivers and lakes in it and what stands on it.
pub struct Place {
    pub name: String,
    pub ground: Arc<Terrain>,
    pub water: Water,
    pub streets: Network,
    pub scene: Scene,
}

static PLACE: OnceLock<Place> = OnceLock::new();

impl Place {
    /// The place in `dir`: a folder of assets/terrain, made by
    /// tools/fetch_terrain.py.
    pub fn read(dir: &Path) -> Result<Self, String> {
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
        // North is -Z once turned back by the runway's heading.
        let (sin, cos) = (number("heading")? as f32).to_radians().sin_cos();
        let south = [sin, cos];
        let forest = ShareMap::new(&info, "forest", read("forest.bin")?)?;
        let water = Water::new(&ShareMap::new(&info, "water", read("water.bin")?)?, &ground);
        let (streets, scene) = surveyed(&ground, south, &forest, &water, &read("buildings.bin")?, &read("streets.bin")?)?;
        let name = dir.file_name().and_then(|name| name.to_str()).ok_or("the place's folder has no name")?.to_owned();
        Ok(Self { name, ground: Arc::new(ground), water, streets, scene })
    }
}

/// Makes the place in `dir` the ground for the rest of the run. Called once,
/// before anything stands on the ground.
pub fn open_place(dir: &Path) -> Result<(), String> {
    PLACE.set(Place::read(dir)?).map_err(|_| "a place is already open".to_string())
}

/// The open place.
#[cfg(not(test))]
pub fn place() -> &'static Place {
    PLACE.get().expect("a place is open before anything stands on it")
}

/// The place all of this crate's tests are on.
#[cfg(test)]
pub fn place() -> &'static Place {
    PLACE.get_or_init(|| Place::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/terrain/innsbruck")).expect("Innsbruck is a place"))
}

/// The ground's height at (`x`, `z`).
pub fn ground_height(x: f32, z: f32) -> f32 {
    place().ground.height(x, z)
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
