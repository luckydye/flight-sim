//! The ground close by: grass, gravel, soil and paving from above, painted
//! here into one map. The renderer lays it over the aerial imagery, whose
//! colours say which of them lies where: see `cheet_renderer::Detail`.
use flight_core::terrain::hash;
use glam::Vec2;
use std::f32::consts::TAU;

/// The map's side, texels, and metres on the ground.
pub const SIZE: usize = 1024;
pub const TILE: f32 = 4.0;

/// Each material's height and brightness in a channel, a half on average: the
/// first three encoded as sRGB, as the renderer decodes them.
pub fn map() -> Vec<u8> {
    let layers = [grass(), gravel(), soil(), paving()];
    let srgb = |v: f32| if v < 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    let byte = |v: f32| (v * 255.0).round() as u8;
    (0..SIZE * SIZE)
        .flat_map(|i| {
            let [grass, gravel, soil, paving] = [0, 1, 2, 3].map(|layer: usize| layers[layer][i]);
            [byte(srgb(grass)), byte(srgb(gravel)), byte(srgb(soil)), byte(paving)]
        })
        .collect()
}

/// Blades lying every way, over darker and lighter clumps.
fn grass() -> Vec<f32> {
    let mut heights = vec![0.0; SIZE * SIZE];
    for i in 0..26_000 {
        let lot = |n| hash(i, n, 700);
        // Dark at its root, and thinner and brighter to its tip.
        stamp(&mut heights, [lot(0), lot(1)], lot(2), [0.03 + 0.05 * lot(3), 0.004 + 0.004 * lot(4)], |at| {
            let along = at.x * 0.5 + 0.5;
            if at.x.abs() < 1.0 && at.y.abs() < 1.0 - 0.8 * along { (0.25 + 0.75 * lot(5)) * (0.45 + 0.55 * along) } else { 0.0 }
        });
    }
    rough(&mut heights, &[(5, 0.1), (13, 0.2), (31, 0.14)], 701);
    even(heights, 0.17)
}

/// Pebbles, few of them large, on fine grit.
pub fn gravel() -> Vec<f32> {
    let mut heights = vec![0.12; SIZE * SIZE];
    stones(&mut heights, 14_000, 0.012, 0.05, 710);
    rough(&mut heights, &[(5, 0.05), (15, 0.1)], 711);
    even(heights, 0.17)
}

/// Clods, with a stone here and there.
pub fn soil() -> Vec<f32> {
    let mut heights = vec![0.0; SIZE * SIZE];
    stones(&mut heights, 900, 0.01, 0.03, 720);
    rough(&mut heights, &[(6, 0.6), (15, 0.8), (21, 0.7), (53, 0.7), (120, 0.6), (260, 0.5)], 721);
    even(heights, 0.13)
}

/// Asphalt's grain, or concrete's, worn unevenly.
fn paving() -> Vec<f32> {
    let mut heights = vec![0.0; SIZE * SIZE];
    rough(&mut heights, &[(5, 0.2), (11, 0.5), (230, 0.8), (400, 1.0)], 730);
    even(heights, 0.07)
}

/// Lays `count` stones, of radii from `least` metres to `more` above it.
fn stones(heights: &mut [f32], count: i32, least: f32, more: f32, seed: u32) {
    for i in 0..count {
        let lot = |n| hash(i, n, seed);
        let radius = least + more * lot(3).powi(5);
        stamp(heights, [lot(0), lot(1)], lot(2), [radius, radius * (0.6 + 0.4 * lot(4))], |at| {
            let off = at.length_squared();
            if off < 1.0 { (0.45 + 0.55 * lot(5)) * (1.0 - 0.8 * off).sqrt() } else { 0.0 }
        });
    }
}

/// Raises the map to `shape` where that is higher, across its edges too. The
/// shape lies about `at`, a share of the map, turned by a share of a circle,
/// and spans -1..1 over `half` metres either way.
fn stamp(heights: &mut [f32], at: [f32; 2], turn: f32, half: [f32; 2], shape: impl Fn(Vec2) -> f32) {
    let scale = SIZE as f32 / TILE;
    let middle = Vec2::from(at) * SIZE as f32;
    let half = Vec2::from(half) * scale;
    let axis = Vec2::from_angle(turn * TAU);
    let reach = half.max_element().ceil();
    let first = (middle - reach).floor().as_ivec2();
    let last = (middle + reach).ceil().as_ivec2();
    for y in first.y..last.y {
        for x in first.x..last.x {
            let off = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - middle;
            let texel = &mut heights[y.rem_euclid(SIZE as i32) as usize * SIZE + x.rem_euclid(SIZE as i32) as usize];
            *texel = texel.max(shape(Vec2::new(off.dot(axis), off.dot(axis.perp())) / half));
        }
    }
}

/// Adds smooth noise of each `(cells across the map, strength)`.
fn rough(heights: &mut [f32], octaves: &[(i32, f32)], seed: u32) {
    let ease = |t: f32| t * t * (3.0 - 2.0 * t);
    for &(cells, strength) in octaves {
        let corner = |column: i32, row: i32| hash(column % cells, row % cells, seed + cells as u32 * 1000) * 2.0 - 1.0;
        for (i, height) in heights.iter_mut().enumerate() {
            let at = Vec2::new((i % SIZE) as f32 + 0.5, (i / SIZE) as f32 + 0.5) / SIZE as f32 * cells as f32;
            let (cell, part) = (at.as_ivec2(), at.fract());
            let row = |y: i32| {
                let left = corner(cell.x, y);
                left + (corner(cell.x + 1, y) - left) * ease(part.x)
            };
            let near = row(cell.y);
            *height += strength * (near + (row(cell.y + 1) - near) * ease(part.y));
        }
    }
}

/// `heights` about a half, deviating by `spread` from it.
fn even(mut heights: Vec<f32>, spread: f32) -> Vec<f32> {
    let count = heights.len() as f64;
    let mean = heights.iter().map(|&h| f64::from(h)).sum::<f64>() / count;
    let deviation = (heights.iter().map(|&h| (f64::from(h) - mean).powi(2)).sum::<f64>() / count).sqrt();
    for height in &mut heights {
        *height = (0.5 + ((f64::from(*height) - mean) / deviation) as f32 * spread).clamp(0.0, 1.0);
    }
    heights
}
