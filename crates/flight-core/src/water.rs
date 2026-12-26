//! A place's rivers and lakes: where they lie, how high they stand, and the
//! bed the ground sinks to under them.
use crate::scenery::ShareMap;
use crate::terrain::smoothstep;
use cheet_core::terrain::Terrain;

/// How far the bed lies under the surface: deep enough that the water hides
/// the imagery's river on it.
const DEPTH: f32 = 2.0;
/// The share of a cell that is water at the shore, and how much less and more
/// of it the bank takes, from the ground down to the surface and on to the bed.
const SHORE: f32 = 0.5;
const BANK: [f32; 2] = [0.25, 0.2];
/// A bank stands at least this far over the surface, metres.
const STANDS: f32 = 0.5;
/// The surface reaches this much of a cell in under the bank, so that the shore
/// is where that comes out of it.
pub const UNDER: f32 = 0.1;
/// The mapped outlines' notches, spikes and stray pools are blurred away over
/// about this many metres. A straight shore stays where it is.
const SOFTEN: f32 = 15.0;
/// The surface is the lowest ground of the water within this many metres,
/// averaged over as far again: level from bank to bank and under both, and
/// running smoothly down the valley over the elevation data's bumps.
const REACH: f32 = 80.0;

/// The water by the corners of its map's cells, `size` cells a side.
pub struct Water {
    pub half: f32,
    pub cell: f32,
    pub size: usize,
    /// How far inside the shore a corner is: over 0 is water.
    pub inside: Vec<f32>,
    /// The surface's height. Not a number away from water.
    pub level: Vec<f32>,
}

impl Water {
    pub fn new(map: &ShareMap, ground: &Terrain) -> Self {
        let n = map.size;
        let centre = |i: usize| (i as f32 + 0.5) * map.cell - map.half;
        // The level from the water as mapped, not as blurred: the blur reaches
        // up the banks.
        let bed = (0..n * n).map(|i| (map.map[i] >= 128).then(|| ground.height(centre(i % n), centre(i / n)))).collect();
        let level = level(bed, n, (REACH / map.cell).round() as usize);
        let share = soften(map);
        // A corner has the mean of the cells around it.
        let corners = |cells: &[f32]| -> Vec<f32> {
            (0..(n + 1) * (n + 1))
                .map(|i| {
                    let (c, r) = (i % (n + 1), i / (n + 1));
                    let at = |c: usize, r: usize| cells[r.min(n - 1) * n + c.min(n - 1)];
                    let (left, near) = (c.saturating_sub(1), r.saturating_sub(1));
                    (at(left, near) + at(c, near) + at(left, r) + at(c, r)) / 4.0
                })
                .collect()
        };
        let inside = corners(&share).into_iter().map(|share| share - SHORE).collect();
        Self { half: map.half, cell: map.cell, size: n, inside, level: corners(&level) }
    }

    /// `corners` at (`x`, `z`), which the map holds.
    pub fn between(&self, corners: &[f32], x: f32, z: f32) -> f32 {
        let (gx, gz) = ((x + self.half) / self.cell, (z + self.half) / self.cell);
        let (c, r) = ((gx as usize).min(self.size - 1), (gz as usize).min(self.size - 1));
        let (u, v) = (gx - c as f32, gz - r as f32);
        let at = |c: usize, r: usize| corners[r * (self.size + 1) + c];
        (at(c, r) * (1.0 - u) + at(c + 1, r) * u) * (1.0 - v) + (at(c, r + 1) * (1.0 - u) + at(c + 1, r + 1) * u) * v
    }

    /// How far inside the shore (`x`, `z`) is: over 0 is water.
    pub fn inside(&self, x: f32, z: f32) -> f32 {
        if x.abs() > self.half || z.abs() > self.half {
            return -SHORE;
        }
        // Smoothed over the cells around (a quadratic B-spline), or the shore
        // would bend at each cell's edge.
        let (gx, gz) = ((x + self.half) / self.cell, (z + self.half) / self.cell);
        let (c, r) = (gx.round(), gz.round());
        let weights = |off: f32| [0.5 * (0.5 - off) * (0.5 - off), 0.75 - off * off, 0.5 * (0.5 + off) * (0.5 + off)];
        let (across, down) = (weights(gx - c), weights(gz - r));
        let corner = |at: f32, step: usize| (at as usize + step).saturating_sub(1).min(self.size);
        (0..9).map(|i| self.inside[corner(r, i / 3) * (self.size + 1) + corner(c, i % 3)] * across[i % 3] * down[i / 3]).sum()
    }

    /// Whether the water or its bank reaches (`x`, `z`).
    pub fn shapes(&self, x: f32, z: f32) -> bool {
        self.inside(x, z) > -BANK[0]
    }

    /// Whether (`x`, `z`) is past the bank, on the even bed.
    pub fn bed(&self, x: f32, z: f32) -> bool {
        self.inside(x, z) >= BANK[1]
    }

    pub fn level(&self, x: f32, z: f32) -> f32 {
        self.between(&self.level, x, z)
    }

    /// Ground of `height` at (`x`, `z`) as the water leaves it: down the bank to
    /// the surface, which it meets at the shore, and on to the bed.
    pub fn sunk(&self, x: f32, z: f32, height: f32) -> f32 {
        let inside = self.inside(x, z);
        if inside <= -BANK[0] {
            return height;
        }
        let level = self.level(x, z);
        let near = 1.0 + inside.min(0.0) / BANK[0];
        let stands = height + ((level + STANDS).max(height) - height) * smoothstep(0.0, 0.3, near);
        if inside < 0.0 {
            return level + (stands - level) * (1.0 - near * near);
        }
        // On as steeply as it came, so that the shore lies between the ground's
        // corners where it does on the bank, and evening out on the bed.
        let falls = (2.0 * (stands - level) * BANK[1] / BANK[0]).min(3.0 * DEPTH);
        let far = (inside / BANK[1]).min(1.0);
        level - DEPTH * smoothstep(0.0, 1.0, far) - falls * far * (1.0 - far) * (1.0 - far)
    }
}

/// The map's shares, 0 to 1, blurred over about SOFTEN metres: three box
/// passes, near enough a Gaussian.
fn soften(water: &ShareMap) -> Vec<f32> {
    let n = water.size;
    let radius = ((SOFTEN / water.cell) / 1.5).round().max(1.0) as usize;
    let mut grid: Vec<f32> = water.map.iter().map(|&v| f32::from(v) / 255.0).collect();
    let pass = |grid: &mut Vec<f32>, along_rows: bool| {
        let mut out = vec![0.0; n * n];
        for a in 0..n {
            // A running sum along the line, the edges held at their value.
            let at = |k: usize| if along_rows { a * n + k } else { k * n + a };
            let width = (2 * radius + 1) as f32;
            let value = |k: isize| grid[at(k.clamp(0, n as isize - 1) as usize)];
            let mut sum: f32 = (-(radius as isize)..=radius as isize).map(value).sum();
            for b in 0..n {
                out[at(b)] = sum / width;
                sum += value(b as isize + radius as isize + 1) - value(b as isize - radius as isize);
            }
        }
        *grid = out;
    };
    for _ in 0..3 {
        pass(&mut grid, true);
        pass(&mut grid, false);
    }
    grid
}

/// Per cell, the lowest bed within `reach` cells of the wet cells within
/// `reach` of it, averaged. A wet cell is within reach of each it averages, so
/// the level is never over its own ground. Cells with no water in reach have
/// none.
fn level(bed: Vec<Option<f32>>, n: usize, reach: usize) -> Vec<f32> {
    // Lowest, along rows then columns (a square window).
    let window_min = |grid: &[f32], along_rows: bool| -> Vec<f32> {
        let mut out = vec![f32::INFINITY; n * n];
        for a in 0..n {
            for b in 0..n {
                let at = |k: usize| if along_rows { a * n + k } else { k * n + a };
                out[at(b)] = (b.saturating_sub(reach)..(b + reach + 1).min(n)).map(|k| grid[at(k)]).fold(f32::INFINITY, f32::min);
            }
        }
        out
    };
    let lowest: Vec<f32> = bed.iter().map(|bed| bed.unwrap_or(f32::INFINITY)).collect();
    let lowest = window_min(&window_min(&lowest, true), false);
    // Their mean, over the same window, by summed areas.
    let mut sum = vec![0.0f64; (n + 1) * (n + 1)];
    let mut count = vec![0i64; (n + 1) * (n + 1)];
    for r in 0..n {
        for c in 0..n {
            let (v, k) = if bed[r * n + c].is_some() { (f64::from(lowest[r * n + c]), 1) } else { (0.0, 0) };
            let i = (r + 1) * (n + 1) + c + 1;
            sum[i] = v + sum[i - 1] + sum[i - n - 1] - sum[i - n - 2];
            count[i] = k + count[i - 1] + count[i - n - 1] - count[i - n - 2];
        }
    }
    (0..n * n)
        .map(|i| {
            let (c, r) = (i % n, i / n);
            let (r0, r1, c0, c1) = (r.saturating_sub(reach), (r + reach + 1).min(n), c.saturating_sub(reach), (c + reach + 1).min(n));
            let [a, b, c, d] = [(r1, c1), (r0, c1), (r1, c0), (r0, c0)].map(|(r, c)| r * (n + 1) + c);
            let wet = count[a] - count[b] - count[c] + count[d];
            if wet == 0 { f32::NAN } else { ((sum[a] - sum[b] - sum[c] + sum[d]) / wet as f64) as f32 }
        })
        .collect()
}
