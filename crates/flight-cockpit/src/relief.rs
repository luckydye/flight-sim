//! How a real place's ground is turned and how open to the sky, in finer cells
//! than its height grid has: made by tools/fetch_terrain.py from a laser scan.
use crate::imagery::Area;

pub struct Relief {
    pub half: f32,
    pub cell: f32,
    /// How many cells it is across.
    pub size: usize,
    /// Row by row, three bytes a cell: the normal along x and z, -1 to 1 as 0 to
    /// 254, and the open share of the sky.
    pub map: Vec<u8>,
}

impl Relief {
    /// The one of the place whose place.json `info` is, from its relief.bin.
    pub fn new(info: &serde_json::Value, map: Vec<u8>) -> Result<Self, String> {
        let half = info["half_extent"].as_f64().ok_or("place.json: no half_extent")?;
        let cell = info["relief"]["cell"].as_f64().ok_or("place.json: no cell of relief")?;
        let size = (2.0 * half / cell).round() as usize;
        if map.len() != size * size * 3 {
            return Err(format!("relief.bin: {} bytes, not {size} * {size} * 3", map.len()));
        }
        Ok(Self { half: half as f32, cell: cell as f32, size, map })
    }

    /// `area` as a normal map in the ground's own axes, its alpha the open sky:
    /// how many pixels it is across and down, each the mean of as many cells as
    /// keep those at most `most`, and its pixels.
    pub fn picture(&self, area: Area, most: usize) -> ([usize; 2], Vec<u8>) {
        let [left, near, right, far] = area.map(|at| ((at + self.half) / self.cell).round() as usize);
        let cells = [right - left, far - near];
        let block = cells[0].max(cells[1]).div_ceil(most).next_power_of_two();
        assert_eq!(cells.map(|cells| cells % block), [0; 2], "a piece of the ground has whole pixels");
        let [width, height] = cells.map(|cells| cells / block);
        let mut pixels = Vec::with_capacity(width * height * 4);
        for row in 0..height {
            for column in 0..width {
                let mut sum = [0.0; 4];
                for i in 0..block * block {
                    let at = ((near + row * block + i / block) * self.size + left + column * block + i % block) * 3;
                    let [x, z] = [self.map[at], self.map[at + 1]].map(|v| f32::from(v) / 127.0 - 1.0);
                    let cell = [x, (1.0 - x * x - z * z).max(0.0).sqrt(), z, f32::from(self.map[at + 2])];
                    sum = std::array::from_fn(|c| sum[c] + cell[c]);
                }
                let normal = glam::Vec3::new(sum[0], sum[1], sum[2]).normalize() * 0.5 + 0.5;
                pixels.extend(normal.to_array().map(|v| (v * 255.0).round() as u8));
                pixels.push((sum[3] / (block * block) as f32).round() as u8);
            }
        }
        ([width, height], pixels)
    }
}
