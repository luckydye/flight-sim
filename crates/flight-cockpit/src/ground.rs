//! A real place's ground as meshes: squares of its height grid, under the
//! imagery of them.
use crate::imagery::{Area, Picture};
use cheet_core::terrain::Terrain;
use cheet_renderer::{AssetVertex, DrawRange, Material, Renderer, TextureData};
use glam::Vec3;

/// A square of the height grid: its first row and column, how many cells it
/// is across, and how many of the grid's own each of them spans.
#[derive(Clone, Copy)]
pub struct Patch {
    pub row: usize,
    pub column: usize,
    pub cells: usize,
    pub stride: usize,
}

impl Patch {
    pub fn area(&self, ground: &Terrain) -> Area {
        let at = |i: usize| i as f32 * ground.step - ground.half_extent;
        let span = self.cells * self.stride;
        [at(self.column), at(self.row), at(self.column + span), at(self.row + span)]
    }
}

/// What colours a patch.
pub enum Cover {
    /// Its picture, as a texture.
    Texture(Picture),
    /// The picture's colour at each vertex.
    Vertices(Picture),
}

fn normal(ground: &Terrain, row: usize, column: usize) -> Vec3 {
    let last = ground.size - 1;
    let height = |row: usize, column: usize| ground.heights[row * ground.size + column];
    let (left, right) = (column.saturating_sub(1), (column + 1).min(last));
    let (near, far) = (row.saturating_sub(1), (row + 1).min(last));
    let slope_x = (height(row, right) - height(row, left)) / ((right - left) as f32 * ground.step);
    let slope_z = (height(far, column) - height(near, column)) / ((far - near) as f32 * ground.step);
    Vec3::new(-slope_x, 1.0, -slope_z).normalize()
}

/// Uploads `patch`, without its cells inside `cut`. A skirt hangs `skirt`
/// metres below its edge, covering the cracks where a coarser neighbour's
/// edge cuts straight across samples. Rays only find it where `traced`.
pub fn upload(renderer: &mut Renderer, ground: &Terrain, patch: Patch, cover: &Cover, skirt: f32, cut: Option<Area>, traced: bool) -> Result<u32, String> {
    let Patch { row, column, cells, stride } = patch;
    let [x0, z0, x1, z1] = patch.area(ground);
    let across = cells + 1;
    let mut vertices = Vec::with_capacity(across * across + 4 * cells);
    for r in 0..across {
        for c in 0..across {
            let (u, v) = (c as f32 / cells as f32, r as f32 / cells as f32);
            let (grid_row, grid_column) = (row + r * stride, column + c * stride);
            let color = match cover {
                Cover::Texture(_) => [1.0; 3],
                Cover::Vertices(picture) => picture
                    .sample(f64::from(u) * picture.width as f64, f64::from(v) * picture.height as f64)
                    .map(|c| c / 255.0),
            };
            vertices.push(AssetVertex {
                position: [x0 + u * (x1 - x0), ground.heights[grid_row * ground.size + grid_column], z0 + v * (z1 - z0)],
                normal: normal(ground, grid_row, grid_column).to_array(),
                color,
                material: 0.0,
                uv: [u, v],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }
    let mut indices = Vec::with_capacity(6 * cells * cells + 48 * cells);
    for r in 0..cells {
        for c in 0..cells {
            let a = r * across + c;
            let [x, _, z] = vertices[a].position;
            let half = (stride as f32 * ground.step) / 2.0;
            if cut.is_some_and(|[cx0, cz0, cx1, cz1]| x + half > cx0 && x + half < cx1 && z + half > cz0 && z + half < cz1) {
                continue;
            }
            // Counter-clockwise seen from above.
            let (b, d) = (a + across, a + 1);
            indices.extend([a, b, b + 1, a, b + 1, d].map(|i| i as u32));
        }
    }
    if skirt > 0.0 {
        // The edge, once round, and a copy of it dropped by `skirt`: a strip
        // wound both ways, so it shows from either side.
        let ring: Vec<usize> = (0..cells)
            .chain((0..cells).map(|r| r * across + cells))
            .chain((1..across).rev().map(|c| cells * across + c))
            .chain((1..across).rev().map(|r| r * across))
            .collect();
        let low = vertices.len();
        for &i in &ring {
            let mut dropped = vertices[i];
            dropped.position[1] -= skirt;
            vertices.push(dropped);
        }
        for n in 0..ring.len() {
            let next = (n + 1) % ring.len();
            let (i, j, i2, j2) = (ring[n], low + n, ring[next], low + next);
            indices.extend([i, j, i2, i2, j, j2, i, i2, j, i2, j2, j].map(|i| i as u32));
        }
    }
    let texture = match cover {
        Cover::Texture(picture) => Some((picture, picture.rgba())),
        Cover::Vertices(_) => None,
    };
    let mut material = Material { roughness: 0.95, alpha_cutoff: 0.0, double_sided: false, ..Default::default() };
    material.textures[0] =
        texture.as_ref().map(|(picture, pixels)| TextureData { width: picture.width as u32, height: picture.height as u32, pixels });
    let range = DrawRange { first: 0, count: indices.len() as u32, material: 0 };
    let mesh = renderer.create_asset_mesh(&vertices, &indices, &[range], &[material])?;
    let id = crate::assets::next_mesh_id();
    renderer.set_instance_mesh(id, if traced { mesh } else { mesh.untraced() })?;
    Ok(id)
}
