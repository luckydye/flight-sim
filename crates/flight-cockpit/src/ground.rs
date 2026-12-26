//! A real place's ground as meshes: squares of its height grid, under the
//! imagery of them, sunk to its bed where water lies and shaped for streets.
use crate::imagery::{Area, Picture};
use cheet_core::terrain::Terrain;
use flight_core::streets::Grading;
use flight_core::water::Water;
use cheet_renderer::wgpu::TextureView;
use cheet_renderer::{AssetMesh, AssetVertex, Detail, DrawRange, Material, TextureData, Uploads};
use glam::Vec3;
use std::collections::HashMap;

/// A piece of the height grid: its first row and column, how many cells it
/// is across and down, and how many of the grid's own each of them spans.
#[derive(Clone, Copy)]
pub struct Patch {
    pub row: usize,
    pub column: usize,
    pub cells: [usize; 2],
    pub stride: usize,
}

impl Patch {
    pub fn area(&self, ground: &Terrain) -> Area {
        let at = |i: usize| i as f32 * ground.step - ground.half_extent;
        let [columns, rows] = self.cells.map(|cells| cells * self.stride);
        [at(self.column), at(self.row), at(self.column + columns), at(self.row + rows)]
    }
}

/// What colours a patch.
pub enum Cover {
    /// Its picture, and its `Relief::picture`, as textures.
    Textures(Picture, ([usize; 2], Vec<u8>)),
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

/// How many parts a side the water's cells are cut into along its banks, on
/// ground near enough to be shaped for streets.
const FINE: usize = 4;

/// A cell of a patch, cut as finely as the water's map where it is shaped for a
/// street, and into `parts` of its cells where it is for the water.
/// Its corners are at (0, 0), (1, 0), (0, 1) and (1, 1) of its width and depth.
pub struct Shore<'a> {
    pub water: &'a Water,
    pub grading: Option<&'a Grading>,
    pub corners: [AssetVertex; 4],
    pub parts: usize,
    /// How many of those parts it is across.
    pub across: usize,
    /// Its first corner among the patch's of them.
    pub first: [usize; 2],
}

impl Shore<'_> {
    /// Where the parts' corner (`c`, `r`) of the cell lies, in x and z.
    pub fn place(&self, c: usize, r: usize) -> [f32; 2] {
        let [x, _, z] = self.corners[0].position;
        let part = self.water.cell / self.parts as f32;
        [x + c as f32 * part, z + r as f32 * part]
    }

    /// What the cell's corners have, `of` each, at (`c`, `r`) on its triangles.
    pub fn blend(&self, c: usize, r: usize, of: impl Fn(&AssetVertex) -> f32) -> f32 {
        weigh(self.corners.each_ref().map(of), c as f32 / self.across as f32, r as f32 / self.across as f32)
    }

    /// How high streets have the ground at (`c`, `r`), a corner of the water's
    /// own cells, if not as it was.
    pub fn graded(&self, c: usize, r: usize) -> Option<f32> {
        self.grading?.shaped(self.place(c, r), self.blend(c, r, |corner| corner.position[1]))
    }

    /// How high the ground is at (`c`, `r`) without the water: on the triangles
    /// of the water's cell there, as the streets have its corners.
    pub fn dry(&self, c: usize, r: usize) -> f32 {
        let parts = self.parts;
        let first = [c, r].map(|at| (at / parts * parts).min(self.across - parts));
        let last = first.map(|at| at + parts);
        let corner = |c: usize, r: usize| self.graded(c, r).unwrap_or_else(|| self.blend(c, r, |corner| corner.position[1]));
        let corners = [corner(first[0], first[1]), corner(last[0], first[1]), corner(first[0], last[1]), corner(last[0], last[1])];
        weigh(corners, (c - first[0]) as f32 / parts as f32, (r - first[1]) as f32 / parts as f32)
    }

    /// The ground at (`c`, `r`): on the cell's triangles, as they are without
    /// water and streets, then shaped for those, then as the water leaves it.
    pub fn vertex(&self, c: usize, r: usize) -> AssetVertex {
        let blend = |of: &dyn Fn(&AssetVertex) -> f32| self.blend(c, r, of);
        let [x, z] = self.place(c, r);
        let dry = self.dry(c, r);
        let height = self.grading.map_or_else(|| self.water.sunk(x, z, dry), |grading| grading.shored(self.water, [x, z], dry));
        AssetVertex {
            position: [x, height, z],
            normal: std::array::from_fn(|i| blend(&|corner| corner.normal[i])),
            color: std::array::from_fn(|i| blend(&|corner| corner.color[i])),
            uv: std::array::from_fn(|i| blend(&|corner| corner.uv[i])),
            ..self.corners[0]
        }
    }

    /// Whether any of the square of `cells` parts from (`c`, `r`) is shaped, by
    /// the corners of the water's cells in it, its edges included, which a
    /// neighbour then cuts alike. One such cell need only be cut for a bank.
    pub fn shaped(&self, c: usize, r: usize, cells: usize) -> bool {
        if cells == self.parts {
            let corners = [(c, r), (c + cells, r), (c, r + cells), (c + cells, r + cells)].map(|(c, r)| self.place(c, r));
            return corners.iter().any(|&[x, z]| self.water.shapes(x, z)) && !corners.iter().all(|&[x, z]| self.water.bed(x, z));
        }
        (r..=r + cells).step_by(self.parts).any(|r| {
            (c..=c + cells).step_by(self.parts).any(|c| {
                let [x, z] = self.place(c, r);
                self.water.shapes(x, z) || self.graded(c, r).is_some()
            })
        })
    }

    /// Adds the square of `cells` from (`c`, `r`): whole where it is as it was, else
    /// in ever smaller ones. `shared` has the corners cut so far, by their place in the patch.
    pub fn cut(&self, c: usize, r: usize, cells: usize, vertices: &mut Vec<AssetVertex>, indices: &mut Vec<u32>, shared: &mut HashMap<[usize; 2], u32>) {
        // From one of the water's cells on, at once to its parts.
        let whole = cells / self.parts;
        if cells > 1 && self.shaped(c, r, cells) {
            let parts = match whole {
                1 => cells,
                _ if whole % 2 == 0 => 2,
                _ => whole,
            };
            let part = cells / parts;
            for i in 0..parts * parts {
                self.cut(c + i % parts * part, r + i / parts * part, part, vertices, indices, shared);
            }
            return;
        }
        let corners = [(c, r), (c, r + cells), (c + cells, r + cells), (c + cells, r)].map(|(c, r)| {
            *shared.entry([self.first[0] + c, self.first[1] + r]).or_insert_with(|| {
                vertices.push(self.vertex(c, r));
                vertices.len() as u32 - 1
            })
        });
        indices.extend([0, 1, 2, 0, 2, 3].map(|i| corners[i]));
    }
}

/// Between a cell's `corners`, at (0, 0), (1, 0), (0, 1) and (1, 1), on its two
/// triangles.
fn weigh([a, b, c, d]: [f32; 4], u: f32, v: f32) -> f32 {
    // On (0, 0), (0, 1), (1, 1), or on (0, 0), (1, 1), (1, 0).
    if v >= u { a * (1.0 - v) + c * (v - u) + d * u } else { a * (1.0 - u) + b * (u - v) + d * v }
}

/// `patch`, sunk under `water` and shaped by `grading`, with its picture. A
/// skirt hangs `skirt` metres below its edge, covering the cracks where a
/// coarser neighbour's edge cuts straight across samples. Close by it looks as
/// `detail` does, the map of `detail::map`. Rays only find it where `traced`.
pub fn build(uploads: &Uploads, ground: &Terrain, water: &Water, grading: Option<&Grading>, patch: Patch, cover: &Cover, detail: Option<&TextureView>, skirt: f32, traced: bool) -> Result<AssetMesh, String> {
    let Patch { row, column, cells: [columns, rows], stride } = patch;
    let [x0, z0, x1, z1] = patch.area(ground);
    let across = columns + 1;
    let mut corners = Vec::with_capacity(across * (rows + 1));
    for r in 0..=rows {
        for c in 0..across {
            let (u, v) = (c as f32 / columns as f32, r as f32 / rows as f32);
            let (grid_row, grid_column) = (row + r * stride, column + c * stride);
            let color = match cover {
                Cover::Textures(..) => [1.0; 3],
                Cover::Vertices(picture) => picture
                    .sample(f64::from(u) * picture.width as f64, f64::from(v) * picture.height as f64)
                    .map(|c| c / 255.0),
            };
            corners.push(AssetVertex {
                position: [x0 + u * (x1 - x0), ground.heights[grid_row * ground.size + grid_column], z0 + v * (z1 - z0)],
                normal: normal(ground, grid_row, grid_column).to_array(),
                color,
                material: 0.0,
                uv: [u, v],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }
    let width = stride as f32 * ground.step;
    let parts = if grading.is_some() { FINE } else { 1 };
    let fine = (width / water.cell).round() as usize * parts;
    assert_eq!((fine / parts) as f32 * water.cell, width, "the water's cells divide the ground's");
    assert_eq!(water.cell, Grading::CELL, "streets shape the ground by the water's cells");
    let texture = match cover {
        Cover::Textures(picture, relief) => Some((picture, picture.rgba(), relief)),
        Cover::Vertices(_) => None,
    };
    let mut material = Material { roughness: 0.95, alpha_cutoff: 0.0, double_sided: false, ground: if texture.is_some() { [x1 - x0, z1 - z0] } else { [0.0; 2] }, ..Default::default() };
    material.detail = detail.map(|map| Detail { map: map.clone(), repeats: ((x1 - x0) / crate::detail::TILE).round() as u32, width: crate::detail::TILE });
    if let Some((picture, pixels, ([width, height], relief))) = &texture {
        material.textures[0] = Some(TextureData { width: picture.width as u32, height: picture.height as u32, pixels });
        material.textures[1] = Some(TextureData { width: *width as u32, height: *height as u32, pixels: relief });
    }
    let mut vertices = corners.clone();
    let mut indices = Vec::with_capacity(6 * columns * rows + 24 * (columns + rows));
    // The cell at (`c`, `r`), if the water or a street shapes it.
    let shore = |c: usize, r: usize| {
        let a = r * across + c;
        let shore = Shore { water, grading, corners: [a, a + 1, a + across, a + across + 1].map(|i| corners[i]), parts, across: fine, first: [c * fine, r * fine] };
        shore.shaped(0, 0, fine).then_some(shore)
    };
    let mut shared = HashMap::new();
    for r in 0..rows {
        for c in 0..columns {
            let a = r * across + c;
            if let Some(shore) = shore(c, r) {
                shore.cut(0, 0, fine, &mut vertices, &mut indices, &mut shared);
                continue;
            }
            // Counter-clockwise seen from above.
            let (b, d) = (a + across, a + 1);
            indices.extend([a, b, b + 1, a, b + 1, d].map(|i| i as u32));
        }
    }
    if skirt > 0.0 {
        // The edge, once round, and a copy of it dropped by `skirt`: a strip
        // wound both ways, so it shows from either side. Each side by its
        // cells, and the corners along each in turn, into the water too.
        let [right, far] = [columns - 1, rows - 1];
        let sides = (0..columns)
            .map(|c| ((c, 0), [(0, 0), (1, 0)]))
            .chain((0..rows).map(|r| ((right, r), [(1, 0), (1, 1)])))
            .chain((0..columns).rev().map(|c| ((c, far), [(1, 1), (0, 1)])))
            .chain((0..rows).rev().map(|r| ((0, r), [(0, 1), (0, 0)])));
        let mut ring: Vec<AssetVertex> = Vec::with_capacity(2 * (columns + rows));
        for ((c, r), [from, to]) in sides {
            match shore(c, r) {
                Some(shore) => ring.extend((0..fine).map(|i| {
                    let along = |from: usize, to: usize| from * (fine - i) + to * i;
                    shore.vertex(along(from.0, to.0), along(from.1, to.1))
                })),
                None => ring.push(corners[(r + from.1) * across + c + from.0]),
            }
        }
        let (first, count) = (vertices.len() as u32, ring.len() as u32);
        for vertex in ring {
            let [x, y, z] = vertex.position;
            vertices.extend([vertex, AssetVertex { position: [x, y - skirt, z], ..vertex }]);
        }
        for n in 0..count {
            let (i, i2) = (first + 2 * n, first + 2 * ((n + 1) % count));
            let (j, j2) = (i + 1, i2 + 1);
            indices.extend([i, j, i2, i2, j, j2, i, i2, j, i2, j2, j]);
        }
    }
    crate::world::gather(&vertices, &mut indices);
    let range = DrawRange { first: 0, count: indices.len() as u32, material: 0 };
    let mesh = uploads.create_asset_mesh(&vertices, &indices, &[range], &[material])?;
    Ok(if traced { mesh } else { mesh.drawn_only(uploads) })
}
