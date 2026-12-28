//! What stands on each square of the world, and the meshes of a tile of it, as
//! finely as its size calls for: see `tiles`.
use crate::ground::{Cover, Patch};
use crate::paint::Paint;
use crate::imagery::{areas, Photographs, Picture};
use crate::relief::Relief;
use crate::streets::{self, PIECE};
use crate::tiles::{Built, Kind, Tile, SMALLEST};
use crate::world::{Mesh, TREE_SUNK, TREE_HEIGHT};
use cheet_core::terrain::Terrain;
use cheet_renderer::wgpu::TextureView;
use cheet_renderer::{AssetMesh, AssetVertex, Material, TextureData, TextureKind, Uploads};
use flight_core::scenery::{Scene, SPECIES};
use flight_core::streets::{Lamp, Network};
use flight_core::terrain::{hash, place};
use flight_core::water::{Water, UNDER};
use glam::{Quat, Vec3};
use std::sync::OnceLock;

/// The ground's textures, pixels square: a tile's, which on those of size IMAGED is
/// as sharp as the imagery, and one's with the sharp imagery around the airport.
pub(crate) const TEXTURE: usize = 512;
pub(crate) const IMAGED: usize = 2;
pub(crate) const SHARP_TEXTURE: usize = 1024;
/// At most so many cells of the ground's go to a tile's side.
const CELLS: usize = 64;
/// A tile's skirt hangs this many of its own cells below its edge.
const SKIRT_CELLS: f32 = 2.0;
/// The sizes up to which the ground is shaped for the streets, which takes many
/// small cells, and up to which it shows what it is made of close by.
pub(crate) const SHAPED: usize = 1;
const DETAILED: usize = 0;
/// The size of tiles that hold for their quarters, and theirs, what all of them
/// would draw alike: the water.
pub(crate) const COMMON: usize = 3;
/// The size of tiles that draw every tree. Each size past it has half as many,
/// larger by so much to close the crowns over the gaps.
pub(crate) const WOODED: usize = 1;
const CLOSING: f32 = 1.2;
/// A pixel, as a share of how far off it is.
const PIXEL: f32 = 1.0 / 600.0;

/// What stands on a square as wide as the smallest tiles.
#[derive(Default)]
pub(crate) struct Plot {
    /// Their places among the scene's.
    trees: Vec<u32>,
    buildings: Vec<u32>,
    /// Pieces of streets: which street, and from and to where along it.
    pub pieces: Vec<(usize, f32, f32)>,
    /// Their places among the network's.
    pub junctions: Vec<usize>,
    pub lamps: Vec<Lamp>,
}

/// What the ground looks like besides its imagery: see `Photographs`.
pub(crate) struct Land {
    water: &'static Water,
    relief: Relief,
    /// What it looks like close by: see `detail`.
    detail: TextureView,
}

/// The species of trees as impostors.
pub(crate) struct Woods {
    /// Each one's middle over its foot and its radius, for the model's height.
    pub shapes: Vec<(Vec3, f32)>,
    /// Each one's holds the atlases it is drawn with, once they are there.
    pub atlases: [OnceLock<AssetMesh>; SPECIES.len()],
}

/// All that tiles are built from.
pub(crate) struct Source {
    pub ground: &'static Terrain,
    pub scene: &'static Scene,
    pub network: &'static Network,
    pub land: Land,
    pub woods: Woods,
    uploads: Uploads,
    /// Row by row, `across` a side.
    plots: Vec<Plot>,
    across: usize,
    /// Holds the streets' pictures, once they are there.
    pictures: OnceLock<AssetMesh>,
    /// Holds the buildings'.
    facades: OnceLock<AssetMesh>,
}

impl Land {
    /// The open place's, by its place.json and relief.bin.
    pub fn new(uploads: &Uploads, info: &serde_json::Value, relief: Vec<u8>) -> Result<Self, String> {
        let ground = &place().ground;
        let (_, sharp) = areas(info)?;
        if sharp.iter().any(|edge| (edge + ground.half_extent) % Tile::side(SHAPED) != 0.0) {
            return Err(format!("place.json: detail_area {sharp:?} is not of whole tiles of {} m", Tile::side(SHAPED)));
        }
        let side = crate::detail::SIZE as u32;
        Ok(Self {
            water: &place().water,
            relief: Relief::new(info, relief)?,
            detail: uploads.create_texture(&TextureData { width: side, height: side, pixels: &crate::detail::map() }, TextureKind::Color),
        })
    }
}

/// The mountains a river or the glass shows: every sample of the open place's
/// ground, as it is drawn close by, so a river's banks meet its surface in a
/// mirror.
pub(crate) fn reflected(uploads: &Uploads, info: &serde_json::Value) -> Result<AssetMesh, String> {
    let (ground, water) = (&place().ground, &place().water);
    let patch = Patch { row: 0, column: 0, cells: [ground.size - 1; 2], stride: 1 };
    let picture = Photographs::new(info)?.reflected().picture()?;
    crate::ground::build(uploads, ground, water, None, patch, &Cover::Vertices(picture), None, 0.0, true)
}

impl Source {
    /// Of the ground that is open.
    pub fn new(uploads: Uploads, land: Land, shapes: Vec<(Vec3, f32)>) -> Self {
        let (ground, scene, network) = (&place().ground, &place().scene, &place().streets);
        let across = (2.0 * ground.half_extent / SMALLEST).ceil() as usize;
        let mut plots: Vec<Plot> = std::iter::repeat_with(Plot::default).take(across * across).collect();
        // What lies on the world's very edge goes to the last plot before it.
        let at = |[x, z]: [f32; 2]| {
            let [column, row] = [x, z].map(|v| (((v + ground.half_extent) / SMALLEST).max(0.0) as usize).min(across - 1));
            row * across + column
        };
        for (i, tree) in scene.scenery.trees.iter().enumerate() {
            plots[at(tree.at)].trees.push(i as u32);
        }
        // The lamps' posts come after those with paint, only to be collided with.
        for (i, (building, _)) in scene.scenery.buildings.iter().zip(&scene.paints).enumerate() {
            let [low, high] = building.bounds();
            plots[at([0, 1].map(|a| (low[a] + high[a]) / 2.0))].buildings.push(i as u32);
        }
        for (index, street) in network.streets.iter().enumerate() {
            for piece in 0..(street.length() / PIECE).ceil() as usize {
                let from = piece as f32 * PIECE;
                let to = (from + PIECE).min(street.length());
                plots[at(street.at((from + to) * 0.5).0)].pieces.push((index, from, to));
            }
        }
        for (index, junction) in network.junctions.iter().enumerate() {
            plots[at(junction.at)].junctions.push(index);
        }
        for &lamp in &network.lamps {
            plots[at(lamp.at)].lamps.push(lamp);
        }
        let woods = Woods { shapes, atlases: Default::default() };
        Self { ground, scene, network, land, woods, uploads, plots, across, pictures: OnceLock::new(), facades: OnceLock::new() }
    }

    /// Takes in the maps of `paint`, all of its kind together but for trees'.
    pub fn paint(&self, paint: Paint, maps: &[Vec<Vec<u8>>]) -> Result<(), String> {
        let (holds, mesh) = match paint {
            Paint::Street(_) => (&self.pictures, streets::pictures(&self.uploads, &maps.concat())?),
            Paint::Facade(_) => (&self.facades, crate::buildings::pictures(&self.uploads, maps)?),
            Paint::Impostor(species) => (&self.woods.atlases[species], atlases(&self.uploads, &maps[0])?),
        };
        holds.set(mesh).map_err(|_| format!("{paint:?} came twice"))
    }

    /// What `kind` is drawn with once it is there, if it needs any.
    fn painted(&self, kind: Kind) -> Option<&OnceLock<AssetMesh>> {
        match kind {
            Kind::Buildings => Some(&self.facades),
            Kind::Streets => Some(&self.pictures),
            _ => kind.species().map(|species| &self.woods.atlases[species]),
        }
    }

    /// Whether there is all that `kind` is drawn with.
    pub fn ready(&self, kind: Kind) -> bool {
        self.painted(kind).is_none_or(|paint| paint.get().is_some())
    }

    /// The meshes of `tile`, whose ground looks as in `picture`, on whichever
    /// thread asks: of the kinds that are `ready`.
    pub fn build(&self, tile: Tile, picture: Picture) -> Result<Built, String> {
        let mut meshes = [const { None }; Kind::ALL.len()];
        meshes[Kind::Ground as usize] = self.ground(tile, picture)?;
        let mut lacking = Vec::new();
        for kind in Kind::ALL.into_iter().filter(|&kind| kind != Kind::Ground && self.holds(kind, tile.size)) {
            if self.ready(kind) {
                meshes[kind as usize] = self.mesh(tile, kind)?;
            } else {
                lacking.push(kind);
            }
        }
        Ok(Built {
            meshes,
            lacking,
            parts: tile.parts(self.ground),
            // The size drawn, or about to be, wherever they reach.
            lights: if tile.size == SHAPED { self.plots(tile).iter().flat_map(|plot| &plot.lamps).map(streets::light).collect() } else { Vec::new() },
        })
    }

    fn plots(&self, tile: Tile) -> Vec<&Plot> {
        let span = 1 << tile.size;
        let rows = tile.z * span..((tile.z + 1) * span).min(self.across);
        let columns = tile.x * span..((tile.x + 1) * span).min(self.across);
        rows.flat_map(|row| &self.plots[row * self.across..][columns.clone()]).collect()
    }

    /// What stands on `tile` of a `ready` `kind`, if anything does.
    pub fn mesh(&self, tile: Tile, kind: Kind) -> Result<Option<AssetMesh>, String> {
        let plots = self.plots(tile);
        let mesh = match kind {
            Kind::Ground => return Err("The ground is built with its picture".into()),
            Kind::Buildings => self.buildings(tile, &plots)?,
            Kind::Spruces | Kind::Larches | Kind::Pines | Kind::Beeches => self.trees(tile, &plots, kind.species().expect("it is of trees"))?,
            Kind::Water => self.water(tile)?,
            Kind::Streets => match streets::level(tile.size) {
                Some(level) => streets::build(&self.uploads, self.network, self.ground, &plots, level)?,
                None => None,
            },
            Kind::Glow => streets::glow(&self.uploads, &plots, tile.size)?,
        };
        let Some(paint) = self.painted(kind) else { return Ok(mesh) };
        let paint = paint.get().ok_or("What it is drawn with is not there yet")?;
        mesh.map(|mesh| mesh.sharing_materials(paint)).transpose()
    }

    fn ground(&self, tile: Tile, picture: Picture) -> Result<Option<AssetMesh>, String> {
        let ground = self.ground;
        let Land { water, relief, detail, .. } = &self.land;
        let area = tile.area(ground);
        let [left, near, right, far] = area.map(|at| ((at + ground.half_extent) / ground.step).round() as usize);
        let stride = ((Tile::side(tile.size) / ground.step) as usize / CELLS).max(1);
        assert!((right - left) % stride == 0 && (far - near) % stride == 0, "the ground has whole cells for every size of tile");
        let patch = Patch { row: near, column: left, cells: [(right - left) / stride, (far - near) / stride], stride };
        let grading = (tile.size <= SHAPED).then_some(&self.network.grading);
        let skirt = SKIRT_CELLS * ground.step * stride as f32;
        let detail = (tile.size <= DETAILED).then_some(detail);
        crate::ground::build(&self.uploads, ground, water, grading, patch, &Cover::Textures(picture, relief.picture(area, TEXTURE)), detail, skirt, false).map(Some)
    }

    /// The walls and roofs, without what is less than half a pixel from as near
    /// as the tile is drawn.
    fn buildings(&self, tile: Tile, plots: &[&Plot]) -> Result<Option<AssetMesh>, String> {
        let error = if tile.size == 0 { 0.0 } else { Tile::within(tile.size - 1) * PIXEL / 2.0 };
        crate::buildings::build(&self.uploads, self.scene, self.ground, plots.iter().flat_map(|plot| &plot.buildings).copied(), error)
    }

    /// The trees of a species as impostors.
    fn trees(&self, tile: Tile, plots: &[&Plot], species: usize) -> Result<Option<AssetMesh>, String> {
        let coarser = tile.size.saturating_sub(WOODED) as i32;
        let mut mesh = Mesh::default();
        for &i in plots.iter().flat_map(|plot| &plot.trees) {
            // Those left from further off are among those left from nearer.
            if self.scene.scenery.trees[i as usize].kind != species || hash(i as i32, 0, 97) * 2f32.powi(coarser) >= 1.0 {
                continue;
            }
            let look = &self.scene.looks[i as usize];
            let turned = Quat::from_rotation_y(look.turn);
            // Every corner at the crown's centre, its UV the corner's signed
            // half-size, which the shader turns toward the view, and its
            // tangent the tree's own X.
            let (middle, half) = self.crown(i, CLOSING.powi(coarser));
            let corner = |sx: f32, sy: f32| AssetVertex {
                position: middle.to_array(),
                normal: [0.0, 1.0, 0.0],
                color: look.tint,
                material: 0.0,
                uv: [sx * half * look.wide, sy * half],
                tangent: (turned * Vec3::X).extend(1.0).to_array(),
            };
            mesh.part(0).extend([corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)]);
        }
        mesh.build(&self.uploads, &[crate::paint::impostor()])
    }

    /// Where tree `i` stands.
    pub fn foot(&self, i: u32) -> Vec3 {
        let at = self.scene.scenery.trees[i as usize].at;
        let grading = &self.network.grading;
        let height = grading.shored(self.land.water, at, grading.height(self.ground, at));
        Vec3::new(at[0], height - TREE_SUNK, at[1])
    }

    /// The middle of the crown of tree `i`, were it `larger` times its size, and
    /// how far its impostor reaches around that.
    pub fn crown(&self, i: u32, larger: f32) -> (Vec3, f32) {
        let (tree, look) = (&self.scene.scenery.trees[i as usize], &self.scene.looks[i as usize]);
        let (centre, radius) = self.woods.shapes[tree.kind];
        let scale = tree.height / TREE_HEIGHT * larger;
        (self.foot(i) + Quat::from_rotation_y(look.turn) * centre * scale, radius * scale)
    }

    fn water(&self, tile: Tile) -> Result<Option<AssetMesh>, String> {
        let mut mesh = Mesh::default();
        build_water(self.land.water, tile.area(self.ground), &mut mesh);
        // Glacial meltwater: milky with silt, not the blue of a lake.
        mesh.build(&self.uploads, &[Material { water: true, base_color: [0.13, 0.155, 0.12, 1.0], roughness: 0.05, ..Default::default() }])
    }
}

/// Holds a species' `maps`: its colour, its normals and its occlusion, uploaded
/// once.
fn atlases(uploads: &Uploads, maps: &[Vec<u8>]) -> Result<AssetMesh, String> {
    let [color, normal, occlusion] = maps else { return Err("An impostor has three maps".into()) };
    let [color, normal, occlusion] = [color, normal, occlusion].map(|pixels| {
        let side = (pixels.len() / 4).isqrt() as u32;
        Some(TextureData { width: side, height: side, pixels })
    });
    let mut sample = Mesh::default();
    sample.flat(0, [Vec3::ZERO, Vec3::Z, Vec3::X], Vec3::ONE);
    let material = Material { textures: [color, normal, None, occlusion, None], ..crate::paint::impostor() };
    Ok(sample.build(uploads, &[material])?.expect("the sample has a triangle"))
}

/// A place's rivers and lakes in `area`: a sheet at the water's level, over the
/// bed the ground sinks to under it. It is cut (marching triangles) a little way in
/// under the bank, whose own surface draws the shore.
fn build_water(water: &Water, area: [f32; 4], mesh: &mut Mesh) {
    let n = water.size;
    let inside = |c: usize, r: usize| water.inside[r * (n + 1) + c] + UNDER;
    let corner = |i: usize| i as f32 * water.cell - water.half;
    let at = |x: f32, z: f32| Vec3::new(x, water.level(x, z), z);
    let mut part = |corners: [(f32, f32, f32); 3]| {
        // The part of the triangle inside the shore.
        let mut poly: Vec<(f32, f32)> = Vec::with_capacity(4);
        for i in 0..3 {
            let (x0, z0, s0) = corners[i];
            let (x1, z1, s1) = corners[(i + 1) % 3];
            if s0 >= 0.0 {
                poly.push((x0, z0));
            }
            if (s0 >= 0.0) != (s1 >= 0.0) {
                let t = s0 / (s0 - s1);
                poly.push((x0 + (x1 - x0) * t, z0 + (z1 - z0) * t));
            }
        }
        for k in 1..poly.len().saturating_sub(1) {
            // Calm water faces straight up whatever the river's fall.
            mesh.tri(0, [poly[0], poly[k], poly[k + 1]].map(|(x, z)| at(x, z)), [Vec3::Y; 3], Vec3::ONE);
        }
    };
    let [left, near, right, far] = area.map(|at| ((at + water.half) / water.cell).round().clamp(0.0, n as f32) as usize);
    for r in near..far {
        for c in left..right {
            let s = [inside(c, r), inside(c, r + 1), inside(c + 1, r + 1), inside(c + 1, r)];
            if s.iter().all(|&v| v < 0.0) {
                continue;
            }
            let (x0, x1, z0, z1) = (corner(c), corner(c + 1), corner(r), corner(r + 1));
            // a (x0,z0), b (x0,z1), c (x1,z1), d (x1,z0): counter-clockwise
            // from above, as the terrain's.
            let (a, b, cc, d) = ((x0, z0, s[0]), (x0, z1, s[1]), (x1, z1, s[2]), (x1, z0, s[3]));
            part([a, b, cc]);
            part([a, cc, d]);
        }
    }
}
