//! What stands on each square of the world, and the meshes of a tile of it, as
//! finely as its size calls for: see `tiles`.
use crate::ground::{Cover, Patch};
use crate::imagery::{areas, Imagery, Site, DETAIL_ZOOM, PLACE_ZOOM};
use crate::streets::{self, PIECE};
use crate::tiles::{Built, Kind, Tile, SMALLEST};
use crate::world::{build_terrain, Mesh, TREE_NEAR, TREE_SUNK, TREE_HEIGHT, WALLS};
use cheet_core::scenery::{normal_of, Building};
use cheet_core::terrain::Terrain;
use cheet_renderer::wgpu::TextureView;
use cheet_renderer::{AssetMesh, AssetVertex, Material, TextureData, TextureKind, Uploads};
use flight_core::scenery::{scene, Scene, SPECIES};
use flight_core::streets::{network, Lamp, Network};
use flight_core::terrain::{ground, hash, place_water};
use flight_core::water::Water;
use glam::{Quat, Vec3};

/// The ground's textures, pixels square: a tile's, which on those of size 2 is as
/// sharp as the imagery, and one's with the sharp imagery around the airport.
const TEXTURE: usize = 512;
const SHARP_TEXTURE: usize = 1024;
/// At most so many cells of the ground's go to a tile's side.
const CELLS: usize = 64;
/// A tile's skirt hangs this many of its own cells below its edge.
const SKIRT_CELLS: f32 = 2.0;
/// The sizes up to which the ground is shaped for the streets, which takes many
/// small cells, and up to which it shows what it is made of close by.
const SHAPED: usize = 1;
const DETAILED: usize = 0;
/// The size of tiles that hold for their quarters, and theirs, what all of them
/// would draw alike: every tree, the water. Each size past it has half as many
/// trees, as much larger as fill the same area.
pub(crate) const COMMON: usize = 3;
/// A pixel, as a share of how far off it is.
const PIXEL: f32 = 1.0 / 600.0;
/// Roof colours, as tools/fetch_terrain.py's ROOF_PALETTE (sRGB).
const ROOF_PALETTE: [[u8; 3]; 6] = [[150, 78, 58], [112, 74, 60], [92, 92, 96], [140, 142, 144], [175, 170, 160], [70, 68, 66]];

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

/// What the ground looks like.
pub(crate) enum Land {
    /// The generated valley's.
    Valley,
    /// A real place's, under its imagery: all of it, and sharp over the square
    /// around the airport.
    Place {
        water: &'static Water,
        imagery: Imagery,
        sharp: (Imagery, [f32; 4]),
        /// What it looks like close by: see `detail`.
        detail: TextureView,
    },
}

/// The species of trees as impostors.
pub(crate) struct Woods {
    /// Each one's middle over its foot and its radius, for the model's height.
    pub shapes: Vec<(Vec3, f32)>,
    /// Holds the atlases all of them draw with, and its materials without them.
    pub atlases: AssetMesh,
    pub materials: Vec<Material<'static>>,
}

/// All that tiles are built from. It keeps what was open when it was made: the
/// menu's valley still draws once a place is.
pub(crate) struct Source {
    pub ground: std::sync::Arc<Terrain>,
    pub scene: &'static Scene,
    pub network: &'static Network,
    pub land: Land,
    pub woods: Woods,
    uploads: Uploads,
    /// Row by row, `across` a side.
    plots: Vec<Plot>,
    across: usize,
    /// Holds the streets' pictures.
    pictures: AssetMesh,
}

impl Land {
    /// The open place's, by its place.json.
    pub fn place(uploads: &Uploads, info: &serde_json::Value, ground: &Terrain) -> Result<Self, String> {
        let (site, sharp) = (Site::new(info)?, areas(info)?.1);
        if sharp.iter().any(|edge| (edge + ground.half_extent) % Tile::side(SHAPED) != 0.0) {
            return Err(format!("place.json: detail_area {sharp:?} is not of whole tiles of {} m", Tile::side(SHAPED)));
        }
        let side = crate::detail::SIZE as u32;
        Ok(Self::Place {
            water: place_water().ok_or("No place is open to build")?,
            imagery: Imagery { site, zoom: PLACE_ZOOM },
            sharp: (Imagery { site, zoom: DETAIL_ZOOM }, sharp),
            detail: uploads.create_texture(&TextureData { width: side, height: side, pixels: &crate::detail::map() }, TextureKind::Color),
        })
    }
}

/// The mountains a river or the glass shows: every sample of the open place's
/// ground, as it is drawn close by, so a river's banks meet its surface in a
/// mirror.
pub(crate) fn reflected(uploads: &Uploads, info: &serde_json::Value) -> Result<AssetMesh, String> {
    let ground = ground();
    let water = place_water().ok_or("No place is open to reflect")?;
    let patch = Patch { row: 0, column: 0, cells: [ground.size - 1; 2], stride: 1 };
    let picture = Imagery { site: Site::new(info)?, zoom: PLACE_ZOOM }.picture(patch.area(&ground), 256, 8)?;
    crate::ground::build(uploads, &ground, water, None, patch, &Cover::Vertices(picture), None, 0.0, true)
}

impl Source {
    /// Of the ground that is open.
    pub fn new(uploads: Uploads, land: Land, woods: Woods) -> Result<Self, String> {
        let (ground, scene, network) = (ground(), scene(), network());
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
        let pictures = streets::pictures(&uploads)?;
        Ok(Self { ground, scene, network, land, woods, uploads, plots, across, pictures })
    }

    /// The meshes of `tile`, on whichever thread asks.
    pub fn build(&self, tile: Tile) -> Result<Built, String> {
        let span = 1 << tile.size;
        let rows = tile.z * span..((tile.z + 1) * span).min(self.across);
        let columns = tile.x * span..((tile.x + 1) * span).min(self.across);
        let plots: Vec<&Plot> = rows.flat_map(|row| &self.plots[row * self.across..][columns.clone()]).collect();
        let mut meshes = [const { None }; Kind::ALL.len()];
        for kind in Kind::ALL.into_iter().filter(|&kind| self.holds(kind, tile.size)) {
            meshes[kind as usize] = match kind {
                Kind::Ground => self.ground(tile)?,
                Kind::Buildings => self.buildings(tile, &plots)?,
                Kind::Trees => self.trees(tile, &plots)?,
                Kind::Water => self.water(tile)?,
                Kind::Streets => match streets::level(tile.size) {
                    Some(level) => streets::build(&self.uploads, &self.pictures, self.network, &self.ground, &plots, level)?,
                    None => None,
                },
                Kind::Glow => streets::glow(&self.uploads, &plots, tile.size)?,
            };
        }
        Ok(Built {
            meshes,
            parts: tile.parts(&self.ground),
            // The size drawn, or about to be, wherever they reach.
            lights: if tile.size == SHAPED { plots.iter().flat_map(|plot| &plot.lamps).map(streets::light).collect() } else { Vec::new() },
        })
    }

    fn ground(&self, tile: Tile) -> Result<Option<AssetMesh>, String> {
        let ground = &self.ground;
        let area = tile.area(ground);
        let Land::Place { water, imagery, sharp: (sharp, [x0, z0, x1, z1]), detail } = &self.land else {
            let mut mesh = Mesh::default();
            build_terrain(area, &mut mesh);
            return mesh.build(&self.uploads, &[Material { roughness: 0.95, double_sided: false, ..Default::default() }]);
        };
        let [left, near, right, far] = area.map(|at| ((at + ground.half_extent) / ground.step).round() as usize);
        let stride = ((Tile::side(tile.size) / ground.step) as usize / CELLS).max(1);
        assert!((right - left) % stride == 0 && (far - near) % stride == 0, "the ground has whole cells for every size of tile");
        let patch = Patch { row: near, column: left, cells: [(right - left) / stride, (far - near) / stride], stride };
        // The tiles up to the size the sharp imagery is cut by lie all inside it
        // or all outside.
        let inside = area[0] >= *x0 && area[1] >= *z0 && area[2] <= *x1 && area[3] <= *z1;
        let picture = if tile.size <= SHAPED && inside {
            sharp.picture(area, SHARP_TEXTURE, 1)?
        } else {
            // As sharp as the imagery is, but no larger than TEXTURE.
            imagery.picture(area, TEXTURE >> 2usize.saturating_sub(tile.size), 1 << tile.size.saturating_sub(2))?
        };
        let grading = (tile.size <= SHAPED).then_some(&self.network.grading);
        let skirt = SKIRT_CELLS * ground.step * stride as f32;
        let detail = (tile.size <= DETAILED).then_some(detail);
        crate::ground::build(&self.uploads, ground, water, grading, patch, &Cover::Texture(picture), detail, skirt, false).map(Some)
    }

    /// The walls and roofs, without what is less than half a pixel from as near
    /// as the tile is drawn.
    fn buildings(&self, tile: Tile, plots: &[&Plot]) -> Result<Option<AssetMesh>, String> {
        let error = if tile.size <= SHAPED { 0.0 } else { Tile::within(tile.size - 1) * PIXEL / 2.0 };
        let mut mesh = Mesh::default();
        for &i in plots.iter().flat_map(|plot| &plot.buildings) {
            let Some(building) = simpler(&self.scene.scenery.buildings[i as usize], error) else { continue };
            let paint = &self.scene.paints[i as usize];
            let raised = building.raise(&self.ground);
            let roof = Vec3::from_array(ROOF_PALETTE[paint.roof].map(f32::from)) / 255.0;
            for (material, triangles, color) in [(0, raised.walls, WALLS[paint.wall % WALLS.len()]), (1, raised.roof, roof)] {
                for corners in triangles {
                    mesh.tri(material, corners.map(Vec3::from_array), [Vec3::from_array(normal_of(corners)).normalize(); 3], color);
                }
            }
        }
        // Walls face outward and roofs up: `Building::raise` winds them so.
        let surface = |roughness| Material { roughness, double_sided: false, ..Default::default() };
        mesh.build(&self.uploads, &[surface(0.9), surface(0.75)])
    }

    /// The trees as impostors.
    fn trees(&self, tile: Tile, plots: &[&Plot]) -> Result<Option<AssetMesh>, String> {
        let fewer = (1 << tile.size.saturating_sub(COMMON)) as f32;
        let mut mesh = Mesh::default();
        for &i in plots.iter().flat_map(|plot| &plot.trees) {
            // Those left from further off are among those left from nearer.
            if hash(i as i32, 0, 97) * fewer >= 1.0 {
                continue;
            }
            let (tree, look) = (&self.scene.scenery.trees[i as usize], &self.scene.looks[i as usize]);
            let turned = Quat::from_rotation_y(look.turn);
            // Every corner at the crown's centre, its UV the corner's signed
            // half-size, which the shader turns toward the view, and its
            // tangent the tree's own X.
            let (middle, half) = self.crown(i, fewer.sqrt());
            let corner = |sx: f32, sy: f32| AssetVertex {
                position: middle.to_array(),
                normal: [0.0, 1.0, 0.0],
                color: [look.tint; 3],
                material: 0.0,
                uv: [sx * half, sy * half],
                tangent: (turned * Vec3::X).extend(1.0).to_array(),
            };
            mesh.part(tree.kind).extend([corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)]);
        }
        mesh.build(&self.uploads, &self.woods.materials)?.map(|mesh| mesh.sharing_materials(&self.woods.atlases)).transpose()
    }

    /// Where tree `i` stands.
    pub fn foot(&self, i: u32) -> Vec3 {
        let at = self.scene.scenery.trees[i as usize].at;
        Vec3::new(at[0], self.network.grading.height(&self.ground, at) - TREE_SUNK, at[1])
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
        let Land::Place { water, .. } = &self.land else { return Ok(None) };
        let mut mesh = Mesh::default();
        build_water(water, tile.area(&self.ground), &mut mesh);
        // Glacial meltwater: green-grey, not the blue of a lake.
        mesh.build(&self.uploads, &[Material { water: true, base_color: [0.07, 0.15, 0.14, 1.0], roughness: 0.05, ..Default::default() }])
    }
}

impl Woods {
    /// Their `shapes`, and the impostors tools/build_trees.py made of them.
    pub fn new(uploads: &Uploads, shapes: Vec<(Vec3, f32)>, impostors: &[cheet_scene::cheetmesh::CheetMesh]) -> Result<Self, String> {
        assert_eq!(impostors.len(), SPECIES.len(), "every species has its impostor");
        let textured = impostors
            .iter()
            .map(|m| {
                let mut material = m.materials[0].material(|i| {
                    Ok::<_, String>((i >= 0).then(|| {
                        let t = &m.textures[i as usize];
                        TextureData { width: t.width, height: t.height, pixels: &t.pixels[..] }
                    }))
                })?;
                material.impostor_near = TREE_NEAR;
                Ok(material)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let materials = textured.iter().map(|material| Material { textures: Default::default(), ..material.clone() }).collect::<Vec<Material<'static>>>();
        let mut sample = Mesh::default();
        sample.flat(0, [Vec3::ZERO, Vec3::Z, Vec3::X], Vec3::ONE);
        let atlases = sample.build(uploads, &textured)?.expect("the sample has a triangle");
        Ok(Self { shapes, atlases, materials })
    }
}

/// `building` with fewer corners, none of its outline further than `error`
/// metres from where it was, its roof flat if it falls by less, and none of it
/// if that is all there is of it.
fn simpler(building: &Building, error: f32) -> Option<Building> {
    let mut building = building.clone();
    if error == 0.0 {
        return Some(building);
    }
    let [low, high] = building.bounds();
    if (high[0] - low[0]).max(high[1] - low[1]).max(building.ridge) < error {
        return None;
    }
    if building.ridge - building.eave < error {
        let height = (building.ridge + building.eave) / 2.0;
        (building.eave, building.ridge) = (height, height);
    }
    let ring = &mut building.ring;
    // Each corner takes at least one of them away.
    while ring.len() > 4 {
        let n = ring.len();
        let away = |i: usize| {
            let [before, at, after] = [ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]].map(glam::Vec2::from_array);
            let along = after - before;
            let share = ((at - before).dot(along) / along.length_squared().max(1e-6)).clamp(0.0, 1.0);
            at.distance(before + along * share)
        };
        let (least, i) = (0..n).map(|i| (away(i), i)).min_by(|a, b| a.0.total_cmp(&b.0)).expect("it has corners");
        if least >= error {
            break;
        }
        ring.remove(i);
    }
    Some(building)
}

/// A place's rivers and lakes in `area`: a sheet at the water's level, over the
/// bed the ground sinks to under it. Between the corners of the water's cells the
/// sheet is cut where the shore crosses (marching triangles), so it runs
/// smoothly instead of in steps.
fn build_water(water: &Water, area: [f32; 4], mesh: &mut Mesh) {
    let n = water.size;
    let inside = |c: usize, r: usize| water.inside[r * (n + 1) + c];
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
