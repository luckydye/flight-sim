//! The world around the airfield, built once: terrain shaped by
//! `flight_core::terrain` and coloured by what grows there, the lake, forest,
//! villages and streets, and the airfield. Each is an asset mesh in world
//! coordinates, placed every frame by the floating origin (shifted by the
//! aircraft's position) rather than rebuilt.
use crate::geometry::{
    build_world_airport_landmarks, build_world_markings, build_world_runway, build_world_side_objects,
    push_ground_rect, Pose, C_TAXIWAY, C_YELLOW, RUNWAY_FAR_Z, RUNWAY_NEAR_Z,
};
use crate::ground::{Cover, Patch};
use crate::streets::Streets;
use crate::imagery::{areas, Imagery, Site, DETAIL_ZOOM, PLACE_ZOOM};
use cheet_renderer::wgpu::TextureView;
use cheet_renderer::{AssetInstance, AssetVertex, DrawRange, Light, Material, Renderer, SkinVertex, TextureData, TextureKind, Vertex};
use cheet_core::scenery::normal_of;
use cheet_core::sway::{Sway, STIFFNESS};
use flight_core::scenery::{is_forest, scene, Scene, SPECIES};
use flight_core::streets::{network, Grading};
use flight_core::terrain::{
    field_distance, ground, ground_height, ground_normal, hash, lake_distance, place_water, LAKE_CENTER, LAKE_LEVEL,
    LAKE_RADII, TERRAIN_HALF_EXTENT,
};
use flight_core::water::Water;
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::f32::consts::TAU;

/// Terrain cell size: fields are whole numbers of cells.
const CELL: f32 = 100.0;
/// Fields: blocks of cells, each sown with one crop.
const FIELD_SIZE: (f32, f32) = (400.0, 300.0);

// sRGB albedo, as the renderer reads vertex colour.
const MEADOW: Vec3 = Vec3::new(0.40, 0.50, 0.24);
const PASTURE: Vec3 = Vec3::new(0.46, 0.56, 0.28);
const WHEAT: Vec3 = Vec3::new(0.70, 0.61, 0.36);
const BARLEY: Vec3 = Vec3::new(0.60, 0.58, 0.33);
const SOIL: Vec3 = Vec3::new(0.43, 0.33, 0.23);
const RAPESEED: Vec3 = Vec3::new(0.74, 0.70, 0.22);
const FOREST_FLOOR: Vec3 = Vec3::new(0.20, 0.29, 0.14);
const ROCK: Vec3 = Vec3::new(0.46, 0.44, 0.40);
const ALPINE: Vec3 = Vec3::new(0.38, 0.43, 0.27);
const MOWN: Vec3 = Vec3::new(0.38, 0.52, 0.22);
const SHORE: Vec3 = Vec3::new(0.44, 0.40, 0.30);
const WALLS: [Vec3; 4] = [
    Vec3::new(0.86, 0.82, 0.74),
    Vec3::new(0.80, 0.74, 0.62),
    Vec3::new(0.90, 0.88, 0.84),
    Vec3::new(0.74, 0.70, 0.66),
];

/// The world's meshes, registered with the renderer.
pub struct World {
    /// Drawn every frame.
    meshes: Vec<u32>,
    /// A real place's ground, drawn as the aircraft's distance picks.
    terrain: Option<Terrain>,
    forest: Option<Forest>,
    streets: Option<Streets>,
}

/// How near a tile must be, in its own widths, to give way to its four
/// children: at 2, every tile spans at most half its distance, so its
/// samples lie at most 1/120 of the way to it apart.
const SPLIT: f32 = 2.0;
/// The ground nearer than this, metres, is shaped for the streets, as long as the
/// nearer of them draw on it. Shaping takes many small cells, and the far streets
/// show through the ground, or its picture shows them.
const SHAPED: f32 = 1_500.0 * (1.0 + cheet_renderer::IMPOSTOR_FADE);

/// A real place's ground: a quadtree of tiles, the place at level 0, each
/// level's tiles row by row.
struct Terrain {
    half: f32,
    levels: Vec<Vec<u32>>,
    /// The leaves again, shaped for the streets: those within `SHAPED`.
    shaped: Vec<u32>,
    /// The sharp patches' rectangle (x0, z0, x1, z1), cut out of the leaves:
    /// tiles over it always give way down to them, as the patches always draw.
    detail: [f32; 4],
    /// The whole place, coarse and coloured, for the traced reflections.
    reflected: Option<u32>,
}

impl Terrain {
    /// The tiles to draw from tile (tx, tz) of level down.
    fn pick(&self, aircraft: Vec3, level: usize, tx: usize, tz: usize, out: &mut Vec<u32>) {
        let across = 1usize << level;
        let side = 2.0 * self.half / across as f32;
        let (x0, z0) = (-self.half + tx as f32 * side, -self.half + tz as f32 * side);
        let (x1, z1) = (x0 + side, z0 + side);
        let away = Vec3::new(
            (x0 - aircraft.x).max(aircraft.x - x1).max(0.0),
            aircraft.y.max(0.0),
            (z0 - aircraft.z).max(aircraft.z - z1).max(0.0),
        );
        let [dx0, dz0, dx1, dz1] = self.detail;
        let detail = x0 < dx1 && dx0 < x1 && z0 < dz1 && dz0 < z1;
        if level + 1 < self.levels.len() && (detail || away.length() < SPLIT * side) {
            for child in 0..4 {
                self.pick(aircraft, level + 1, 2 * tx + (child & 1), 2 * tz + (child >> 1), out);
            }
        } else {
            let near = level + 1 == self.levels.len() && away.length() < SHAPED;
            out.push(if near { &self.shaped } else { &self.levels[level] }[tz * across + tx]);
        }
    }
}

/// Orders triangles so that those near each other follow each other, on a curve
/// through squares of the ground (Morton's): the renderer leaves out runs of
/// them that a view or a shadow does not reach.
pub(crate) fn gather(vertices: &[AssetVertex], indices: &mut [u32]) {
    const SQUARE: f32 = 32.0;
    let spread = |v: f32| (0..16).fold(0u32, |bits, i| bits | ((v / SQUARE + 32_768.0) as u32 >> i & 1) << (2 * i));
    let (triangles, _) = indices.as_chunks_mut::<3>();
    triangles.sort_by_cached_key(|corners| {
        let [x, _, z] = vertices[corners[0] as usize].position;
        spread(x) | spread(z) << 1
    });
}

/// Triangles by material, as one asset mesh draws them.
#[derive(Default)]
pub(crate) struct Mesh {
    /// Per material: vertices, as triangles.
    pub(crate) parts: Vec<Vec<AssetVertex>>,
}

impl Mesh {
    /// The vertices drawn with `material`.
    pub(crate) fn part(&mut self, material: usize) -> &mut Vec<AssetVertex> {
        if self.parts.len() <= material {
            self.parts.resize_with(material + 1, Vec::new);
        }
        &mut self.parts[material]
    }

    fn tri(&mut self, material: usize, corners: [Vec3; 3], normals: [Vec3; 3], color: Vec3) {
        let part = self.part(material);
        for (p, n) in corners.into_iter().zip(normals) {
            part.push(AssetVertex {
                position: p.to_array(),
                normal: n.to_array(),
                color: color.to_array(),
                material: 0.0,
                uv: [0.0; 2],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }

    /// A flat triangle, facing the way its winding says (counter-clockwise).
    pub(crate) fn flat(&mut self, material: usize, corners: [Vec3; 3], color: Vec3) {
        let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]).normalize_or(Vec3::Y);
        self.tri(material, corners, [normal; 3], color);
    }

    pub(crate) fn quad(&mut self, material: usize, [a, b, c, d]: [Vec3; 4], color: Vec3) {
        self.flat(material, [a, b, c], color);
        self.flat(material, [a, c, d], color);
    }

    /// Greybox geometry (the airfield's builders), as it is.
    pub(crate) fn greybox(&mut self, material: usize, vertices: &[Vertex]) {
        for t in vertices.chunks_exact(3) {
            let p = t.iter().map(|v| Vec3::from_array(v.position)).collect::<Vec<_>>();
            let n = t.iter().map(|v| Vec3::from_array(v.normal)).collect::<Vec<_>>();
            self.tri(material, [p[0], p[1], p[2]], [n[0], n[1], n[2]], Vec3::from_array(t[0].color));
        }
    }

    /// Its vertices, each corner that triangles share once, its triangles and
    /// each material's range of them.
    pub(crate) fn flatten(self) -> (Vec<AssetVertex>, Vec<u32>, Vec<DrawRange>) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut ranges = Vec::new();
        let mut seen = HashMap::<[u32; 15], u32>::new();
        for (material, part) in self.parts.into_iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            let first = indices.len();
            ranges.push(DrawRange { first: first as u32, count: part.len() as u32, material });
            indices.extend(part.into_iter().map(|corner| {
                let AssetVertex { position: [x, y, z], normal: [nx, ny, nz], color: [r, g, b], uv: [u, v], tangent: [tx, ty, tz, tw], .. } = corner;
                *seen.entry([x, y, z, nx, ny, nz, r, g, b, u, v, tx, ty, tz, tw].map(f32::to_bits)).or_insert_with(|| {
                    vertices.push(corner);
                    vertices.len() as u32 - 1
                })
            }));
            gather(&vertices, &mut indices[first..]);
        }
        (vertices, indices, ranges)
    }

    fn upload(self, renderer: &mut Renderer, materials: &[Material]) -> Result<u32, String> {
        let (vertices, indices, ranges) = self.flatten();
        let mesh = renderer.create_asset_mesh(&vertices, &indices, &ranges, materials)?.untraced();
        let id = crate::assets::next_mesh_id();
        renderer.set_instance_mesh(id, mesh)?;
        Ok(id)
    }
}

/// The ground's textures, pixels square: a tile's, a leaf's, which keeps the
/// imagery's resolution, and a sharp patch's.
const TILE_TEXTURE: usize = 512;
const LEAF_TEXTURE: usize = 1024;
const DETAIL_TEXTURE: usize = 2048;
/// A tile's skirt hangs this many of its own cells below its edge.
const SKIRT_CELLS: f32 = 2.0;
/// The sharp patches' side, metres.
const DETAIL_PATCH: f32 = 800.0;

/// A world being built a step at a time, so a window can keep answering
/// (and drawing) between the steps.
pub struct WorldLoader {
    place: Option<String>,
    dir: std::path::PathBuf,
    info: serde_json::Value,
    /// What the ground is being covered with.
    imagery: Option<Imagery>,
    /// And what it looks like close by, shared by all of it.
    detail: Option<TextureView>,
    stage: Stage,
    levels: Vec<Vec<u32>>,
    /// The leaves near by.
    shaped: Vec<u32>,
    meshes: Vec<u32>,
    reflected: Option<u32>,
    forest: Option<Forest>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Stage {
    Start,
    /// The next tile to load: its level and its index in that level.
    Tiles(usize, usize),
    Reflection,
    /// The next sharp patch around the airport.
    Detail(usize),
    Airfield,
    Forest,
    Water,
    Buildings,
    Streets,
}

impl WorldLoader {
    /// The world at place (a folder of assets/terrain, made by
    /// tools/fetch_terrain.py), or the generated one without. Its ground is
    /// already open, and its imagery downloaded: see
    /// `flight_core::terrain::open_place` and `crate::imagery::download`.
    pub fn new(place: Option<&str>) -> Self {
        Self {
            place: place.map(str::to_owned),
            dir: std::path::Path::new("assets/terrain").join(place.unwrap_or("")),
            info: serde_json::Value::Null,
            imagery: None,
            detail: None,
            stage: Stage::Start,
            levels: Vec::new(),
            shaped: Vec::new(),
            meshes: Vec::new(),
            reflected: None,
            forest: None,
        }
    }

    /// What the next step loads, for a loading screen.
    pub fn status(&self) -> String {
        match self.stage {
            Stage::Start => "Terrain (imagery: basemap.at)".into(),
            Stage::Tiles(level, _) => format!("Terrain (imagery: basemap.at), level {}/{}", level + 1, self.levels.len().max(level + 1)),
            Stage::Detail(_) => "Airport (imagery: basemap.at)".into(),
            stage => format!("{stage:?}"),
        }
    }

    fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let place = self.place.as_deref().unwrap_or("");
        std::fs::read(self.dir.join(name)).map_err(|e| format!("{}: {e} (run tools/fetch_terrain.py -- {place})", self.dir.join(name).display()))
    }

    /// Builds the next part: the world once the last is done.
    pub fn step(&mut self, renderer: &mut Renderer) -> Result<Option<World>, String> {
        if self.place.is_none() {
            return World::generated(renderer).map(Some);
        }
        let number = |info: &serde_json::Value, key: &str| info[key].as_f64().ok_or(format!("place.json: no {key}"));
        match self.stage {
            Stage::Start => {
                let info: serde_json::Value = serde_json::from_slice(&self.read("place.json")?).map_err(|e| e.to_string())?;
                let levels = info["tiles"]["levels"].as_u64().ok_or("place.json: no tiles (run tools/fetch_terrain.py again)")? as usize;
                self.levels = vec![Vec::new(); levels];
                self.imagery = Some(Imagery::new(Site::new(&info)?, areas(&info)?.0, PLACE_ZOOM));
                let side = crate::detail::SIZE as u32;
                self.detail = Some(renderer.create_texture(&TextureData { width: side, height: side, pixels: &crate::detail::map() }, TextureKind::Color));
                self.info = info;
                self.stage = Stage::Tiles(0, 0);
            }
            Stage::Tiles(level, i) => {
                let ground = ground();
                let across = 1usize << level;
                let cells = number(&self.info["tiles"], "cells")? as usize;
                let span = (ground.size - 1) / across;
                let patch = Patch { row: i / across * span, column: i % across * span, cells, stride: span / cells };
                let leaf = level + 1 == self.levels.len();
                let imagery = self.imagery.as_mut().expect("the first stage opens the imagery");
                let cover = Cover::Texture(imagery.picture(patch.area(&ground), if leaf { LEAF_TEXTURE } else { TILE_TEXTURE })?);
                let skirt = SKIRT_CELLS * ground.step * patch.stride as f32;
                // Cells under the sharp patches are theirs: they always draw
                // with the leaves around them.
                let cut = leaf.then_some(areas(&self.info)?.1);
                // Only the leaves are ever close enough to show any.
                let detail = leaf.then(|| self.detail.as_ref().expect("the first stage paints the detail"));
                let gradings = if leaf { &[None, Some(grading())][..] } else { &[None] };
                let ids = crate::ground::upload(renderer, &ground, water(), gradings, patch, &cover, detail, skirt, cut, false)?;
                self.levels[level].push(ids[0]);
                self.shaped.extend(&ids[1..]);
                self.stage = if i + 1 < across * across {
                    Stage::Tiles(level, i + 1)
                } else if level + 1 < self.levels.len() {
                    Stage::Tiles(level + 1, 0)
                } else {
                    Stage::Reflection
                };
            }
            Stage::Reflection => {
                // The mountains a river or the glass shows: every sample of
                // the ground, as it is drawn close by, so a river's banks
                // meet its surface in a mirror.
                let ground = ground();
                let patch = Patch { row: 0, column: 0, cells: ground.size - 1, stride: 1 };
                let imagery = self.imagery.as_mut().expect("the first stage opens the imagery");
                let cover = Cover::Vertices(imagery.picture(patch.area(&ground), 2048)?.shrunk(8));
                self.reflected = crate::ground::upload(renderer, &ground, water(), &[None], patch, &cover, None, 0.0, None, true)?.pop();
                self.imagery = Some(Imagery::new(Site::new(&self.info)?, areas(&self.info)?.1, DETAIL_ZOOM));
                self.stage = Stage::Detail(0);
            }
            Stage::Detail(i) => {
                // The sharp patches around the airport, cut out of the leaves.
                let ground = ground();
                let [x0, z0, x1, z1] = areas(&self.info)?.1;
                let (columns, rows) = (((x1 - x0) / DETAIL_PATCH) as usize, ((z1 - z0) / DETAIL_PATCH) as usize);
                let cell = |at: f32| ((at + ground.half_extent) / ground.step).round() as usize;
                let cells = (DETAIL_PATCH / ground.step) as usize;
                let patch = Patch { row: cell(z0) + i / columns * cells, column: cell(x0) + i % columns * cells, cells, stride: 1 };
                let imagery = self.imagery.as_mut().expect("the last stage opened the imagery");
                let cover = Cover::Texture(imagery.picture(patch.area(&ground), DETAIL_TEXTURE)?);
                self.meshes.extend(crate::ground::upload(renderer, &ground, water(), &[Some(grading())], patch, &cover, self.detail.as_ref(), 0.0, None, false)?);
                self.stage = if i + 1 < columns * rows { Stage::Detail(i + 1) } else { Stage::Airfield };
            }
            Stage::Airfield => {
                self.imagery = None;
                self.detail = None;
                // Only the runway's paint: the imagery has the paving, taxiways,
                // aprons and buildings.
                let mut out = Vec::new();
                build_world_markings(&mut out, Pose::IDENTITY);
                let mut airfield = Mesh::default();
                airfield.greybox(0, &out);
                // Paint on the runway, which casts no shadow of its own.
                self.meshes.push(airfield.upload(renderer, &[Material { roughness: 0.95, casts_shadow: false, ..Default::default() }])?);
                self.stage = Stage::Forest;
            }
            Stage::Forest => {
                self.forest = Some(Forest::plant(renderer)?);
                self.stage = Stage::Water;
            }
            Stage::Water => {
                let mut surface = Mesh::default();
                let area = build_water(water(), &mut surface);
                eprintln!("Water: {:.2} km²", area / 1e6);
                // Glacial meltwater: green-grey, not the blue of a lake.
                let material = Material { water: true, base_color: [0.07, 0.15, 0.14, 1.0], roughness: 0.05, ..Default::default() };
                self.meshes.push(surface.upload(renderer, &[material])?);
                self.stage = Stage::Buildings;
            }
            Stage::Buildings => {
                build_buildings(renderer, &mut self.meshes)?;
                self.stage = Stage::Streets;
            }
            Stage::Streets => {
                let streets = Streets::build(renderer)?;
                let detail = areas(&self.info)?.1;
                let terrain = Terrain { half: number(&self.info, "half_extent")? as f32, levels: std::mem::take(&mut self.levels), shaped: std::mem::take(&mut self.shaped), detail, reflected: self.reflected };
                return Ok(Some(World { meshes: std::mem::take(&mut self.meshes), terrain: Some(terrain), forest: self.forest.take(), streets: Some(streets) }));
            }
        }
        Ok(None)
    }
}

impl World {
    /// Nothing yet: what draws while a [`WorldLoader`] works.
    pub fn empty() -> Self {
        Self { meshes: Vec::new(), terrain: None, forest: None, streets: None }
    }

    /// The world at place, all at once.
    pub fn build(renderer: &mut Renderer, place: Option<&str>) -> Result<Self, String> {
        let mut loader = WorldLoader::new(place);
        loop {
            if let Some(world) = loader.step(renderer)? {
                return Ok(world);
            }
        }
    }

    /// Takes its meshes from the renderer, for another world to stand there.
    pub fn remove(self, renderer: &mut Renderer) {
        let terrain = self.terrain.into_iter().flat_map(|terrain| terrain.levels.into_iter().flatten().chain(terrain.shaped).chain(terrain.reflected));
        let forest = self.forest.into_iter().flat_map(|forest| forest.tiles.into_iter().chain(forest.models).chain(forest.bendy));
        let streets: Vec<u32> = self.streets.iter().flat_map(Streets::meshes).collect();
        for mesh in self.meshes.into_iter().chain(terrain).chain(forest).chain(streets) {
            renderer.remove_instance_mesh(mesh);
        }
    }

    fn generated(renderer: &mut Renderer) -> Result<Self, String> {
        let ground = || Material { roughness: 0.95, double_sided: false, ..Default::default() };
        let water = Material { water: true, base_color: [0.05, 0.15, 0.18, 1.0], roughness: 0.05, ..Default::default() };
        let mut meshes = Vec::new();
        let mut terrain = Mesh::default();
        build_terrain(&mut terrain);
        build_lake(&mut terrain);
        meshes.push(terrain.upload(renderer, &[ground(), water])?);
        build_buildings(renderer, &mut meshes)?;
        let mut airfield = Mesh::default();
        build_airfield(&mut airfield);
        // The greybox builders' winding is not to be trusted.
        meshes.push(airfield.upload(renderer, &[Material { double_sided: true, ..ground() }])?);
        Ok(Self { meshes, terrain: None, forest: Some(Forest::plant(renderer)?), streets: Some(Streets::build(renderer)?) })
    }

    /// The world's instances, shifted so the aircraft is at the origin.
    /// `eye` is the camera in the world: the real trees stand around it, as
    /// the impostors fade out near it, those of `sways` bent and shaking at
    /// `time`, in seconds. The street lamps glow if `lit`.
    pub fn instances(&self, aircraft: Vec3, eye: Vec3, sways: &[Sway], time: f32, lit: bool, out: &mut Vec<AssetInstance>) {
        let transform = Mat4::from_translation(-aircraft).to_cols_array();
        out.extend(self.meshes.iter().map(|&mesh| AssetInstance::new(mesh, transform)));
        if let Some(terrain) = &self.terrain {
            let mut tiles = Vec::new();
            terrain.pick(aircraft, 0, 0, 0, &mut tiles);
            out.extend(tiles.into_iter().map(|mesh| AssetInstance::new(mesh, transform)));
            if let Some(mesh) = terrain.reflected {
                out.push(AssetInstance { reflected_only: true, ..AssetInstance::new(mesh, transform) });
            }
        }
        if let Some(forest) = &self.forest {
            forest.instances(aircraft, eye, sways, time, transform, out);
        }
        if let Some(streets) = &self.streets {
            streets.instances(eye, lit, transform, out);
        }
    }

    /// Builds the streets `eye` comes near, a part a frame, and drops those it
    /// has left behind.
    pub fn stream(&mut self, renderer: &mut Renderer, eye: Vec3) -> Result<(), String> {
        self.streets.as_mut().map_or(Ok(()), |streets| streets.stream(renderer, eye))
    }

    /// The light the street lamps near `eye` cast, shifted as the instances are.
    pub fn lights(&self, aircraft: Vec3, eye: Vec3) -> Vec<Light> {
        self.streets.as_ref().map_or(Vec::new(), |streets| streets.lights(aircraft, eye))
    }
}

/// A place's rivers and lakes: a sheet at the water's level, over the bed the
/// ground sinks to under it. Between the corners of the water's cells the
/// sheet is cut where the shore crosses (marching triangles), so it runs
/// smoothly instead of in steps. Returns the area, m².
fn build_water(water: &Water, mesh: &mut Mesh) -> f32 {
    let n = water.size;
    let inside = |c: usize, r: usize| water.inside[r * (n + 1) + c];
    let corner = |i: usize| i as f32 * water.cell - water.half;
    let at = |x: f32, z: f32| Vec3::new(x, water.level(x, z), z);
    let mut area = 0.0;
    let mut part = |corners: [(f32, f32, f32); 3], mesh: &mut Mesh| {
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
            let [a, b, c] = [poly[0], poly[k], poly[k + 1]].map(|(x, z)| at(x, z));
            area += 0.5 * ((b - a).cross(c - a)).y.abs();
            // Calm water faces straight up whatever the river's fall.
            mesh.tri(0, [a, b, c], [Vec3::Y; 3], Vec3::ONE);
        }
    };
    for r in 0..n {
        for c in 0..n {
            let s = [inside(c, r), inside(c, r + 1), inside(c + 1, r + 1), inside(c + 1, r)];
            if s.iter().all(|&v| v < 0.0) {
                continue;
            }
            let (x0, x1, z0, z1) = (corner(c), corner(c + 1), corner(r), corner(r + 1));
            // a (x0,z0), b (x0,z1), c (x1,z1), d (x1,z0): counter-clockwise
            // from above, as the terrain's.
            let (a, b, cc, d) = ((x0, z0, s[0]), (x0, z1, s[1]), (x1, z1, s[2]), (x1, z0, s[3]));
            part([a, b, cc], mesh);
            part([a, cc, d], mesh);
        }
    }
    area
}

/// The water of the place being loaded.
fn water() -> &'static Water {
    place_water().expect("a place is open before its world is loaded")
}

/// How its ground is shaped for its streets.
fn grading() -> &'static Grading {
    &network().grading
}

/// Buildings are grouped into square tiles this wide, a mesh each.
const BUILDING_TILE: f32 = 1000.0;
/// Roof colours, as tools/fetch_terrain.py's ROOF_PALETTE (sRGB).
const ROOF_PALETTE: [[u8; 3]; 6] = [[150, 78, 58], [112, 74, 60], [92, 92, 96], [140, 142, 144], [175, 170, 160], [70, 68, 66]];

/// The scene's buildings, their walls and roofs a mesh per BUILDING_TILE square.
fn build_buildings(renderer: &mut Renderer, meshes: &mut Vec<u32>) -> Result<(), String> {
    let (scene, ground) = (scene(), ground());
    let mut tiles = std::collections::BTreeMap::<[i32; 2], Mesh>::new();
    for (building, paint) in scene.scenery.buildings.iter().zip(&scene.paints) {
        let [low, high] = building.bounds();
        let mesh = tiles.entry([0, 1].map(|a| ((low[a] + high[a]) / 2.0 / BUILDING_TILE).floor() as i32)).or_default();
        let raised = building.raise(&ground);
        let roof = Vec3::from_array(ROOF_PALETTE[paint.roof].map(f32::from)) / 255.0;
        for (material, triangles, color) in [(0, raised.walls, WALLS[paint.wall % WALLS.len()]), (1, raised.roof, roof)] {
            for corners in triangles {
                let normal = Vec3::from_array(normal_of(corners)).normalize();
                mesh.tri(material, corners.map(Vec3::from_array), [normal; 3], color);
            }
        }
    }
    // Walls face outward and roofs up: `Building::raise` winds them so.
    let surface = |roughness| Material { roughness, double_sided: false, ..Default::default() };
    for mesh in tiles.into_values() {
        meshes.push(mesh.upload(renderer, &[surface(0.9), surface(0.75)])?);
    }
    Ok(())
}

/// Within this many metres of the eye a tree is its real model; just past it
/// (`impostor_model_fade`) that fades into its impostor.
const TREE_NEAR: f32 = 180.0;
/// The impostors' tiles, metres: a mesh each, culled whole, so a shadow page
/// draws only the trees over it.
const FOREST_TILE: f32 = 1000.0;
/// The models' height, metres, and how far their feet reach into the ground.
const TREE_HEIGHT: f32 = 20.0;
const TREE_SUNK: f32 = 0.4;
/// A swaying tree's trunk turns at this many joints over the one at its foot.
const TREE_JOINTS: usize = 8;
/// How far a hard struck tree's branches shake, radians, the swing in rad/s
/// that shakes them so far, and how fast they do, rad/s.
const SHAKE: f32 = 0.05;
const SHAKEN_BY: f32 = 3.0;
const SHAKE_RATE: f32 = 32.0;

/// One tree as it is drawn.
struct Drawn {
    base: Vec3,
    /// The middle of its crown, where its impostor stands.
    middle: Vec3,
    /// Its size against the model's.
    scale: f32,
}

/// The scene's trees, drawn near as their species' models and far as impostor
/// tiles.
pub(crate) struct Forest {
    /// What it was planted from: the menu's valley still draws once a place is
    /// open.
    scene: &'static Scene,
    /// In the scenery's order.
    trees: Vec<Drawn>,
    /// Per species, its model's mesh, and the same with joints up its trunk.
    models: Vec<u32>,
    bendy: Vec<u32>,
    tiles: Vec<u32>,
    /// Holds the impostor atlases the tiles draw with.
    _atlases: Option<cheet_renderer::AssetMesh>,
}

impl Forest {
    fn plant(renderer: &mut Renderer) -> Result<Self, String> {
        let dir = std::path::Path::new("assets/trees");
        let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("{}: {e} (run tools/build_trees.py)", dir.join(name).display()));
        let info: serde_json::Value = serde_json::from_slice(&read("trees.json")?).map_err(|e| e.to_string())?;
        let decode = |name: &str| cheet_scene::cheetmesh::decode(&read(name)?, &mut |name| Err(format!("no library {name}")));
        let (mut models, mut bendy, mut shapes) = (Vec::new(), Vec::new(), Vec::new());
        for name in SPECIES {
            let tree = decode(&format!("{name}.cheetmesh"))?;
            let model = tree.upload(renderer)?.untraced();
            let jointed = tree.upload(renderer)?.untraced().sharing_materials(&model)?;
            let [still, bends] = [crate::assets::next_mesh_id(), crate::assets::next_mesh_id()];
            renderer.set_instance_mesh(still, model)?;
            renderer.set_instance_mesh(bends, jointed)?;
            let joints: Vec<SkinVertex> = tree.vertices.iter().map(|v| joints_at(v.position[1])).collect();
            renderer.set_mesh_skin(bends, &joints, TREE_JOINTS + 1)?;
            models.push(still);
            bendy.push(bends);
            let number = |value: &serde_json::Value| value.as_f64().map(|v| v as f32).ok_or(format!("trees.json: no shape of {name}"));
            let centre = &info[name]["centre"];
            shapes.push((Vec3::new(number(&centre[0])?, number(&centre[1])?, number(&centre[2])?), number(&info[name]["radius"])?));
        }
        let impostors = SPECIES.iter().map(|name| decode(&format!("{name}-impostor.cheetmesh"))).collect::<Result<Vec<_>, _>>()?;
        let impostor_materials = |textured: bool| -> Result<Vec<Material>, String> {
            impostors
                .iter()
                .map(|m| {
                    let source = &m.materials[0];
                    let mut material = source.material(|i| {
                        Ok::<_, String>(if textured && i >= 0 {
                            let t = &m.textures[i as usize];
                            Some(cheet_renderer::TextureData { width: t.width, height: t.height, pixels: &t.pixels[..] })
                        } else {
                            None
                        })
                    })?;
                    material.impostor_near = TREE_NEAR;
                    Ok(material)
                })
                .collect()
        };
        let (scene, ground) = (scene(), ground());
        let mut trees = Vec::with_capacity(scene.looks.len());
        let mut tiles = std::collections::BTreeMap::<[i32; 2], Mesh>::new();
        for (tree, look) in scene.scenery.trees.iter().zip(&scene.looks) {
            let [x, z] = tree.at;
            let base = Vec3::new(x, grading().height(&ground, tree.at) - TREE_SUNK, z);
            let (scale, turned) = (tree.height / TREE_HEIGHT, Quat::from_rotation_y(look.turn));
            // The impostor: every corner at the crown's centre, its UV
            // the corner's signed half-size, which the shader turns
            // toward the view, and its tangent the tree's own X.
            let (centre, radius) = shapes[tree.kind];
            let (middle, half) = (base + turned * centre * scale, radius * scale);
            let corner = |sx: f32, sy: f32| AssetVertex {
                position: middle.to_array(),
                normal: [0.0, 1.0, 0.0],
                color: [look.tint; 3],
                material: 0.0,
                uv: [sx * half, sy * half],
                tangent: (turned * Vec3::X).extend(1.0).to_array(),
            };
            let mesh = tiles.entry(tree.at.map(|v| (v / FOREST_TILE).floor() as i32)).or_default();
            mesh.parts.resize_with(SPECIES.len(), Vec::new);
            let part = &mut mesh.parts[tree.kind];
            part.extend([corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0)]);
            part.extend([corner(-1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)]);
            trees.push(Drawn { base, middle, scale });
        }
        // The atlases upload once, with the first tile; the others draw with
        // its materials.
        let mut template: Option<cheet_renderer::AssetMesh> = None;
        let mut ids = Vec::with_capacity(tiles.len());
        for mesh in tiles.into_values() {
            let (vertices, indices, ranges) = mesh.flatten();
            if template.is_none() {
                template = Some(renderer.create_asset_mesh(&vertices, &indices, &ranges, &impostor_materials(true)?)?.untraced());
            }
            let first = template.as_ref().expect("made above");
            let gpu = renderer.create_asset_mesh(&vertices, &indices, &ranges, &impostor_materials(false)?)?.untraced().sharing_materials(first)?;
            let id = crate::assets::next_mesh_id();
            renderer.set_instance_mesh(id, gpu)?;
            ids.push(id);
        }
        Ok(Self { scene, trees, models, bendy, tiles: ids, _atlases: template })
    }

    /// The impostor tiles, and the real trees near the eye, shifted as
    /// the world is.
    fn instances(&self, aircraft: Vec3, eye: Vec3, sways: &[Sway], time: f32, transform: [f32; 16], out: &mut Vec<AssetInstance>) {
        out.extend(self.tiles.iter().map(|&mesh| AssetInstance::new(mesh, transform)));
        let scene = self.scene;
        let bent: std::collections::BTreeMap<u32, &Sway> = sways.iter().map(|sway| (sway.tree, sway)).collect();
        for index in scene.scenery.trees_near([eye.x, eye.z], TREE_NEAR * (1.0 + cheet_renderer::IMPOSTOR_FADE)) {
            let (drawn, look) = (&self.trees[index as usize], scene.looks[index as usize]);
            let fade = cheet_renderer::impostor_model_fade(TREE_NEAR, drawn.middle.distance(eye));
            if fade <= 0.0 {
                continue;
            }
            let tree = &scene.scenery.trees[index as usize];
            let kind = tree.kind;
            let (mesh, palette) = match bent.get(&index) {
                Some(sway) => (self.bendy[kind], bend(sway, tree.height, look.turn, time)),
                None => (self.models[kind], Vec::new()),
            };
            let m = Mat4::from_scale_rotation_translation(Vec3::splat(drawn.scale), Quat::from_rotation_y(look.turn), drawn.base - aircraft);
            // An instance's tint is linear, the impostor's vertex colour sRGB.
            let shade = ((look.tint + 0.055) / 1.055).powf(2.4);
            out.push(AssetInstance { tint: [shade, shade, shade, 1.0], fade, palette, ..AssetInstance::new(mesh, m.to_cols_array()) });
        }
    }
}

/// The two joints a tree's vertex `y` up its model hangs between.
fn joints_at(y: f32) -> SkinVertex {
    let up = (y / TREE_HEIGHT).clamp(0.0, 1.0) * TREE_JOINTS as f32;
    let below = (up as usize).min(TREE_JOINTS - 1);
    let share = up - below as f32;
    SkinVertex { joints: [below as u16, below as u16 + 1, 0, 0], weights: [1.0 - share, share, 0.0, 0.0] }
}

/// A swaying tree's joints, in the model's space, which stands turned `turn`:
/// each turned about the foot by its height's share of the lean, as
/// [`Sway::point`] has the trunk collide. The branches shake around it, each
/// joint's in its own time, and less as the swing of the tree, `height` tall,
/// dies down.
fn bend(sway: &Sway, height: f32, turn: f32, time: f32) -> Vec<[f32; 16]> {
    let [x, z] = sway.lean;
    let about = Quat::from_rotation_y(-turn) * Vec3::new(z, 0.0, -x);
    // As fast as it swings through the upright, which holds while it slows
    // toward either side.
    let [vx, vz] = sway.rate;
    let swing = (vx * vx + vz * vz + STIFFNESS / height * (x * x + z * z)).sqrt();
    let shake = SHAKE * (swing / SHAKEN_BY).min(1.0).powi(2);
    (0..=TREE_JOINTS)
        .map(|joint| {
            let share = joint as f32 / TREE_JOINTS as f32;
            let phase = time * SHAKE_RATE + sway.tree as f32 % 7.0 + joint as f32 * 2.4;
            // Round the trunk, and up and down about where they grow from it,
            // so the trunk itself stays where it collides.
            let turned = Vec3::new((phase * 1.3).sin() * 0.5, phase.sin(), (phase * 0.8).cos() * 0.5) * shake * share;
            let grown = Vec3::Y * share * TREE_HEIGHT;
            let shaken = Mat4::from_translation(grown) * Mat4::from_quat(Quat::from_scaled_axis(turned)) * Mat4::from_translation(-grown);
            (Mat4::from_quat(Quat::from_scaled_axis(about * share)) * shaken).to_cols_array()
        })
        .collect()
}

/// What grows at (`x`, `z`), as the ground's colour.
fn land_color(x: f32, z: f32) -> Vec3 {
    let height = ground_height(x, z);
    let slope = 1.0 - ground_normal(x, z).y;
    // Mown grass around the runway, taxiway and apron.
    if (-70.0..200.0).contains(&x) && (RUNWAY_FAR_Z - 120.0..RUNWAY_NEAR_Z + 120.0).contains(&z) {
        return MOWN;
    }
    if lake_distance(x, z) < 1.15 {
        return SHORE;
    }
    if slope > 0.22 || height > 520.0 {
        return ROCK;
    }
    if height > 330.0 {
        return ALPINE.lerp(ROCK, ((height - 330.0) / 190.0).clamp(0.0, 1.0));
    }
    if is_forest(x, z) {
        return FOREST_FLOOR;
    }
    // A field: one crop over a block of cells.
    let (fx, fz) = ((x / FIELD_SIZE.0).floor() as i32, (z / FIELD_SIZE.1).floor() as i32);
    let crops = [MEADOW, PASTURE, WHEAT, BARLEY, SOIL, MEADOW, PASTURE, RAPESEED];
    let crop = crops[(hash(fx, fz, 3) * crops.len() as f32) as usize % crops.len()];
    crop * (0.92 + 0.12 * hash(fx, fz, 5))
}

fn build_terrain(mesh: &mut Mesh) {
    let cells = (2.0 * TERRAIN_HALF_EXTENT / CELL) as i32;
    let corner = |ix: i32, iz: i32| {
        let (x, z) = (ix as f32 * CELL - TERRAIN_HALF_EXTENT, iz as f32 * CELL - TERRAIN_HALF_EXTENT);
        // Under the airfield the grass lies a little below the paving, so the
        // two never fight for the same depth seen from the air.
        let sink = 0.15 * (1.0 - (field_distance(x, z) / 200.0).min(1.0));
        (Vec3::new(x, ground_height(x, z) - sink, z), ground_normal(x, z))
    };
    // Heights and normals once per corner.
    let n = (cells + 1) as usize;
    let corners: Vec<(Vec3, Vec3)> = (0..=cells).flat_map(|iz| (0..=cells).map(move |ix| corner(ix, iz))).collect();
    for iz in 0..cells as usize {
        for ix in 0..cells as usize {
            let at = |dx: usize, dz: usize| corners[(iz + dz) * n + ix + dx];
            let [a, b, c, d] = [at(0, 0), at(0, 1), at(1, 1), at(1, 0)];
            let middle = (a.0 + c.0) * 0.5;
            let color = land_color(middle.x, middle.z);
            // Smooth normals, one colour a cell: fields keep their edges.
            mesh.tri(0, [a.0, b.0, c.0], [a.1, b.1, c.1], color);
            mesh.tri(0, [a.0, c.0, d.0], [a.1, c.1, d.1], color);
        }
    }
}

fn build_lake(mesh: &mut Mesh) {
    let centre = Vec3::new(LAKE_CENTER.0, LAKE_LEVEL, LAKE_CENTER.1);
    let sides = 48;
    // A little past the shore, under the land that rises from it.
    let rim = |i: usize| {
        let a = TAU * i as f32 / sides as f32;
        centre + Vec3::new(a.cos() * LAKE_RADII.0 * 1.25, 0.0, a.sin() * LAKE_RADII.1 * 1.25)
    };
    for i in 0..sides {
        mesh.tri(1, [centre, rim(i + 1), rim(i)], [Vec3::Y; 3], Vec3::ONE);
    }
}

fn build_airfield(mesh: &mut Mesh) {
    let mut out = Vec::new();
    let pose = Pose::IDENTITY;
    // Mown strip, the parallel taxiway with its centreline, and links to the
    // runway at both ends and halfway.
    push_ground_rect(&mut out, pose, 26.0, 36.0, RUNWAY_FAR_Z + 15.0, RUNWAY_NEAR_Z - 15.0, 0.03, C_TAXIWAY);
    push_ground_rect(&mut out, pose, 30.8, 31.2, RUNWAY_FAR_Z + 25.0, RUNWAY_NEAR_Z - 25.0, 0.045, C_YELLOW);
    for z in [RUNWAY_NEAR_Z - 30.0, (RUNWAY_NEAR_Z + RUNWAY_FAR_Z) * 0.5, RUNWAY_FAR_Z + 30.0] {
        push_ground_rect(&mut out, pose, 14.0, 30.0, z - 9.0, z + 9.0, 0.025, C_TAXIWAY);
        push_ground_rect(&mut out, pose, 15.0, 31.0, z - 0.2, z + 0.2, 0.04, C_YELLOW);
    }
    build_world_runway(&mut out, pose);
    build_world_markings(&mut out, pose);
    build_world_side_objects(&mut out, pose);
    build_world_airport_landmarks(&mut out, pose);
    mesh.greybox(0, &out);
}
