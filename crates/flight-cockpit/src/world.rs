//! The world around the airfield, built once: terrain shaped by
//! `flight_core::terrain` and coloured by what grows there, the lake, forest,
//! villages and roads, and the airfield. Each is an asset mesh in world
//! coordinates, placed every frame by the floating origin (shifted by the
//! aircraft's position) rather than rebuilt.
use crate::geometry::{
    build_world_airport_landmarks, build_world_markings, build_world_runway, build_world_side_objects,
    push_ground_rect, Pose, C_TAXIWAY, C_YELLOW, RUNWAY_FAR_Z, RUNWAY_NEAR_Z,
};
use crate::ground::{Cover, Patch};
use crate::imagery::{areas, Imagery, Site, DETAIL_ZOOM, PLACE_ZOOM};
use cheet_renderer::{AssetInstance, AssetVertex, DrawRange, Material, Renderer, Vertex};
use flight_core::terrain::{
    fbm, field_distance, ground, ground_height, ground_normal, hash, lake_distance, LAKE_CENTER, LAKE_LEVEL,
    LAKE_RADII, TERRAIN_HALF_EXTENT,
};
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::TAU;

/// Terrain cell size: fields are whole numbers of cells.
const CELL: f32 = 100.0;
/// Trees stand this far from the airfield at most, a grid this fine.
const TREE_RADIUS: f32 = 5_500.0;
const TREE_SPACING: f32 = 34.0;
/// Fields: blocks of cells, each sown with one crop.
const FIELD_SIZE: (f32, f32) = (400.0, 300.0);
/// Villages: centre, and how many houses.
const VILLAGES: [((f32, f32), u32); 5] = [
    ((1_600.0, -2_900.0), 46),
    ((-2_400.0, 1_900.0), 38),
    ((3_600.0, -300.0), 30),
    ((-1_500.0, -4_600.0), 34),
    ((-4_200.0, -1_200.0), 24),
];
/// The highway runs north-south east of the field.
const HIGHWAY_X: f32 = 650.0;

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
const CONIFER: Vec3 = Vec3::new(0.12, 0.22, 0.11);
const BROADLEAF: Vec3 = Vec3::new(0.20, 0.31, 0.13);
const ROAD: Vec3 = Vec3::new(0.25, 0.25, 0.26);
const WALLS: [Vec3; 4] = [
    Vec3::new(0.86, 0.82, 0.74),
    Vec3::new(0.80, 0.74, 0.62),
    Vec3::new(0.90, 0.88, 0.84),
    Vec3::new(0.74, 0.70, 0.66),
];
const ROOFS: [Vec3; 3] = [Vec3::new(0.58, 0.24, 0.16), Vec3::new(0.42, 0.20, 0.15), Vec3::new(0.30, 0.30, 0.32)];

/// The world's meshes, registered with the renderer.
pub struct World {
    /// Drawn every frame.
    meshes: Vec<u32>,
    /// A real place's ground, drawn as the aircraft's distance picks.
    terrain: Option<Terrain>,
    /// A real place's woods.
    forest: Option<Forest>,
}

/// How near a tile must be, in its own widths, to give way to its four
/// children: at 2, every tile spans at most half its distance, so its
/// samples lie at most 1/120 of the way to it apart.
const SPLIT: f32 = 2.0;

/// A real place's ground: a quadtree of tiles, the place at level 0, each
/// level's tiles row by row.
struct Terrain {
    half: f32,
    levels: Vec<Vec<u32>>,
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
            out.push(self.levels[level][tz * across + tx]);
        }
    }
}

/// Triangles by material, as one asset mesh draws them.
#[derive(Default)]
struct Mesh {
    /// Per material: vertices, as triangles.
    parts: Vec<Vec<AssetVertex>>,
}

impl Mesh {
    fn tri(&mut self, material: usize, corners: [Vec3; 3], normals: [Vec3; 3], color: Vec3) {
        if self.parts.len() <= material {
            self.parts.resize_with(material + 1, Vec::new);
        }
        for (p, n) in corners.into_iter().zip(normals) {
            self.parts[material].push(AssetVertex {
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
    fn flat(&mut self, material: usize, corners: [Vec3; 3], color: Vec3) {
        let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]).normalize_or(Vec3::Y);
        self.tri(material, corners, [normal; 3], color);
    }

    fn quad(&mut self, material: usize, [a, b, c, d]: [Vec3; 4], color: Vec3) {
        self.flat(material, [a, b, c], color);
        self.flat(material, [a, c, d], color);
    }

    /// Greybox geometry (the airfield's builders), as it is.
    fn greybox(&mut self, vertices: &[Vertex]) {
        for t in vertices.chunks_exact(3) {
            let p = t.iter().map(|v| Vec3::from_array(v.position)).collect::<Vec<_>>();
            let n = t.iter().map(|v| Vec3::from_array(v.normal)).collect::<Vec<_>>();
            self.tri(0, [p[0], p[1], p[2]], [n[0], n[1], n[2]], Vec3::from_array(t[0].color));
        }
    }

    /// Its vertices, indices and ranges, as an asset mesh takes them.
    fn flatten(self) -> (Vec<AssetVertex>, Vec<u32>, Vec<DrawRange>) {
        let mut vertices = Vec::new();
        let mut ranges = Vec::new();
        for (material, part) in self.parts.into_iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            ranges.push(DrawRange { first: vertices.len() as u32, count: part.len() as u32, material });
            vertices.extend(part);
        }
        let indices: Vec<u32> = (0..vertices.len() as u32).collect();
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
    stage: Stage,
    levels: Vec<Vec<u32>>,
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
            stage: Stage::Start,
            levels: Vec::new(),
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

    /// A map of `key` in place.json, read from `file`.
    fn map(&self, file: &str, key: &str) -> Option<ForestMap> {
        let (map, half, cell) = (self.read(file).ok()?, self.info[key]["half_extent"].as_f64()?, self.info[key]["cell"].as_f64()?);
        Some(ForestMap { half: half as f32, cell: cell as f32, size: ((2.0 * half / cell).round()) as usize, map })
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
                let id = crate::ground::upload(renderer, &ground, patch, &cover, skirt, cut, false)?;
                self.levels[level].push(id);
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
                // the ground, as the water is laid over them, so a river's
                // banks never stand above its surface in a mirror.
                let ground = ground();
                let patch = Patch { row: 0, column: 0, cells: ground.size - 1, stride: 1 };
                let imagery = self.imagery.as_mut().expect("the first stage opens the imagery");
                let cover = Cover::Vertices(imagery.picture(patch.area(&ground), 2048)?.shrunk(8));
                self.reflected = Some(crate::ground::upload(renderer, &ground, patch, &cover, 0.0, None, true)?);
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
                self.meshes.push(crate::ground::upload(renderer, &ground, patch, &cover, 0.0, None, false)?);
                self.stage = if i + 1 < columns * rows { Stage::Detail(i + 1) } else { Stage::Airfield };
            }
            Stage::Airfield => {
                self.imagery = None;
                // Only the runway's paint: the imagery has the paving, taxiways,
                // aprons and buildings.
                let mut out = Vec::new();
                build_world_markings(&mut out, Pose::IDENTITY);
                let mut airfield = Mesh::default();
                airfield.greybox(&out);
                // Paint on the runway, which casts no shadow of its own.
                self.meshes.push(airfield.upload(renderer, &[Material { roughness: 0.95, casts_shadow: false, ..Default::default() }])?);
                self.stage = Stage::Forest;
            }
            Stage::Forest => {
                if let Some(forest) = self.map("forest.bin", "forest") {
                    // Impostor tiles, so a shadow page draws only the trees over it.
                    let grown = Forest::grow(renderer, &forest)?;
                    eprintln!("Forest: {} trees in {} tiles", grown.trees.len(), grown.tiles.len());
                    self.forest = Some(grown);
                }
                self.stage = Stage::Water;
            }
            Stage::Water => {
                if let Some(water) = self.map("water.bin", "water") {
                    let mut surface = Mesh::default();
                    let area = build_water(&water, &mut surface);
                    eprintln!("Water: {:.2} km²", area / 1e6);
                    // Glacial meltwater: green-grey, not the blue of a lake.
                    let material = Material { water: true, base_color: [0.07, 0.15, 0.14, 1.0], roughness: 0.05, ..Default::default() };
                    self.meshes.push(surface.upload(renderer, &[material])?);
                }
                self.stage = Stage::Buildings;
            }
            Stage::Buildings => {
                if let Ok(bytes) = self.read("buildings.bin") {
                    let tiles = build_buildings(&bytes)?;
                    let walls = || Material { roughness: 0.9, double_sided: true, ..Default::default() };
                    let roofs = || Material { roughness: 0.75, double_sided: true, ..Default::default() };
                    let mut count = 0;
                    for (n, mesh) in tiles {
                        count += n;
                        self.meshes.push(mesh.upload(renderer, &[walls(), roofs()])?);
                    }
                    eprintln!("Buildings: {count}");
                }
                let detail = areas(&self.info)?.1;
                let terrain = Terrain { half: number(&self.info, "half_extent")? as f32, levels: std::mem::take(&mut self.levels), detail, reflected: self.reflected };
                return Ok(Some(World { meshes: std::mem::take(&mut self.meshes), terrain: Some(terrain), forest: self.forest.take() }));
            }
        }
        Ok(None)
    }
}

impl World {
    /// Nothing yet: what draws while a [`WorldLoader`] works.
    pub fn empty() -> Self {
        Self { meshes: Vec::new(), terrain: None, forest: None }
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
        let terrain = self.terrain.into_iter().flat_map(|terrain| terrain.levels.into_iter().flatten().chain(terrain.reflected));
        let forest = self.forest.into_iter().flat_map(|forest| forest.tiles.into_iter().chain(forest.models));
        for mesh in self.meshes.into_iter().chain(terrain).chain(forest) {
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
        let mut scenery = Mesh::default();
        build_forest(&mut scenery);
        build_villages(&mut scenery);
        build_roads(&mut scenery);
        meshes.push(scenery.upload(renderer, &[ground()])?);
        let mut airfield = Mesh::default();
        build_airfield(&mut airfield);
        // The greybox builders' winding is not to be trusted.
        meshes.push(airfield.upload(renderer, &[Material { double_sided: true, ..ground() }])?);
        Ok(Self { meshes, terrain: None, forest: None })
    }

    /// The world's instances, shifted so the aircraft is at the origin.
    /// `eye` is the camera in the world: the real trees stand around it, as
    /// the impostors fade out near it.
    pub fn instances(&self, aircraft: Vec3, eye: Vec3, out: &mut Vec<AssetInstance>) {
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
            forest.instances(aircraft, eye, transform, out);
        }
    }
}

/// Where woodland is, read from a place's imagery: per cell, the share of it
/// that looks wooded, 0 to 255.
struct ForestMap {
    half: f32,
    cell: f32,
    size: usize,
    map: Vec<u8>,
}

impl ForestMap {
    fn density(&self, x: f32, z: f32) -> f32 {
        let (cx, cz) = ((x + self.half) / self.cell, (z + self.half) / self.cell);
        if cx < 0.0 || cz < 0.0 || cx >= self.size as f32 || cz >= self.size as f32 {
            return 0.0;
        }
        f32::from(self.map[cz as usize * self.size + cx as usize]) / 255.0
    }
}

/// How far the water lies above the ground it covers at least: deep enough
/// that its body hides the imagery's river beneath, so it reads dark rather
/// than shallow, yet too little to see as a ledge.
const WATER_DEPTH: f32 = 2.0;
/// Over this much of the (smoothed) share past the shore's half, the water
/// shoals from its level to SHORE_FILM over the ground.
const SHORE_FRINGE: f32 = 0.35;
const SHORE_FILM: f32 = 0.3;
/// The water's level is the highest ground within this many metres along it,
/// averaged over as far again: a river's surface runs smooth over its bed,
/// and the elevation data's bumps would otherwise tilt it as steeply as the
/// water shader takes for a fall, whitening it.
const WATER_LEVEL_REACH: f32 = 150.0;

/// The water map's (a place's rivers and lakes) surface: a sheet over the
/// ground, at WATER_DEPTH over the highest of it nearby, sloping down the
/// river smoothly. The map holds each cell's share of water; between cell
/// centres the share is taken as linear and the sheet cut where it crosses
/// one half (marching triangles), so the shore runs smoothly instead of in
/// steps. Returns the area, m².
fn build_water(water: &ForestMap, mesh: &mut Mesh) -> f32 {
    const SHORE: f32 = 0.5;
    let n = water.size;
    let smoothed = smooth_share(water);
    let share = |c: usize, r: usize| smoothed[r * n + c] - SHORE;
    let centre = |i: usize| (i as f32 + 0.5) * water.cell - water.half;
    // The level from the river as mapped, not as blurred: the blur reaches up
    // the banks, and their ground would lift it.
    let level = water_level(water, &|c, r| water.map[r * n + c] >= 128, &|c, r| ground_height(centre(c), centre(r)));
    let at = |x: f32, z: f32| {
        // Between the cells' levels, as the share is.
        let (gx, gz) = ((x + water.half) / water.cell - 0.5, (z + water.half) / water.cell - 0.5);
        let (c, r) = ((gx.floor().max(0.0) as usize).min(n - 2), (gz.floor().max(0.0) as usize).min(n - 2));
        let (u, v) = ((gx - c as f32).clamp(0.0, 1.0), (gz - r as f32).clamp(0.0, 1.0));
        let l = |c: usize, r: usize| level[r * n + c];
        let bilinear = |f: &dyn Fn(usize, usize) -> f32| (f(c, r) * (1.0 - u) + f(c + 1, r) * u) * (1.0 - v) + (f(c, r + 1) * (1.0 - u) + f(c + 1, r + 1) * u) * v;
        let full = bilinear(&l);
        // Shallow toward the shore: over the last of the share the surface
        // comes down to just above the ground, so the bank shows through
        // thin water and the edge fades instead of cutting off deep.
        let inland = (bilinear(&|c, r| share(c, r)) / SHORE_FRINGE).clamp(0.0, 1.0);
        let shallow = (ground_height(x, z) + SHORE_FILM).min(full);
        let y = shallow + (full - shallow) * inland * inland * (3.0 - 2.0 * inland);
        Vec3::new(x, y, z)
    };
    let mut area = 0.0;
    let mut part = |corners: [(f32, f32, f32); 3], mesh: &mut Mesh| {
        // The triangle clipped to where the share is over one half.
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
    for r in 0..n - 1 {
        for c in 0..n - 1 {
            let s = [share(c, r), share(c, r + 1), share(c + 1, r + 1), share(c + 1, r)];
            if s.iter().all(|&v| v < 0.0) {
                continue;
            }
            let (x0, x1, z0, z1) = (centre(c), centre(c + 1), centre(r), centre(r + 1));
            // a (x0,z0), b (x0,z1), c (x1,z1), d (x1,z0): counter-clockwise
            // from above, as the terrain's.
            let (a, b, cc, d) = ((x0, z0, s[0]), (x0, z1, s[1]), (x1, z1, s[2]), (x1, z0, s[3]));
            part([a, b, cc], mesh);
            part([a, cc, d], mesh);
        }
    }
    area
}

/// Buildings are grouped into square tiles this wide, a mesh each.
const BUILDING_TILE: f32 = 1000.0;
/// Roof colours, as tools/fetch_terrain.py's ROOF_PALETTE (sRGB).
const ROOF_PALETTE: [[u8; 3]; 6] = [[150, 78, 58], [112, 74, 60], [92, 92, 96], [140, 142, 144], [175, 170, 160], [70, 68, 66]];

/// buildings.bin (tools/fetch_terrain.py) raised into walls and roofs, one
/// mesh per BUILDING_TILE square: (buildings, mesh) per tile. Each stands
/// on the lowest ground under its corners, its heights measured from the
/// mean; a pitched roof has its ridge along its stored direction, over the
/// footprint's middle, and falls to the eaves at its sides, the walls rising
/// to meet it, gables and all.
fn build_buildings(bytes: &[u8]) -> Result<Vec<(usize, Mesh)>, String> {
    let bad = || "buildings.bin: truncated".to_string();
    if bytes.get(..4) != Some(b"BLDG".as_slice()) {
        return Err("buildings.bin: not a buildings file".into());
    }
    let u32_at = |at: usize| bytes.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(bad);
    let f32_at = |at: usize| u32_at(at).map(f32::from_bits);
    let count = u32_at(8)? as usize;
    let mut tiles = std::collections::BTreeMap::<(i32, i32), (usize, Mesh)>::new();
    let mut at = 12;
    for _ in 0..count {
        let head = bytes.get(at..at + 6).ok_or_else(bad)?;
        let n = u16::from_le_bytes([head[0], head[1]]) as usize;
        let (pitched, roof, wall) = (head[2] == 1, head[3] as usize, head[4] as usize);
        let (eave, ridge, direction) = (f32_at(at + 6)?, f32_at(at + 10)?, f32_at(at + 14)?);
        at += 18;
        let mut ring = Vec::with_capacity(n);
        for i in 0..n {
            ring.push((f32_at(at + 8 * i)?, f32_at(at + 8 * i + 4)?));
        }
        at += 8 * n;
        if n < 3 {
            continue;
        }
        let (cx, cz) = ring.iter().fold((0.0, 0.0), |s, p| (s.0 + p.0 / n as f32, s.1 + p.1 / n as f32));
        let key = ((cx / BUILDING_TILE).floor() as i32, (cz / BUILDING_TILE).floor() as i32);
        let entry = tiles.entry(key).or_default();
        entry.0 += 1;
        let wall_color = WALLS[wall % WALLS.len()];
        let r = ROOF_PALETTE[roof.min(ROOF_PALETTE.len() - 1)];
        let roof_color = Vec3::new(r[0] as f32, r[1] as f32, r[2] as f32) / 255.0;
        push_building(&mut entry.1, &ring, pitched, eave, ridge, direction, wall_color, roof_color);
    }
    Ok(tiles.into_values().collect())
}

#[allow(clippy::too_many_arguments)]
fn push_building(mesh: &mut Mesh, ring: &[(f32, f32)], pitched: bool, eave: f32, ridge: f32, direction: f32, wall: Vec3, roof: Vec3) {
    let grounds: Vec<f32> = ring.iter().map(|&(x, z)| ground_height(x, z)).collect();
    let base = grounds.iter().cloned().fold(f32::MAX, f32::min) - 0.5;
    let level = grounds.iter().sum::<f32>() / grounds.len() as f32;
    // Across the ridge, and where the ridge runs over the footprint.
    let across = (-direction.sin(), direction.cos());
    let v = |p: (f32, f32)| p.0 * across.0 + p.1 * across.1;
    let (lo, hi) = ring.iter().fold((f32::MAX, f32::MIN), |s, &p| (s.0.min(v(p)), s.1.max(v(p))));
    let (mid, half) = ((lo + hi) / 2.0, ((hi - lo) / 2.0).max(0.5));
    let pitched = pitched && ridge > eave + 0.5;
    let height = |p: (f32, f32)| {
        if pitched {
            level + ridge - (ridge - eave) * ((v(p) - mid).abs() / half).min(1.0)
        } else {
            level + eave
        }
    };
    // The ring with a corner wherever it crosses the ridge line, so the
    // walls' tops follow the roof.
    let mut outline = Vec::with_capacity(ring.len() + 4);
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        outline.push(a);
        let (va, vb) = (v(a) - mid, v(b) - mid);
        if pitched && va * vb < 0.0 {
            let t = va / (va - vb);
            outline.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
        }
    }
    // Walls, facing out of the ring whichever way it winds.
    let area: f32 = (0..outline.len()).map(|i| {
        let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
        a.0 * b.1 - b.0 * a.1
    }).sum();
    let sign = area.signum();
    for i in 0..outline.len() {
        let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
        let (ex, ez) = (b.0 - a.0, b.1 - a.1);
        let normal = Vec3::new(ez * sign, 0.0, -ex * sign).normalize_or(Vec3::X);
        let (a0, b0) = (Vec3::new(a.0, base, a.1), Vec3::new(b.0, base, b.1));
        let (a1, b1) = (Vec3::new(a.0, height(a), a.1), Vec3::new(b.0, height(b), b.1));
        mesh.tri(0, [a0, b0, b1], [normal; 3], wall);
        mesh.tri(0, [a0, b1, a1], [normal; 3], wall);
    }
    // The roof: each side of the ridge one plane, the outline clipped to it.
    let sides: &[f32] = if pitched { &[1.0, -1.0] } else { &[0.0] };
    for &side in sides {
        let part: Vec<(f32, f32)> = if pitched { clip_half(&outline, &|p| (v(p) - mid) * side) } else { outline.clone() };
        if part.len() < 3 {
            continue;
        }
        let normal = if pitched {
            let slope = (ridge - eave) / half * side;
            Vec3::new(across.0 * slope, 1.0, across.1 * slope).normalize()
        } else {
            Vec3::Y
        };
        for [a, b, c] in triangulate(&part) {
            let p = |q: (f32, f32)| Vec3::new(q.0, height(q), q.1);
            mesh.tri(1, [p(part[a]), p(part[b]), p(part[c])], [normal; 3], roof);
        }
    }
}

/// The polygon's part where side(p) >= 0 (Sutherland-Hodgman).
fn clip_half(poly: &[(f32, f32)], side: &dyn Fn((f32, f32)) -> f32) -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(poly.len() + 2);
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let (sa, sb) = (side(a), side(b));
        if sa >= 0.0 {
            out.push(a);
        }
        if (sa >= 0.0) != (sb >= 0.0) {
            let t = sa / (sa - sb);
            out.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
        }
    }
    out
}

/// A simple polygon's triangles by ear clipping, either winding; a fan if
/// it is too tangled to clip.
fn triangulate(poly: &[(f32, f32)]) -> Vec<[usize; 3]> {
    let n = poly.len();
    let area: f32 = (0..n).map(|i| poly[i].0 * poly[(i + 1) % n].1 - poly[(i + 1) % n].0 * poly[i].1).sum();
    let sign = area.signum();
    let cross = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
    let mut left: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n);
    let mut guard = 0;
    while left.len() > 3 && guard < n * n {
        guard += 1;
        let m = left.len();
        let mut clipped = false;
        for i in 0..m {
            let (ia, ib, ic) = (left[(i + m - 1) % m], left[i], left[(i + 1) % m]);
            let (a, b, c) = (poly[ia], poly[ib], poly[ic]);
            if cross(a, b, c) * sign <= 1e-6 {
                continue;
            }
            let inside = left.iter().any(|&j| {
                if j == ia || j == ib || j == ic {
                    return false;
                }
                let p = poly[j];
                cross(a, b, p) * sign > 0.0 && cross(b, c, p) * sign > 0.0 && cross(c, a, p) * sign > 0.0
            });
            if !inside {
                out.push([ia, ib, ic]);
                left.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if left.len() >= 3 {
        for i in 1..left.len() - 1 {
            out.push([left[0], left[i], left[i + 1]]);
        }
    }
    out
}

/// The water map's shares, 0 to 1, blurred over about SHORE_SOFTEN metres
/// (three box passes, near enough a Gaussian): the mapped outlines' notches,
/// spikes and stray pools a cell or two across, which the shore traced
/// through them shows as ragged banks, melt away, while a river many cells
/// wide keeps its edge where it was, the half-share line of a straight bank
/// staying put under a symmetric blur.
fn smooth_share(water: &ForestMap) -> Vec<f32> {
    const SHORE_SOFTEN: f32 = 15.0;
    let n = water.size;
    let radius = ((SHORE_SOFTEN / water.cell) / 1.5).round().max(1.0) as usize;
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

/// Per cell of the water map, the water's level: over each wet cell, the
/// highest ground of the wet cells within WATER_LEVEL_REACH, averaged over
/// the wet cells as far again, plus WATER_DEPTH. Each wet cell lies within
/// reach of every cell averaged, so the level is never under its own ground.
/// Dry cells next to water take their wet neighbours' level, for the shore.
fn water_level(water: &ForestMap, wet: &dyn Fn(usize, usize) -> bool, ground: &dyn Fn(usize, usize) -> f32) -> Vec<f32> {
    let n = water.size;
    let reach = (WATER_LEVEL_REACH / water.cell).round() as usize;
    let mut top = vec![f32::NEG_INFINITY; n * n];
    for r in 0..n {
        for c in 0..n {
            if wet(c, r) {
                top[r * n + c] = ground(c, r);
            }
        }
    }
    // Highest, along rows then columns (a square window).
    let window_max = |grid: &[f32], along_rows: bool| -> Vec<f32> {
        let mut out = vec![f32::NEG_INFINITY; n * n];
        for a in 0..n {
            for b in 0..n {
                let at = |k: usize| if along_rows { a * n + k } else { k * n + a };
                let mut m = f32::NEG_INFINITY;
                for k in b.saturating_sub(reach)..(b + reach + 1).min(n) {
                    m = m.max(grid[at(k)]);
                }
                out[at(b)] = m;
            }
        }
        out
    };
    let top = window_max(&window_max(&top, true), false);
    // Mean of the wet cells' highest, the same window, by summed areas.
    let mut sum = vec![0.0f64; (n + 1) * (n + 1)];
    let mut count = vec![0u32; (n + 1) * (n + 1)];
    for r in 0..n {
        for c in 0..n {
            let (v, k) = if wet(c, r) { (top[r * n + c] as f64, 1) } else { (0.0, 0) };
            let i = (r + 1) * (n + 1) + c + 1;
            sum[i] = v + sum[i - 1] + sum[i - n - 1] - sum[i - n - 2];
            count[i] = k + count[i - 1] + count[i - n - 1] - count[i - n - 2];
        }
    }
    let mut level = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            let (r0, r1, c0, c1) = (r.saturating_sub(reach), (r + reach + 1).min(n), c.saturating_sub(reach), (c + reach + 1).min(n));
            let box_of = |g: &dyn Fn(usize) -> f64| g(r1 * (n + 1) + c1) - g(r0 * (n + 1) + c1) - g(r1 * (n + 1) + c0) + g(r0 * (n + 1) + c0);
            let k = box_of(&|i| f64::from(count[i]));
            level[r * n + c] = if k > 0.0 { (box_of(&|i| sum[i]) / k) as f32 + WATER_DEPTH } else { ground(c, r) + WATER_DEPTH };
        }
    }
    level
}

/// The species tools/build_trees.py makes, as assets/trees names them.
const SPECIES: [&str; 4] = ["spruce", "larch", "pine", "beech"];
/// Within this many metres of the eye a tree is its real model; just past it
/// (`impostor_model_fade`) that fades into its impostor.
const TREE_NEAR: f32 = 180.0;
/// The impostors' tiles, metres: a mesh each, culled whole.
const FOREST_TILE: f32 = 1000.0;
/// The real trees are found by cells this wide.
const TREE_CELL: f32 = 100.0;

/// One tree: where it stands, its size against the model's, its turn about
/// the vertical and its species.
struct Tree {
    base: Vec3,
    /// The middle of its crown, where its impostor stands.
    middle: Vec3,
    scale: f32,
    turn: f32,
    species: usize,
    /// Its shade of its species' colour, sRGB.
    tint: f32,
}

/// The woods: every tree, drawn near as its species' model and far as
/// impostor tiles.
pub(crate) struct Forest {
    trees: Vec<Tree>,
    /// The trees by TREE_CELL cell.
    cells: std::collections::HashMap<(i32, i32), Vec<u32>>,
    /// Per species, its model's mesh.
    models: [u32; 4],
    tiles: Vec<u32>,
    /// Holds the impostor atlases the tiles draw with.
    _atlases: Option<cheet_renderer::AssetMesh>,
}

impl Forest {
    /// The trees on the forest map, their species by height above the
    /// valley: broadleaf and pine low down, spruce on the slopes, larch up to
    /// the tree line. Dense near the airfield, sparser and taller further out.
    fn grow(renderer: &mut Renderer, forest: &ForestMap) -> Result<Self, String> {
        let dir = std::path::Path::new("assets/trees");
        let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("{}: {e} (run tools/build_trees.py)", dir.join(name).display()));
        let info: serde_json::Value = serde_json::from_slice(&read("trees.json")?).map_err(|e| e.to_string())?;
        let decode = |name: &str| cheet_scene::cheetmesh::decode(&read(name)?, &mut |name| Err(format!("no library {name}")));
        let mut models = [0; 4];
        for (k, name) in SPECIES.iter().enumerate() {
            let mesh = decode(&format!("{name}.cheetmesh"))?.upload(renderer)?.untraced();
            models[k] = crate::assets::next_mesh_id();
            renderer.set_instance_mesh(models[k], mesh)?;
        }
        let impostors = SPECIES.iter().map(|name| decode(&format!("{name}-impostor.cheetmesh"))).collect::<Result<Vec<_>, _>>()?;
        let shape = |k: usize| -> (Vec3, f32) {
            let s = &info[SPECIES[k]];
            let c = |i: usize| s["centre"][i].as_f64().unwrap_or(0.0) as f32;
            (Vec3::new(c(0), c(1), c(2)), s["radius"].as_f64().unwrap_or(10.0) as f32)
        };
        let valley = ground_height(0.0, 0.0);
        let mut trees = Vec::new();
        let tiles_across = (2.0 * forest.half / FOREST_TILE) as i32;
        let mut tile_meshes = Vec::new();
        let mut template: Option<cheet_renderer::AssetMesh> = None;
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
        let spacing_at = |far: f32| 11.0 + 13.0 * far.min(1.0);
        for tz in 0..tiles_across {
            for tx in 0..tiles_across {
                let (x0, z0) = (tx as f32 * FOREST_TILE - forest.half, tz as f32 * FOREST_TILE - forest.half);
                let centre = Vec3::new(x0 + FOREST_TILE * 0.5, 0.0, z0 + FOREST_TILE * 0.5);
                let far = (centre.length() - 3_000.0).max(0.0) / 5_000.0;
                let spacing = spacing_at(far);
                let steps = (FOREST_TILE / spacing) as i32;
                let mut mesh = Mesh::default();
                for iz in 0..steps {
                    for ix in 0..steps {
                        let (gx, gz) = (tx * 1000 + ix, tz * 1000 + iz);
                        let jitter = |seed| (hash(gx, gz, seed) - 0.5) * spacing;
                        let x = x0 + (ix as f32 + 0.5) * spacing + jitter(3);
                        let z = z0 + (iz as f32 + 0.5) * spacing + jitter(5);
                        if hash(gx, gz, 7) >= forest.density(x, z) {
                            continue;
                        }
                        let ground = ground_height(x, z);
                        let above = ground - valley;
                        let roll = hash(gx, gz, 23);
                        let species = if above < 150.0 {
                            if roll < 0.45 { 3 } else if roll < 0.8 { 0 } else { 2 }
                        } else if above < 700.0 {
                            if roll < 0.7 { 0 } else if roll < 0.85 { 1 } else { 2 }
                        } else if roll < 0.45 {
                            1
                        } else if roll < 0.8 {
                            0
                        } else {
                            2
                        };
                        let tall = (14.0 + 14.0 * hash(gx, gz, 11)) * (1.0 + 0.4 * far.min(1.0));
                        let (base, scale, turn) = (Vec3::new(x, ground - 0.4, z), tall / 20.0, hash(gx, gz, 19) * TAU);
                        let turned = Quat::from_rotation_y(turn);
                        // The impostor: every corner at the crown's centre, its UV
                        // the corner's signed half-size, which the shader turns
                        // toward the view, and its tangent the tree's own X.
                        let (c, r) = shape(species);
                        let middle = base + turned * c * scale;
                        let half = r * scale;
                        let tint = 0.85 + 0.15 * hash(gx, gz, 17);
                        let corner = |sx: f32, sy: f32| AssetVertex {
                            position: middle.to_array(),
                            normal: [0.0, 1.0, 0.0],
                            color: [tint; 3],
                            material: 0.0,
                            uv: [sx * half, sy * half],
                            tangent: (turned * Vec3::X).extend(1.0).to_array(),
                        };
                        if mesh.parts.len() < SPECIES.len() {
                            mesh.parts.resize_with(SPECIES.len(), Vec::new);
                        }
                        let part = &mut mesh.parts[species];
                        part.extend([corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0)]);
                        part.extend([corner(-1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)]);
                        trees.push(Tree { base, middle, scale, turn, species, tint });
                    }
                }
                if mesh.parts.iter().all(Vec::is_empty) {
                    continue;
                }
                // The atlases upload once, with the first tile; the others
                // draw with its materials.
                let (vertices, indices, ranges) = mesh.flatten();
                if template.is_none() {
                    template = Some(renderer.create_asset_mesh(&vertices, &indices, &ranges, &impostor_materials(true)?)?.untraced());
                }
                let first = template.as_ref().expect("made above");
                let gpu = renderer.create_asset_mesh(&vertices, &indices, &ranges, &impostor_materials(false)?)?.untraced().sharing_materials(first)?;
                let id = crate::assets::next_mesh_id();
                renderer.set_instance_mesh(id, gpu)?;
                tile_meshes.push(id);
            }
        }
        let mut cells: std::collections::HashMap<(i32, i32), Vec<u32>> = std::collections::HashMap::new();
        for (i, t) in trees.iter().enumerate() {
            cells.entry(((t.base.x / TREE_CELL).floor() as i32, (t.base.z / TREE_CELL).floor() as i32)).or_default().push(i as u32);
        }
        Ok(Self { trees, cells, models, tiles: tile_meshes, _atlases: template })
    }

    /// The impostor tiles, and the real trees near the eye, shifted as
    /// the world is.
    fn instances(&self, aircraft: Vec3, eye: Vec3, transform: [f32; 16], out: &mut Vec<AssetInstance>) {
        out.extend(self.tiles.iter().map(|&mesh| AssetInstance::new(mesh, transform)));
        let reach = (TREE_NEAR * (1.0 + cheet_renderer::IMPOSTOR_FADE) / TREE_CELL).ceil() as i32 + 1;
        let (cx, cz) = ((eye.x / TREE_CELL).floor() as i32, (eye.z / TREE_CELL).floor() as i32);
        for z in cz - reach..=cz + reach {
            for x in cx - reach..=cx + reach {
                let Some(list) = self.cells.get(&(x, z)) else { continue };
                for &i in list {
                    let t = &self.trees[i as usize];
                    let fade = cheet_renderer::impostor_model_fade(TREE_NEAR, t.middle.distance(eye));
                    if fade <= 0.0 {
                        continue;
                    }
                    let m = Mat4::from_scale_rotation_translation(Vec3::splat(t.scale), Quat::from_rotation_y(t.turn), t.base - aircraft);
                    // An instance's tint is linear, the impostor's vertex colour sRGB.
                    let shade = ((t.tint + 0.055) / 1.055).powf(2.4);
                    out.push(AssetInstance { tint: [shade, shade, shade, 1.0], fade, ..AssetInstance::new(self.models[t.species], m.to_cols_array()) });
                }
            }
        }
    }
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

/// Woods: on the hills, and in patches across the lowland.
fn is_forest(x: f32, z: f32) -> bool {
    if field_distance(x, z) < 250.0 || lake_distance(x, z) < 1.2 {
        return false;
    }
    let patches = fbm(x / 1_700.0 + 40.0, z / 1_700.0 - 13.0, 3);
    let height = ground_height(x, z);
    patches > 0.22 - (height / 400.0).clamp(0.0, 0.5) && height < 480.0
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

fn build_forest(mesh: &mut Mesh) {
    let steps = (TREE_RADIUS / TREE_SPACING) as i32;
    for iz in -steps..=steps {
        for ix in -steps..=steps {
            let jitter = |seed| (hash(ix, iz, seed) - 0.5) * TREE_SPACING * 0.9;
            let (x, z) = (ix as f32 * TREE_SPACING + jitter(11), iz as f32 * TREE_SPACING + jitter(13));
            if x * x + (z + 600.0) * (z + 600.0) > TREE_RADIUS * TREE_RADIUS || !is_forest(x, z) {
                continue;
            }
            if hash(ix, iz, 19) < 0.18 {
                continue; // Clearings.
            }
            let base = Vec3::new(x, ground_height(x, z) - 0.5, z);
            let tall = 9.0 + 9.0 * hash(ix, iz, 23);
            let conifer = hash(ix, iz, 29) < 0.6;
            let color = if conifer { CONIFER } else { BROADLEAF } * (0.85 + 0.3 * hash(ix, iz, 31));
            let (radius, apex) = if conifer { (tall * 0.28, tall) } else { (tall * 0.42, tall * 0.85) };
            push_tree(mesh, base, radius, apex, hash(ix, iz, 37) * TAU, color);
        }
    }
}

/// A tree as a six-sided cone, its skirt a little off the ground.
fn push_tree(mesh: &mut Mesh, base: Vec3, radius: f32, height: f32, turn: f32, color: Vec3) {
    let sides = 6;
    let top = base + Vec3::Y * height;
    let skirt = base + Vec3::Y * (height * 0.18);
    let ring = |i: usize| {
        let a = turn + TAU * i as f32 / sides as f32;
        skirt + Vec3::new(a.cos() * radius, 0.0, a.sin() * radius)
    };
    for i in 0..sides {
        let (p, q) = (ring(i), ring(i + 1));
        // Cone normals lean out, so the crown shades round.
        let out = |v: Vec3| ((v - skirt).normalize() * 0.8 + Vec3::Y * 0.6).normalize();
        mesh.tri(0, [top, q, p], [(out(p) + out(q)).normalize(), out(q), out(p)], color);
        mesh.flat(0, [skirt, p, q], color * 0.6);
    }
    // The trunk under the skirt.
    let trunk = Vec3::new(0.30, 0.22, 0.15);
    let w = radius * 0.12;
    for (a, b) in [(Vec3::X, Vec3::Z), (Vec3::Z, -Vec3::X), (-Vec3::X, -Vec3::Z), (-Vec3::Z, Vec3::X)] {
        mesh.quad(0, [base + (a + b) * w, base + (a - b) * w, skirt + (a - b) * w, skirt + (a + b) * w], trunk);
    }
}

fn build_villages(mesh: &mut Mesh) {
    for (v, &((cx, cz), houses)) in VILLAGES.iter().enumerate() {
        let v = v as i32;
        // Houses along a main street and its side lanes, facing them.
        let street = hash(v, 0, 41) * TAU;
        let along = Vec3::new(street.cos(), 0.0, street.sin());
        let across = Vec3::new(-along.z, 0.0, along.x);
        for h in 0..houses as i32 {
            let lane = (h % 4) - 2;
            let slot = (h / 4) - (houses as i32 / 8);
            let spot = Vec3::new(cx, 0.0, cz)
                + along * (slot as f32 * 26.0 + (hash(v, h, 43) - 0.5) * 8.0)
                + across * (lane as f32 * 34.0 + 17.0 + (hash(v, h, 47) - 0.5) * 6.0);
            if lake_distance(spot.x, spot.z) < 1.3 || field_distance(spot.x, spot.z) < 120.0 {
                continue;
            }
            let ground = ground_height(spot.x, spot.z);
            let size = Vec3::new(9.0 + 5.0 * hash(v, h, 53), 3.0 + 3.0 * hash(v, h, 59), 7.0 + 3.0 * hash(v, h, 61));
            let wall = WALLS[(hash(v, h, 67) * 4.0) as usize % 4];
            let roof = ROOFS[(hash(v, h, 71) * 3.0) as usize % 3];
            push_house(mesh, Vec3::new(spot.x, ground - 0.5, spot.z), street, size, wall, roof);
        }
        // A church at the centre.
        let ground = ground_height(cx, cz);
        let base = Vec3::new(cx, ground - 0.5, cz);
        push_house(mesh, base, street, Vec3::new(22.0, 9.0, 11.0), WALLS[2], ROOFS[2]);
        let tower = base + along * 13.0;
        push_box(mesh, tower + Vec3::Y * 12.0, Vec3::new(3.0, 12.5, 3.0), street, WALLS[2]);
        let spire = tower + Vec3::Y * 24.0;
        for i in 0..4 {
            let a = street + TAU * i as f32 / 4.0 + TAU / 8.0;
            let b = a + TAU / 4.0;
            let corner = |t: f32| spire + Vec3::new(t.cos(), 0.0, t.sin()) * 4.2;
            mesh.flat(0, [spire + Vec3::Y * 13.0, corner(b), corner(a)], ROOFS[2]);
        }
    }
}

/// A box turned `yaw` about its centre's vertical.
fn push_box(mesh: &mut Mesh, centre: Vec3, half: Vec3, yaw: f32, color: Vec3) {
    let r = Quat::from_rotation_y(-yaw);
    let p = |x: f32, y: f32, z: f32| centre + r * Vec3::new(x * half.x, y * half.y, z * half.z);
    let faces = [
        [p(1., -1., -1.), p(1., 1., -1.), p(1., 1., 1.), p(1., -1., 1.)],
        [p(-1., -1., 1.), p(-1., 1., 1.), p(-1., 1., -1.), p(-1., -1., -1.)],
        [p(-1., -1., 1.), p(1., -1., 1.), p(1., 1., 1.), p(-1., 1., 1.)],
        [p(1., -1., -1.), p(-1., -1., -1.), p(-1., 1., -1.), p(1., 1., -1.)],
        [p(-1., 1., -1.), p(-1., 1., 1.), p(1., 1., 1.), p(1., 1., -1.)],
    ];
    for face in faces {
        mesh.quad(0, face, color);
    }
}

/// A house: walls and a gabled roof along its length.
fn push_house(mesh: &mut Mesh, base: Vec3, yaw: f32, size: Vec3, wall: Vec3, roof: Vec3) {
    let half = Vec3::new(size.x * 0.5, size.y * 0.5 + 0.25, size.z * 0.5);
    push_box(mesh, base + Vec3::Y * half.y, half, yaw, wall);
    let r = Quat::from_rotation_y(-yaw);
    let eave = base.y + size.y + 0.5;
    let p = |x: f32, y: f32, z: f32| Vec3::new(base.x, 0.0, base.z) + r * Vec3::new(x, 0.0, z) + Vec3::Y * y;
    let (hx, hz, over) = (half.x + 0.4, half.z + 0.5, 0.0);
    let ridge = eave + size.z * 0.45;
    let [fl, fr, bl, br] = [p(-hx, eave, hz + over), p(hx, eave, hz), p(-hx, eave, -hz), p(hx, eave, -hz)];
    let [rl, rr] = [p(-hx, ridge, 0.0), p(hx, ridge, 0.0)];
    mesh.quad(0, [fl, fr, rr, rl], roof);
    mesh.quad(0, [br, bl, rl, rr], roof);
    mesh.flat(0, [bl, fl, rl], wall);
    mesh.flat(0, [fr, br, rr], wall);
}

fn build_roads(mesh: &mut Mesh) {
    let highway: Vec<(f32, f32)> = (0..=480).map(|i| (HIGHWAY_X, i as f32 * 50.0 - TERRAIN_HALF_EXTENT)).collect();
    push_road(mesh, &highway, 7.0);
    // Each village to the highway, and the airfield's access road.
    for &((x, z), _) in &VILLAGES {
        push_road(mesh, &line((x, z), (HIGHWAY_X, z)), 4.0);
    }
    push_road(mesh, &line((180.0, -200.0), (HIGHWAY_X, -200.0)), 4.0);
}

fn line(a: (f32, f32), b: (f32, f32)) -> Vec<(f32, f32)> {
    let length = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
    let steps = (length / 40.0).ceil().max(1.0) as usize;
    (0..=steps)
        .map(|i| {
            let t = i as f32 / steps as f32;
            (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
        })
        .collect()
}

/// A road draped over the ground along `points`, `half` metres either side.
fn push_road(mesh: &mut Mesh, points: &[(f32, f32)], half: f32) {
    let at = |(x, z): (f32, f32)| Vec3::new(x, ground_height(x, z).max(LAKE_LEVEL + 0.3) + 0.35, z);
    for w in points.windows(2) {
        let (a, b) = (at(w[0]), at(w[1]));
        let side = (b - a).cross(Vec3::Y).normalize_or(Vec3::X) * half;
        mesh.quad(0, [a + side, a - side, b - side, b + side], ROAD);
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
    mesh.greybox(&out);
}
