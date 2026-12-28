//! The world around the airfield: the tiles of the ground and what stands on it,
//! streamed around the eye (see `tiles`), the trees near by as their real
//! models, and the airfield. Each is an asset mesh in world coordinates, placed
//! every frame by the floating origin (shifted by the aircraft's position)
//! rather than rebuilt.
use crate::geometry::{build_world_markings, Pose};
use crate::land::{Land, Source};
use crate::builders::{Builders, Order};
use crate::paint::Paint;
use crate::tiles::{Tiles, BUILDERS};
use cheet_renderer::{AssetInstance, AssetMesh, AssetVertex, DrawRange, Light, Material, Renderer, SkinVertex, Uploads, Vertex};
use cheet_core::sway::{Sway, STIFFNESS};
use flight_core::files;
use flight_core::scenery::SPECIES;
use flight_core::streets::lamp_share;
use flight_core::terrain;
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::time::Duration;

/// The world's meshes, registered with the renderer.
pub struct World {
    /// What is always there.
    meshes: Vec<u32>,
    /// The whole place, coarse and coloured, for the traced reflections.
    reflected: Option<u32>,
    forest: Option<Forest>,
    tiles: Option<Tiles>,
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

    pub(crate) fn tri(&mut self, material: usize, corners: [Vec3; 3], normals: [Vec3; 3], color: Vec3) {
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

    /// The mesh itself, if there is anything of it.
    pub(crate) fn build(self, uploads: &Uploads, materials: &[Material]) -> Result<Option<AssetMesh>, String> {
        let (vertices, indices, ranges) = self.flatten();
        if vertices.is_empty() {
            return Ok(None);
        }
        Ok(Some(uploads.create_asset_mesh(&vertices, &indices, &ranges, materials)?.drawn_only(uploads)))
    }
}

/// How long a step waits for the threads that build tiles, or in a browser goes
/// on building them.
const PATIENCE: Duration = Duration::from_millis(if cfg!(target_arch = "wasm32") { 30 } else { 5 });


/// A world being built a step at a time, so a window can keep answering
/// (and drawing) between the steps.
pub struct WorldLoader {
    /// Where its first tiles are built around.
    eye: Vec3,
    stage: Stage,
    world: World,
    /// Until the tiles have them.
    builders: Option<Builders>,
    /// How much of the world is to stand: see `Tiles::stream`.
    enough: f32,
    /// How many tiles that takes.
    wanted: usize,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Stage {
    Airfield,
    Reflection,
    Forest,
    /// Until enough of what is in sight stands.
    Tiles,
}

/// A `file` of the place's.
pub fn read(place: &str, file: &str) -> Result<Vec<u8>, String> {
    let path = std::path::Path::new("assets/terrain").join(place).join(file);
    files::read(&path).map_err(|e| format!("{e} (run tools/fetch_terrain.py -- {place})"))
}

/// The place's place.json.
pub fn info(place: &str) -> Result<serde_json::Value, String> {
    serde_json::from_slice(&read(place, "place.json")?).map_err(|e| format!("place.json of {place}: {e}"))
}

impl WorldLoader {
    /// The world at the open place, as seen from `eye`, as far as is `enough`.
    /// Its imagery is already downloaded: see `crate::imagery::download`.
    pub fn new(eye: Vec3, enough: f32) -> Result<Self, String> {
        let mut builders = Builders::new(BUILDERS)?;
        // The tiles order the rest, once those near by stand.
        Paint::all().filter(|paint| paint.file().is_none()).try_for_each(|paint| builders.order(Order::Paint(paint)))?;
        Ok(Self { eye, stage: Stage::Airfield, world: World::empty(), builders: Some(builders), enough, wanted: 0 })
    }

    /// What the next step loads, for a loading screen.
    pub fn status(&self) -> String {
        match (self.stage, &self.world.tiles) {
            (Stage::Tiles, Some(tiles)) => format!("Laying out the ground: {} of {} · imagery: basemap.at", tiles.count().min(self.wanted), self.wanted),
            (Stage::Airfield, _) => "Painting the runway".into(),
            (Stage::Reflection, _) => "Shaping the mountains".into(),
            (Stage::Forest | Stage::Tiles, _) => "Finding what stands where".into(),
        }
    }

    /// How much of the tiles stands, once they are being built.
    pub fn share(&self) -> Option<f64> {
        let tiles = self.world.tiles.as_ref()?;
        Some(tiles.count().min(self.wanted) as f64 / self.wanted as f64)
    }

    /// Builds the next part: the world once the last is done.
    pub fn step(&mut self, renderer: &mut Renderer) -> Result<Option<World>, String> {
        let place = &terrain::place().name;
        match self.stage {
            Stage::Airfield => {
                // Only the runway's paint: the imagery has the paving,
                // taxiways, aprons and buildings. It casts no shadow.
                let mut out = Vec::new();
                build_world_markings(&mut out, Pose::IDENTITY);
                let mut airfield = Mesh::default();
                airfield.greybox(0, &out);
                self.world.place(renderer, airfield.build(&renderer.uploads(), &[Material { roughness: 0.95, casts_shadow: false, ..Default::default() }])?)?;
                self.stage = Stage::Reflection;
            }
            Stage::Reflection => {
                let mesh = crate::land::reflected(&renderer.uploads(), &info(place)?)?;
                let id = crate::assets::next_mesh_id();
                renderer.set_instance_mesh(id, mesh)?;
                self.world.reflected = Some(id);
                self.stage = Stage::Forest;
            }
            Stage::Forest => {
                let (forest, shapes) = Forest::load(renderer)?;
                self.world.forest = Some(forest);
                let uploads = renderer.uploads();
                let land = Land::new(&uploads, &info(place)?, read(place, "relief.bin")?)?;
                let tiles = Tiles::new(Source::new(uploads, land, shapes), self.builders.take().ok_or("The world's builders are gone")?);
                self.wanted = tiles.wanted(self.eye, self.enough);
                self.world.tiles = Some(tiles);
                self.stage = Stage::Tiles;
            }
            Stage::Tiles => {
                let tiles = self.world.tiles.as_mut().ok_or("The world was already handed over")?;
                // Nobody sees them turn into each other yet.
                if tiles.stream(renderer, self.eye, f32::INFINITY, PATIENCE)? >= self.enough {
                    return Ok(Some(std::mem::replace(&mut self.world, World::empty())));
                }
            }
        }
        Ok(None)
    }
}

/// Lamps within this many metres of the eye light what is around them, the
/// nearest so many.
const LIGHT_REACH: f32 = 500.0;
const MOST_LIGHTS: usize = 400;

impl World {
    /// Nothing yet: what draws while a [`WorldLoader`] works.
    pub fn empty() -> Self {
        Self { meshes: Vec::new(), reflected: None, forest: None, tiles: None }
    }

    /// The world at the open place as seen from `eye`, all at once.
    pub fn build(renderer: &mut Renderer, eye: Vec3) -> Result<Self, String> {
        let mut loader = WorldLoader::new(eye, f32::INFINITY)?;
        loop {
            if let Some(world) = loader.step(renderer)? {
                return Ok(world);
            }
        }
    }

    /// Stands `mesh` there for good.
    fn place(&mut self, renderer: &mut Renderer, mesh: Option<AssetMesh>) -> Result<(), String> {
        let id = crate::assets::next_mesh_id();
        renderer.set_instance_mesh(id, mesh.ok_or("There is nothing of a part of the world")?)?;
        self.meshes.push(id);
        Ok(())
    }

    /// The world's instances, shifted so the aircraft is at the origin.
    /// `eye` is the camera in the world: the real trees stand around it, as
    /// the impostors fade out near it, those of `sways` bent and shaking at
    /// `time`, in seconds. The street lamps glow if `lit`.
    pub fn instances(&self, aircraft: Vec3, eye: Vec3, sways: &[Sway], time: f32, lit: bool, out: &mut Vec<AssetInstance>) {
        let transform = Mat4::from_translation(-aircraft).to_cols_array();
        out.extend(self.meshes.iter().map(|&mesh| AssetInstance::new(mesh, transform)));
        out.extend(self.reflected.map(|mesh| AssetInstance { reflected_only: true, ..AssetInstance::new(mesh, transform) }));
        if let (Some(tiles), Some(forest)) = (&self.tiles, &self.forest) {
            tiles.instances(lit, transform, out);
            forest.instances(&tiles.source, aircraft, eye, sways, time, out);
        }
    }

    /// Takes in the tiles `eye` comes near as they are built, `dt` seconds
    /// after the last time, and drops those it has left behind.
    pub fn stream(&mut self, renderer: &mut Renderer, eye: Vec3, dt: f32) -> Result<(), String> {
        if let Some(tiles) = &mut self.tiles {
            tiles.stream(renderer, eye, dt, Duration::ZERO)?;
        }
        Ok(())
    }

    /// The light the street lamps nearest `eye` cast, shifted as the instances
    /// are, in an order that stays as the eye moves.
    pub fn lights(&self, aircraft: Vec3, eye: Vec3) -> Vec<Light> {
        let near = self.tiles.iter().flat_map(|tiles| tiles.lights(eye, LIGHT_REACH));
        let mut near: Vec<(f32, usize, &Light)> = near.enumerate().map(|(i, light)| (Vec3::from_array(light.position).distance(eye), i, light)).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        near.truncate(MOST_LIGHTS);
        near.sort_by_key(|&(_, i, _)| i);
        near.into_iter()
            .map(|(away, _, light)| {
                let position = (Vec3::from_array(light.position) - aircraft).to_array();
                Light { position, intensity: light.intensity * lamp_share(away, LIGHT_REACH), ..*light }
            })
            .collect()
    }
}

/// Within this many metres of the eye a tree is its real model; just past it
/// (`impostor_model_fade`) that fades into its impostor.
pub(crate) const TREE_NEAR: f32 = 50.0;
/// The models' height, metres, and how far their feet reach into the ground.
pub(crate) const TREE_HEIGHT: f32 = 20.0;
pub(crate) const TREE_SUNK: f32 = 0.4;
/// A swaying tree's trunk turns at this many joints over the one at its foot.
const TREE_JOINTS: usize = 8;
/// How far a hard struck tree's branches shake, radians, the swing in rad/s
/// that shakes them so far, and how fast they do, rad/s.
const SHAKE: f32 = 0.05;
const SHAKEN_BY: f32 = 3.0;
const SHAKE_RATE: f32 = 32.0;

/// The real trees, drawn near the eye: past them stand the tiles' impostors.
pub(crate) struct Forest {
    /// Per species, its model's mesh, and the same with joints up its trunk.
    models: Vec<u32>,
    bendy: Vec<u32>,
}

impl Forest {
    /// The species' models, and the middles over their feet and radii that their
    /// impostors have.
    fn load(renderer: &mut Renderer) -> Result<(Self, Vec<(Vec3, f32)>), String> {
        let dir = std::path::Path::new("assets/trees");
        let read = |name: &str| files::read(&dir.join(name)).map_err(|e| format!("{e} (run tools/build_trees.py)"));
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
        Ok((Self { models, bendy }, shapes))
    }

    /// The trees of `source` near the eye, shifted as the world is.
    fn instances(&self, source: &Source, aircraft: Vec3, eye: Vec3, sways: &[Sway], time: f32, out: &mut Vec<AssetInstance>) {
        let scene = source.scene;
        let bent: std::collections::BTreeMap<u32, &Sway> = sways.iter().map(|sway| (sway.tree, sway)).collect();
        for index in scene.scenery.trees_near([eye.x, eye.z], TREE_NEAR * (1.0 + cheet_renderer::IMPOSTOR_FADE)) {
            let fade = cheet_renderer::impostor_model_fade(TREE_NEAR, source.crown(index, 1.0).0.distance(eye));
            if fade <= 0.0 {
                continue;
            }
            let (tree, look) = (&scene.scenery.trees[index as usize], scene.looks[index as usize]);
            let kind = tree.kind;
            let (mesh, palette) = match bent.get(&index) {
                Some(sway) => (self.bendy[kind], bend(sway, tree.height, look.turn, time)),
                None => (self.models[kind], Vec::new()),
            };
            let m = Mat4::from_scale_rotation_translation(Vec3::new(look.wide, 1.0, look.wide) * (tree.height / TREE_HEIGHT), Quat::from_rotation_y(look.turn), source.foot(index) - aircraft);
            // An instance's tint is linear, the impostor's vertex colour sRGB.
            let [r, g, b] = look.tint.map(|v| ((v + 0.055) / 1.055).powf(2.4));
            out.push(AssetInstance { tint: [r, g, b, 1.0], fade, palette, ..AssetInstance::new(mesh, m.to_cols_array()) });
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
