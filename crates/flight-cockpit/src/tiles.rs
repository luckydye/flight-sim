//! The world as a tree of square tiles, streamed around the eye: each holds
//! the ground, the woods, the buildings, the water and the streets of its
//! square, as finely as they show from as far as it is drawn, and gives way to
//! its four quarters as the eye comes near.
//!
//! Tiles are built on threads of their own and dropped behind the eye, so what
//! is in memory goes by how far one sees, not by how large the world is. One
//! stands until all its quarters are there, so nothing is ever missing, only
//! coarser. Then the quarters take over its pixels, a few more each frame; what
//! they draw alike just changes hands.
use crate::builders::{Builders, Delivery, Order};
use crate::paint::Paint;
use crate::land::Source;
use cheet_core::terrain::Terrain;
use cheet_renderer::{AssetInstance, AssetMesh, Light, Renderer};
use glam::Vec3;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;
use web_time::Instant;

/// The smallest tiles' side, metres: those of size 0. Each size's is twice
/// the one's before.
pub(crate) const SMALLEST: f32 = 400.0;
/// How near, metres, the two smallest sizes are drawn: where streets need
/// their kerbs and markings, and where the ground is shaped for them.
const NEAR: [f32; 2] = [450.0, 1_900.0];
/// A larger tile is drawn within this many of its sides: from the next size on
/// the ground's samples lie at most 1/128 of the way to them apart, and its
/// picture's texels 1/1000.
const SIDES: f32 = 4.0;
/// Tiles are built this much further off than they are drawn, and give way
/// again only this much further off than they took over.
const AHEAD: f32 = 1.4;
const BACK: f32 = 1.15;
/// Who watches the world being built goes in once so much of it stands (see
/// `Tiles::stream`): what is further off gets as fine as it should, and what
/// stands on all of it comes, while they look around.
pub const ENOUGH: f32 = 0.1;
/// How long a tile takes to turn into its quarters, seconds.
const FADE: f32 = 1.0;
/// Tiles no longer in sight are kept, for the eye to turn back to, as long as
/// all of them take less than this, bytes. What is in sight takes some two thirds.
const MEMORY: u64 = 2 << 30;
/// How many threads build tiles, or in a browser how many workers their
/// pictures, which it keeps none of from one flight to the next, and how many tiles are on order at most.
pub(crate) const BUILDERS: usize = if cfg!(target_arch = "wasm32") { 6 } else { 3 };
const ORDERS: usize = 2 * BUILDERS;

/// A square of the world: `x` and `z` count tiles of its size from the corner
/// of the ground.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Tile {
    pub size: usize,
    pub x: usize,
    pub z: usize,
}

impl Tile {
    /// The one that holds all of `ground`.
    pub fn root(ground: &Terrain) -> Self {
        Self { size: Self::spanning(2.0 * ground.half_extent), x: 0, z: 0 }
    }

    /// The size of those at least `width` metres wide.
    pub fn spanning(width: f32) -> usize {
        (0..).find(|&size| Self::side(size) >= width).expect("some tile is large enough")
    }

    pub fn side(size: usize) -> f32 {
        SMALLEST * (1 << size) as f32
    }

    /// Within how many metres of the eye one of `size` is drawn, not a larger.
    pub fn within(size: usize) -> f32 {
        NEAR.get(size).copied().unwrap_or(SIDES * Self::side(size))
    }

    /// Its square as far as there is `ground`: x0, z0, x1, z1.
    pub fn area(self, ground: &Terrain) -> [f32; 4] {
        let (half, side) = (ground.half_extent, Self::side(self.size));
        let at = |i: usize| (i as f32 * side - half).min(half);
        [at(self.x), at(self.z), at(self.x + 1), at(self.z + 1)]
    }

    /// Its quarters, those off the edge of `ground` too.
    fn quarters(self) -> [Self; 4] {
        std::array::from_fn(|i| Self { size: self.size - 1, x: 2 * self.x + i % 2, z: 2 * self.z + i / 2 })
    }

    /// Those of its quarters that have any of `ground`, and where it lies in
    /// each, from its lowest to its highest corner.
    pub fn parts(self, ground: &Terrain) -> Vec<(Self, [Vec3; 2])> {
        if self.size == 0 {
            return Vec::new();
        }
        self.quarters().into_iter().filter_map(|tile| Some((tile, tile.bounds(ground)?))).collect()
    }

    /// Where `ground` lies in it, if any does.
    pub fn bounds(self, ground: &Terrain) -> Option<[Vec3; 2]> {
        let [x0, z0, x1, z1] = self.area(ground);
        if x0 >= x1 || z0 >= z1 {
            return None;
        }
        let cell = |at: f32| ((at + ground.half_extent) / ground.step).round() as usize;
        let heights = (cell(z0)..=cell(z1)).flat_map(|row| &ground.heights[row * ground.size + cell(x0)..=row * ground.size + cell(x1)]);
        let (low, high) = heights.fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), &height| (low.min(height), high.max(height)));
        Some([Vec3::new(x0, low, z0), Vec3::new(x1, high, z1)])
    }
}

/// What a tile draws, each kind a mesh of its own.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Ground,
    Buildings,
    // The trees, in the order of `SPECIES`: each comes with its own atlases.
    Spruces,
    Larches,
    Pines,
    Beeches,
    Water,
    Streets,
    /// The street lamps' glow, by night.
    Glow,
}

impl Kind {
    pub const ALL: [Self; 9] =
        [Self::Ground, Self::Buildings, Self::Spruces, Self::Larches, Self::Pines, Self::Beeches, Self::Water, Self::Streets, Self::Glow];

    /// Which of `SPECIES` it is, if it is of trees.
    pub fn species(self) -> Option<usize> {
        [Self::Spruces, Self::Larches, Self::Pines, Self::Beeches].iter().position(|&trees| trees == self)
    }
}

/// A tile, built.
pub(crate) struct Built {
    /// Per kind, if it has any.
    pub meshes: [Option<AssetMesh>; Kind::ALL.len()],
    /// What it is to have once there is what that is drawn with.
    pub lacking: Vec<Kind>,
    pub parts: Vec<(Tile, [Vec3; 2])>,
    pub lights: Vec<Light>,
}

/// A tile in memory.
struct Node {
    meshes: [Option<u32>; Kind::ALL.len()],
    lacking: Vec<Kind>,
    bytes: u64,
    parts: Vec<(Tile, [Vec3; 2])>,
    lights: Vec<Light>,
    /// Whether it is to give way to its quarters, and how far it has.
    parting: bool,
    parted: f32,
    /// The last frame that had a use for it.
    used: u64,
}

/// What a frame wants of the tree.
#[derive(Default)]
struct Wants {
    /// Tiles to build, and how urgent each is, the least number the most.
    missing: Vec<(f32, Tile)>,
    /// Whether any turns into another.
    fading: bool,
}

pub(crate) struct Tiles {
    pub source: Arc<Source>,
    root: Tile,
    bounds: [Vec3; 2],
    nodes: BTreeMap<Tile, Node>,
    ordered: Vec<Tile>,
    frame: u64,
    /// Whether `ENOUGH` has stood.
    enough: bool,
    builders: Builders,
    /// What is yet to be unpacked from its file, the next last: one at a time, as
    /// each is large.
    unpacking: Vec<Paint>,
    /// What has come of the paint that is still short of some.
    painted: BTreeMap<Paint, Vec<Vec<u8>>>,
}

impl Tiles {
    pub fn new(source: Source, builders: Builders) -> Self {
        let source = Arc::new(source);
        let root = Tile::root(source.ground);
        let bounds = root.bounds(source.ground).expect("the root holds the ground");
        let mut unpacking: Vec<Paint> = Paint::all().filter(|paint| paint.file().is_some()).collect();
        unpacking.reverse();
        Self { source, root, bounds, nodes: BTreeMap::new(), ordered: Vec::new(), frame: 0, enough: false, builders, unpacking, painted: BTreeMap::new() }
    }

    /// Takes in what was built, waiting up to `patience` for some if any is on
    /// order, drops what no longer fits behind `eye` and orders the most urgent
    /// of what it comes to. Tiles turn into others by `dt` seconds. Returns how
    /// far off the nearest is that is yet to turn into quarters it lacks, as a
    /// share of within how far it does: infinitely if all stands as it should,
    /// and has all that stands on it.
    pub fn stream(&mut self, renderer: &mut Renderer, eye: Vec3, dt: f32, patience: Duration) -> Result<f32, String> {
        let delivered = self.builders.deliveries(&self.source, if self.ordered.is_empty() && self.whole() { Duration::ZERO } else { patience })?;
        for delivery in delivered {
            match delivery {
                Delivery::Tile(tile, built) => {
                    self.ordered.retain(|&ordered| ordered != tile);
                    self.take(renderer, tile, built.map_err(|e| format!("{tile:?}: {e}"))?)?;
                }
                Delivery::Paint(paint, maps) => {
                    self.paint(paint, maps?)?;
                    if self.unpacking.last() == Some(&paint) {
                        self.unpacking.pop();
                        self.unpack()?;
                    }
                }
            }
        }
        let start = Instant::now();
        while self.fill(renderer, eye)? && start.elapsed() < patience {}

        self.frame += 1;
        let mut wants = Wants::default();
        if self.nodes.contains_key(&self.root) {
            self.visit(self.root, self.bounds, eye, true, dt, &mut wants);
        } else {
            wants.missing.push((0.0, self.root));
        }
        let stands = if wants.fading { 0.0 } else { wants.missing.iter().fold(f32::INFINITY, |least, (away, _)| least.min(*away)) };
        if stands >= ENOUGH && !self.enough {
            self.enough = true;
            self.unpack()?;
        }
        let stands = if self.whole() { stands } else { stands.min(f32::MAX) };
        wants.missing.retain(|(_, tile)| !self.ordered.contains(tile));
        self.forget(renderer)?;
        wants.missing.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, tile) in wants.missing.into_iter().take(ORDERS - self.ordered.len()) {
            self.builders.order(Order::Tile(self.source.clone(), tile))?;
            self.ordered.push(tile);
        }
        Ok(stands)
    }

    fn take(&mut self, renderer: &mut Renderer, tile: Tile, built: Built) -> Result<(), String> {
        let mut bytes = 0;
        let mut meshes = [None; Kind::ALL.len()];
        for (id, mesh) in meshes.iter_mut().zip(built.meshes) {
            let Some(mesh) = mesh else { continue };
            bytes += mesh.bytes;
            let new = crate::assets::next_mesh_id();
            renderer.set_instance_mesh(new, mesh)?;
            *id = Some(new);
        }
        self.nodes.insert(tile, Node { meshes, lacking: built.lacking, bytes, parts: built.parts, lights: built.lights, parting: false, parted: 0.0, used: self.frame });
        Ok(())
    }

    /// Orders the next of what is `unpacking`.
    fn unpack(&mut self) -> Result<(), String> {
        self.unpacking.last().map_or(Ok(()), |&paint| self.builders.order(Order::Paint(paint)))
    }

    /// Whether no tile lacks what stands on it.
    fn whole(&self) -> bool {
        self.nodes.values().all(|node| node.lacking.is_empty())
    }

    /// Hands `paint` on to what is drawn with it, once all of it has come that
    /// goes together.
    fn paint(&mut self, paint: Paint, maps: Vec<Vec<u8>>) -> Result<(), String> {
        self.painted.insert(paint, maps);
        let together: Vec<Paint> = match paint {
            Paint::Impostor(_) => vec![paint],
            _ => Paint::all().filter(|other| std::mem::discriminant(other) == std::mem::discriminant(&paint)).collect(),
        };
        if together.iter().any(|paint| !self.painted.contains_key(paint)) {
            return Ok(());
        }
        let maps: Vec<_> = together.iter().filter_map(|paint| self.painted.remove(paint)).collect();
        self.source.paint(paint, &maps)
    }

    /// Gives the tile nearest `eye` that lacks what can be drawn by now all of
    /// that. Returns whether there was one.
    fn fill(&mut self, renderer: &mut Renderer, eye: Vec3) -> Result<bool, String> {
        let source = &self.source;
        let away = |tile: Tile| {
            let [x0, z0, x1, z1] = tile.area(source.ground);
            (eye.x.clamp(x0, x1) - eye.x).hypot(eye.z.clamp(z0, z1) - eye.z)
        };
        let short = self.nodes.iter_mut().filter(|(_, node)| node.lacking.iter().any(|&kind| source.ready(kind)));
        let Some((&tile, node)) = short.min_by(|a, b| away(*a.0).total_cmp(&away(*b.0))) else { return Ok(false) };
        for kind in node.lacking.extract_if(.., |kind| source.ready(*kind)).collect::<Vec<_>>() {
            let Some(mesh) = source.mesh(tile, kind)? else { continue };
            node.bytes += mesh.bytes;
            let new = crate::assets::next_mesh_id();
            renderer.set_instance_mesh(new, mesh)?;
            node.meshes[kind as usize] = Some(new);
        }
        Ok(true)
    }

    /// Marks `tile`, which lies within `bounds`, and what stands below it as
    /// used, lets it turn into its quarters or back, and finds what `eye` wants
    /// of them. It may only part once it has all its own pixels.
    fn visit(&mut self, tile: Tile, [low, high]: [Vec3; 2], eye: Vec3, whole: bool, dt: f32, wants: &mut Wants) {
        let frame = self.frame;
        let distance = eye.distance(eye.clamp(low, high));
        let node = self.nodes.get_mut(&tile).expect("only tiles in memory are visited");
        node.used = frame;
        if tile.size == 0 {
            return;
        }
        let within = Tile::within(tile.size - 1);
        if distance >= within * AHEAD && node.parted == 0.0 {
            node.parting = false;
            return;
        }
        let (parts, parted) = (node.parts.clone(), node.parted);
        let mut ready = true;
        for &(part, bounds) in &parts {
            if self.nodes.contains_key(&part) {
                self.visit(part, bounds, eye, whole && parted == 1.0 && distance < within * BACK, dt, wants);
            } else {
                ready = false;
                // As urgent as the others: it only gives way to all of them.
                wants.missing.push((distance / within, part));
            }
        }
        let joined = parts.iter().all(|(part, _)| self.nodes.get(part).is_none_or(|part| part.parted == 0.0));
        let node = self.nodes.get_mut(&tile).expect("it was there above");
        node.parting = whole && ready && distance < within * if node.parting { BACK } else { 1.0 };
        let before = node.parted;
        if node.parting {
            node.parted = (node.parted + dt / FADE).min(1.0);
        } else if joined {
            node.parted = (node.parted - dt / FADE).max(0.0);
        }
        wants.fading |= node.parted != before || (node.parted > 0.0) != node.parting;
    }

    fn bytes(&self) -> u64 {
        self.nodes.values().map(|node| node.bytes).sum()
    }

    /// Drops what has gone unused the longest, the smallest first, until the
    /// rest fits. A tile is used whenever one below it is, so none is left
    /// without the one it is part of.
    fn forget(&mut self, renderer: &mut Renderer) -> Result<(), String> {
        let mut bytes = self.bytes();
        if bytes < MEMORY {
            return Ok(());
        }
        let mut unused: Vec<(u64, Tile)> = self.nodes.iter().filter(|(_, node)| node.used < self.frame).map(|(&tile, node)| (node.used, tile)).collect();
        unused.sort();
        for (_, tile) in unused {
            if bytes < MEMORY {
                return Ok(());
            }
            let node = self.nodes.remove(&tile).expect("it was just listed");
            bytes -= node.bytes;
            node.meshes.into_iter().flatten().for_each(|mesh| renderer.remove_instance_mesh(mesh));
        }
        if bytes < MEMORY { Ok(()) } else { Err(format!("What is in sight takes {} MB, more than the {} MB for all tiles", bytes >> 20, MEMORY >> 20)) }
    }

    /// How many it takes for `stream` to return `stands` or more.
    pub fn wanted(&self, eye: Vec3, stands: f32) -> usize {
        fn count(tile: Tile, [low, high]: [Vec3; 2], eye: Vec3, stands: f32, ground: &Terrain) -> usize {
            if tile.size == 0 || eye.distance(eye.clamp(low, high)) >= Tile::within(tile.size - 1) * stands {
                return 1;
            }
            1 + tile.parts(ground).into_iter().map(|(part, bounds)| count(part, bounds, eye, stands, ground)).sum::<usize>()
        }
        count(self.root, self.bounds, eye, stands.min(AHEAD), self.source.ground)
    }

    /// How many are in memory.
    pub fn count(&self) -> usize {
        self.nodes.len()
    }

    /// The tiles as they stand, the lamps glowing if `lit`.
    pub fn instances(&self, lit: bool, transform: [f32; 16], out: &mut Vec<AssetInstance>) {
        if self.nodes.contains_key(&self.root) {
            for kind in Kind::ALL.into_iter().filter(|&kind| lit || kind != Kind::Glow) {
                self.draw(self.root, kind, 1.0, transform, out);
            }
        }
    }

    /// Draws a tile's `kind` on the `fade` of its pixels, as
    /// `AssetInstance::fade` has it, or its quarters', or some of both.
    fn draw(&self, tile: Tile, kind: Kind, fade: f32, transform: [f32; 16], out: &mut Vec<AssetInstance>) {
        let node = &self.nodes[&tile];
        let parted = node.parted;
        let whole = parted == 0.0 || !self.source.holds(kind, tile.size - 1) || parted < 1.0 && self.source.alike(kind, tile.size - 1);
        if whole {
            out.extend(node.meshes[kind as usize].map(|mesh| AssetInstance { fade, ..AssetInstance::new(mesh, transform) }));
            return;
        }
        if parted < 1.0 {
            out.extend(node.meshes[kind as usize].map(|mesh| AssetInstance { fade: parted - 1.0, ..AssetInstance::new(mesh, transform) }));
        }
        for (part, _) in &node.parts {
            self.draw(*part, kind, parted, transform, out);
        }
    }

    /// The street lamps of the tiles nearest `eye`, `reach` metres around, in an
    /// order that stays as the eye moves.
    pub fn lights(&self, eye: Vec3, reach: f32) -> Vec<&Light> {
        let ground = self.source.ground;
        let near = |tile: Tile| {
            let [x0, z0, x1, z1] = tile.area(ground);
            Vec3::new(eye.x.clamp(x0, x1) - eye.x, 0.0, eye.z.clamp(z0, z1) - eye.z).length() < reach
        };
        self.nodes.iter().filter(|&(&tile, node)| !node.lights.is_empty() && near(tile)).flat_map(|(_, node)| &node.lights).collect()
    }
}

impl Source {
    /// Whether tiles of `size` draw `kind` just as those of the next size do.
    pub fn alike(&self, kind: Kind, size: usize) -> bool {
        self.look(kind, size) == self.look(kind, size + 1)
    }

    /// Whether tiles of `size` have their own of `kind`, not a larger one for
    /// them: that would hide what smaller ones have.
    pub fn holds(&self, kind: Kind, size: usize) -> bool {
        size >= crate::land::COMMON || (0..=size).any(|size| !self.alike(kind, size))
    }

    /// Which of its looks `kind` has on tiles of `size`.
    pub fn look(&self, kind: Kind, size: usize) -> usize {
        match kind {
            Kind::Water => 0,
            Kind::Ground | Kind::Buildings => size,
            Kind::Spruces | Kind::Larches | Kind::Pines | Kind::Beeches => size.max(crate::land::WOODED),
            Kind::Streets => crate::streets::level(size).unwrap_or(usize::MAX),
            Kind::Glow => size.min(crate::streets::GLOWS.len()),
        }
    }
}
