//! The streets of `flight_core::streets` as meshes: ribbons over the ground and
//! on bridges, kerbs, barriers and marker posts beside them, and the lamps.
//!
//! From afar all of them lie on the ground as plain ribbons, in large tiles
//! that are always there. Over those, small tiles near the eye are drawn in two
//! levels of detail that fade over one another, built on a thread of their own
//! as the eye comes near and dropped behind it: a whole city's would not fit in
//! memory. At night every lamp glows, and the near ones light what is under
//! them.
use crate::geometry::{push_box, push_cylinder, push_vertex, Pose};
use crate::junctions;
use crate::surfaces;
use crate::surfaces::{period, picture, square, GRASSED, SIZE, SQUARE, VARIANTS};
use crate::world::Mesh;
use cheet_core::terrain::Terrain;
use cheet_renderer::{impostor_model_fade, AssetInstance, AssetMesh, AssetVertex, DrawRange, Light, Material, Renderer, TextureData, Vertex, IMPOSTOR_FADE};
use flight_core::streets::{lamp_share, network, Kind, Lamp, Network, Street, DECK, LAMP_STYLES, POST, RAISED};
use flight_core::terrain::{ground, hash};
use glam::{Mat3, Quat, Vec2, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};

/// The near tiles' side and the far ones', metres, and how long a piece of
/// street goes to one of them.
const TILE: f32 = 500.0;
const FAR_TILE: f32 = 2_000.0;
const PIECE: f32 = 96.0;
/// A street is resurfaced every so many metres, in another of its looks.
const RESURFACED: f32 = 576.0;
/// How far over the ground they lie, and how much further each type does than
/// the one before, which where they cross stays under it.
const LIFT: f32 = 0.08;
const STACKED: f32 = 0.015;
/// How far a pavement stands over its street, and a street's middle over its
/// sides, for the rain to run off.
pub(crate) const KERB: f32 = 0.12;
pub(crate) const CROWN: f32 = 0.04;
/// The sides reach this far out, and down into the ground. A raised street's
/// reach out further by a share of how high it stands, and are walls from
/// `WALLED` metres on.
pub(crate) const BANK: [f32; 2] = [0.35, 0.6];
const SPREAD: f32 = 0.2;
const WALLED: f32 = 1.0;

/// A level of detail of the streets.
pub(crate) struct Level {
    /// How far off, metres, it gives way to the next.
    until: f32,
    /// The longest stretch it draws straight, and how far that may stray from
    /// the ground, metres.
    longest: f32,
    strays: f32,
    /// How far it is sunk, metres, and drawn before what lies as deep all the
    /// same: see the renderer's depth ranks. Near by a further level lies out of
    /// sight under a nearer one, and from afar it shows through the ground.
    pub(crate) sunk: f32,
    pub(crate) rank: f32,
    /// How much further before it each type of street is than the one before.
    pub(crate) stacked: f32,
}

pub(crate) const LEVELS: [Level; 3] = [
    Level { until: 350.0, longest: 10.0, strays: 0.02, sunk: 0.0, rank: 0.4, stacked: 0.1 },
    Level { until: 1_500.0, longest: 32.0, strays: 0.05, sunk: 0.03, rank: 0.2, stacked: 0.1 },
    // Past here a street is a pixel wide or two, lost in the haze.
    Level { until: 9_000.0, longest: PIECE, strays: 0.3, sunk: 0.35, rank: 0.6, stacked: 0.0 },
];
/// The levels built as the eye comes near; how much nearer than they are drawn
/// from, metres, and how much further off they are dropped again.
const NEAR: usize = 2;
const AHEAD: f32 = 150.0;
const BEHIND: f32 = 400.0;
/// How many are asked for at once.
const ORDERS: usize = 2;
const SHORTEST: f32 = 1.0;

/// The lamps' glow by night: how far off each level gives way to the next, and
/// the glow's radius there, so a lamp stays wider than a pixel. The nearest is
/// the lens itself. The same light comes from each. Past the first two, which
/// come with the near streets, all the lamps glow alike.
const GLOWS: [(f32, f32); 4] = [(350.0, 0.0), (1_500.0, 0.25), (4_500.0, 1.2), (12_000.0, 3.6)];

/// Per lamp style its light's colour, linear, its intensity, against the
/// sun's hundred thousand lux, and how far it reaches, metres.
const LIGHTS: [([f32; 3], f32, f32); LAMP_STYLES.len()] = [
    // Sodium, a warm bulb, and two neutral LEDs: some 1,000, 500, 1,500 and
    // 3,500 candela.
    ([1.0, 0.60, 0.26], 0.012, 24.0),
    ([1.0, 0.76, 0.48], 0.006, 16.0),
    ([1.0, 0.92, 0.80], 0.018, 26.0),
    ([1.0, 0.92, 0.80], 0.040, 38.0),
];
/// The light of a lamp from afar, whatever its style.
const AFAR: ([f32; 3], f32) = ([1.0, 0.80, 0.55], 0.014);
/// Lamps within this many metres of the eye light what is around them, the
/// nearest so many.
const LIGHT_REACH: f32 = 500.0;
const MOST_LIGHTS: usize = 400;

/// The materials, after the pictures of every type of street.
pub(crate) const PLAIN: usize = Kind::ALL.len() * VARIANTS;
const STEEL: usize = PLAIN + 1;
/// Junctions and banks: see `surfaces::square`.
pub(crate) const GROUNDS: usize = STEEL + 1;

pub(crate) const PAINT: Vec3 = Vec3::new(0.84, 0.84, 0.81);
const CONCRETE: Vec3 = Vec3::new(0.62, 0.61, 0.58);
const GALVANISED: Vec3 = Vec3::new(0.62, 0.64, 0.66);
const IRON: Vec3 = Vec3::new(0.10, 0.12, 0.11);
const GRAPHITE: Vec3 = Vec3::new(0.24, 0.25, 0.27);

/// What a near tile holds.
struct Site {
    /// Pieces of streets: which street, and from and to where along it.
    pieces: Vec<(usize, f32, f32)>,
    /// Their places among the network's.
    junctions: Vec<usize>,
    lamps: Vec<Lamp>,
}

/// A level of a near tile.
#[derive(Clone, Copy, PartialEq)]
enum Built {
    Missing,
    Ordered,
    /// Its streets' mesh and its lamps' glow, if it has any.
    Ready([Option<u32>; 2]),
}

struct Tile {
    low: Vec3,
    high: Vec3,
    near: [Built; NEAR],
    /// Per level past those, its lamps' glow.
    glows: [Option<u32>; GLOWS.len() - NEAR],
    lights: Vec<Light>,
}

impl Tile {
    fn distance(&self, eye: Vec3) -> f32 {
        eye.distance(eye.clamp(self.low, self.high))
    }
}

/// A level of a tile, by its index, built.
struct Delivery {
    tile: usize,
    level: usize,
    streets: Mesh,
    glow: Mesh,
}

/// The streets, registered with the renderer as far as they are built.
pub(crate) struct Streets {
    tiles: Vec<Tile>,
    far: Vec<u32>,
    /// To and from the thread that builds the near tiles, which ends once
    /// nobody orders any more.
    orders: Sender<(usize, usize)>,
    deliveries: Receiver<Delivery>,
    /// Holds the pictures everything draws with.
    pictures: AssetMesh,
}

impl Streets {
    /// All of the streets from afar; the near ones come with [`Streets::stream`].
    pub fn build(renderer: &mut Renderer) -> Result<Self, String> {
        let (network, ground) = (network(), ground());
        // The pictures upload once, with a mesh that only holds them.
        let pictures: Vec<Vec<u8>> = Kind::ALL.iter().flat_map(|&kind| (0..VARIANTS).map(move |variant| picture(kind, variant))).chain((0..surfaces::SQUARES).map(square)).collect();
        let mut sample = Mesh::default();
        sample.flat(PLAIN, [Vec3::ZERO, Vec3::Z, Vec3::X], PAINT);
        let (vertices, indices, ranges) = indexed(sample);
        let pictures = renderer.create_asset_mesh(&vertices, &indices, &ranges, &materials(Some(&pictures)))?.untraced();

        let cell = |at: [f32; 2], side: f32| at.map(|v| (v / side).floor() as i32);
        let mut sites = BTreeMap::<[i32; 2], Site>::new();
        let mut far = BTreeMap::<[i32; 2], Mesh>::new();
        for (index, street) in network.streets.iter().enumerate() {
            for piece in 0..(street.length() / PIECE).ceil() as usize {
                let from = piece as f32 * PIECE;
                let to = (from + PIECE).min(street.length());
                let middle = street.at((from + to) * 0.5).0;
                let site = sites.entry(cell(middle, TILE)).or_insert_with(Site::empty);
                site.pieces.extend(street.paved(from, to).into_iter().map(|[from, to]| (index, from, to)));
                // From afar they are whole: a junction is a few pixels.
                Stretch::new(network, &ground, (index, from, to)).lay(NEAR, far.entry(cell(middle, FAR_TILE)).or_default());
            }
        }
        for (index, junction) in network.junctions.iter().enumerate() {
            sites.entry(cell(junction.at, TILE)).or_insert_with(Site::empty).junctions.push(index);
        }
        for &lamp in &network.lamps {
            sites.entry(cell(lamp.at, TILE)).or_insert_with(Site::empty).lamps.push(lamp);
        }
        let far = far.into_values().map(|mesh| upload(renderer, mesh, &materials(None), Some(&pictures))).collect::<Result<Vec<_>, _>>()?;
        let sites: Vec<Site> = sites.into_values().filter(|site| !site.pieces.is_empty() || !site.junctions.is_empty() || !site.lamps.is_empty()).collect();
        let tiles = sites.iter().map(|site| Self::tile(renderer, network, &ground, site)).collect::<Result<_, _>>()?;

        let (orders, ordered) = mpsc::channel::<(usize, usize)>();
        let (deliver, deliveries) = mpsc::channel();
        std::thread::spawn(move || {
            for (tile, level) in ordered {
                let (streets, glow) = sites[tile].build(network, &ground, level);
                // Nobody waits for it once the world is gone.
                if deliver.send(Delivery { tile, level, streets, glow }).is_err() {
                    return;
                }
            }
        });
        Ok(Self { tiles, far: far.into_iter().flatten().collect(), orders, deliveries, pictures })
    }

    /// A near tile without its near levels.
    fn tile(renderer: &mut Renderer, network: &Network, ground: &Terrain, site: &Site) -> Result<Tile, String> {
        let feet = site.lamps.iter().map(|lamp| (lamp, foot(lamp)));
        let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let edges = site.pieces.iter().flat_map(|&piece| {
            let stretch = Stretch::new(network, ground, piece);
            [piece.1, (piece.1 + piece.2) * 0.5, piece.2].into_iter().flat_map(move |s| [-1.0, 1.0].map(|side| stretch.over(s, side * stretch.street.half(), 0.0)))
        });
        let middles = site.junctions.iter().map(|&junction| junctions::middle(network, ground, &network.junctions[junction]));
        for point in edges.chain(middles).chain(feet.clone().map(|(_, foot)| foot)) {
            (low, high) = (low.min(point), high.max(point));
        }
        let mut glows = [None; GLOWS.len() - NEAR];
        for (i, id) in glows.iter_mut().enumerate() {
            let mut mesh = Mesh::default();
            for (lamp, foot) in feet.clone() {
                build_glow(lamp, foot, NEAR + i, &mut mesh);
            }
            *id = upload(renderer, mesh, &glowing(NEAR + i), None)?;
        }
        let lights = feet
            .map(|(lamp, foot)| {
                let (color, intensity, radius) = LIGHTS[lamp.style];
                Light {
                    // Under the housing, which would shade the street.
                    position: (lens(lamp, foot) - Vec3::Y * 0.12).to_array(),
                    color,
                    intensity,
                    radius,
                    source_radius: 0.15,
                    shadow_clearance: 0.3,
                    bounce: false,
                }
            })
            .collect();
        Ok(Tile { low, high, near: [Built::Missing; NEAR], glows, lights })
    }

    /// Takes in what was built since, one level a frame, drops what `eye` has
    /// left behind and orders the nearest of what it comes to.
    pub fn stream(&mut self, renderer: &mut Renderer, eye: Vec3) -> Result<(), String> {
        match self.deliveries.try_recv() {
            Ok(Delivery { tile, level, streets, glow }) => {
                let streets = upload(renderer, streets, &materials(None), Some(&self.pictures))?;
                self.tiles[tile].near[level] = Built::Ready([streets, upload(renderer, glow, &glowing(level), None)?]);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => return Err("the thread that builds the streets stopped".into()),
        }
        let mut wanted = Vec::new();
        let mut ordered = 0;
        for (index, tile) in self.tiles.iter_mut().enumerate() {
            let distance = tile.distance(eye);
            for (level, built) in tile.near.iter_mut().enumerate() {
                let seen = LEVELS[level].until * (1.0 + IMPOSTOR_FADE);
                match *built {
                    Built::Missing if distance < seen + AHEAD => wanted.push((distance, index, level)),
                    Built::Ready(meshes) if distance > seen + BEHIND => {
                        meshes.into_iter().flatten().for_each(|mesh| renderer.remove_instance_mesh(mesh));
                        *built = Built::Missing;
                    }
                    Built::Ordered => ordered += 1,
                    _ => {}
                }
            }
        }
        wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, tile, level) in wanted.into_iter().take(ORDERS.saturating_sub(ordered)) {
            self.orders.send((tile, level)).map_err(|_| "the thread that builds the streets stopped")?;
            self.tiles[tile].near[level] = Built::Ordered;
        }
        Ok(())
    }

    pub fn meshes(&self) -> Vec<u32> {
        let near = self.tiles.iter().flat_map(|tile| {
            let built = tile.near.iter().filter_map(|built| if let Built::Ready(meshes) = built { Some(meshes) } else { None });
            built.flatten().chain(&tile.glows).flatten()
        });
        near.chain(&self.far).copied().collect()
    }

    /// The streets as `eye` sees them, the lamps glowing if `lit`.
    pub fn instances(&self, eye: Vec3, lit: bool, transform: [f32; 16], out: &mut Vec<AssetInstance>) {
        out.extend(self.far.iter().map(|&mesh| AssetInstance::new(mesh, transform)));
        for tile in &self.tiles {
            let distance = tile.distance(eye);
            let near = |part: usize| tile.near.map(|built| if let Built::Ready(meshes) = built { Some(meshes[part]) } else { None });
            pick(distance, near(0).into_iter().zip(LEVELS.iter().map(|level| level.until)), transform, out);
            if lit {
                let glows = near(1).into_iter().chain(tile.glows.map(Some));
                pick(distance, glows.zip(GLOWS.iter().map(|glow| glow.0)), transform, out);
            }
        }
    }

    /// The lamps' lights nearest `eye`, around the aircraft as everything drawn
    /// is, in an order that stays as the eye moves.
    pub fn lights(&self, aircraft: Vec3, eye: Vec3) -> Vec<Light> {
        let near = self.tiles.iter().filter(|tile| tile.distance(eye) < LIGHT_REACH).flat_map(|tile| &tile.lights);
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

impl Site {
    fn empty() -> Self {
        Self { pieces: Vec::new(), junctions: Vec::new(), lamps: Vec::new() }
    }

    /// Its streets and lamps at `level`, one of the near ones, and their glow.
    fn build(&self, network: &Network, ground: &Terrain, level: usize) -> (Mesh, Mesh) {
        let (mut streets, mut glow) = (Mesh::default(), Mesh::default());
        for &piece in &self.pieces {
            let stretch = Stretch::new(network, ground, piece);
            stretch.lay(level, &mut streets);
            stretch.furnish(level, &mut streets);
            stretch.abut(&mut streets);
            if level == 0 {
                stretch.mark_ends(&mut streets);
            }
        }
        for &junction in &self.junctions {
            junctions::pave(network, ground, &network.junctions[junction], level, &mut streets);
        }
        for lamp in &self.lamps {
            let foot = foot(lamp);
            build_lamp(lamp, foot, level, &mut streets);
            build_glow(lamp, foot, level, &mut glow);
        }
        (streets, glow)
    }
}

fn foot(lamp: &Lamp) -> Vec3 {
    let [x, z] = lamp.at;
    Vec3::new(x, lamp.foot, z)
}

/// Draws the level that stands `distance` off, and past the edge of one, both
/// it and the next, over which it fades out. One not built yet is stood in for
/// by the next.
fn pick(distance: f32, levels: impl Iterator<Item = (Option<Option<u32>>, f32)>, transform: [f32; 16], out: &mut Vec<AssetInstance>) {
    let mut from = 0.0;
    for (built, until) in levels {
        let Some(mesh) = built else { continue };
        if distance >= from {
            let fade = impostor_model_fade(until, distance);
            out.extend(mesh.filter(|_| fade > 0.0).map(|mesh| AssetInstance { fade, ..AssetInstance::new(mesh, transform) }));
        }
        from = until;
    }
}

/// A mesh with each corner its triangles share once.
fn indexed(mesh: Mesh) -> (Vec<AssetVertex>, Vec<u32>, Vec<DrawRange>) {
    let (corners, _, ranges) = mesh.flatten();
    let mut vertices = Vec::new();
    let mut seen = HashMap::<[u32; 15], u32>::with_capacity(corners.len() / 3);
    let indices = corners
        .into_iter()
        .map(|corner| {
            let AssetVertex { position: [x, y, z], normal: [nx, ny, nz], color: [r, g, b], uv: [u, v], tangent: [tx, ty, tz, tw], .. } = corner;
            *seen.entry([x, y, z, nx, ny, nz, r, g, b, u, v, tx, ty, tz, tw].map(f32::to_bits)).or_insert_with(|| {
                vertices.push(corner);
                vertices.len() as u32 - 1
            })
        })
        .collect();
    (vertices, indices, ranges)
}

fn upload(renderer: &mut Renderer, mesh: Mesh, materials: &[Material], pictures: Option<&AssetMesh>) -> Result<Option<u32>, String> {
    let (vertices, indices, ranges) = indexed(mesh);
    if vertices.is_empty() {
        return Ok(None);
    }
    let mut mesh = renderer.create_asset_mesh(&vertices, &indices, &ranges, materials)?.untraced().glowing_alone();
    if let Some(pictures) = pictures {
        mesh = mesh.sharing_materials(pictures)?;
    }
    let id = crate::assets::next_mesh_id();
    renderer.set_instance_mesh(id, mesh)?;
    Ok(Some(id))
}

/// What is driven on, as `picture` has it.
fn paved(picture: Option<&Vec<u8>>) -> Material<'_> {
    let picture = picture.map(|pixels| TextureData { width: SIZE[0] as u32, height: SIZE[1] as u32, pixels });
    Material { double_sided: false, casts_shadow: false, textures: [picture, None, None, None, None], ..Default::default() }
}

/// Every type of street in each of its looks, then what stands beside them, and
/// junctions and banks.
fn materials(pictures: Option<&[Vec<u8>]>) -> Vec<Material<'_>> {
    // Fresh asphalt shines a little; gravel does not.
    let roughness = |i: usize| if i / VARIANTS == Kind::Track as usize { 0.97 } else { [0.78, 0.9, 0.86][i % VARIANTS] };
    let mut materials: Vec<Material> = (0..PLAIN).map(|i| Material { roughness: roughness(i), ..paved(pictures.map(|p| &p[i])) }).collect();
    // The greybox builders' winding is not to be trusted: both sides draw.
    materials.push(Material { roughness: 0.8, ..Default::default() });
    materials.push(Material { roughness: 0.45, metallic: 0.6, ..Default::default() });
    materials.extend((0..surfaces::SQUARES).map(|look| Material { roughness: 0.88, ..paved(pictures.map(|p| &p[PLAIN + look])) }));
    materials
}

/// The lamps' glow at `level`, per style: as bright as what it lights says a
/// source of that size is.
fn glowing(level: usize) -> Vec<Material<'static>> {
    let styles: Vec<([f32; 3], f32)> = if level < NEAR { LIGHTS.iter().map(|light| (light.0, light.1)).collect() } else { vec![AFAR] };
    styles
        .into_iter()
        .map(|(color, intensity)| {
            let radius = GLOWS[level].1;
            let area = if level == 0 { 0.1 } else { 2.0 * radius * radius };
            Material { emissive: color.map(|v| v * intensity * PI / area), base_color: [0.0, 0.0, 0.0, 1.0], casts_shadow: false, ..Default::default() }
        })
        .collect()
}

/// A place across a street: how far right of its middle, how far over its
/// surface, and whether it belongs to what is driven on, or is the foot of its
/// bank, in the ground or at the bottom of a bridge's deck.
#[derive(Clone, Copy)]
pub(crate) struct Rib {
    pub(crate) x: f32,
    pub(crate) lift: f32,
    pub(crate) driven: bool,
    pub(crate) foot: bool,
}

/// The street's cross section at `level`, left to right.
fn ribs(street: &Street, level: usize) -> Vec<Rib> {
    let (carriage, half) = (street.carriage, street.half());
    let rib = |x: f32, lift: f32| Rib { x, lift, driven: x.abs() <= carriage, foot: false };
    let side: Vec<Rib> = match (level, street.kind) {
        (0, Kind::Village) => vec![rib(carriage, 0.0), rib(carriage + 0.02, KERB), rib(half, KERB)],
        (0, _) => vec![rib(carriage, 0.0), rib(half, -0.03)],
        _ => vec![rib(half, 0.0)],
    };
    let side: Vec<Rib> = side.into_iter().chain([Rib { foot: true, ..rib(half + BANK[0], 0.0) }]).collect();
    let left = side.iter().rev().map(|r| Rib { x: -r.x, ..*r });
    left.chain([rib(0.0, CROWN)]).chain(side.iter().copied()).collect()
}

/// Where a street's pictures hold what is `x` right of its middle, 0 to 1: they
/// are as wide as its type usually is, and only what is driven on stretches.
pub(crate) fn across(street: &Street, x: f32) -> f32 {
    let (kind, off) = (street.kind, x.abs());
    let usual = if off <= street.carriage { off / street.carriage * kind.carriage() } else { kind.carriage() + off - street.carriage };
    // A bank goes on as the edge it falls from.
    ((usual / kind.half()).min(0.995).copysign(x) + 1.0) * 0.5
}

/// A bank's corners as its grass lies on them, whichever way it faces.
pub(crate) fn on_grass(corners: [AssetVertex; 6]) -> [AssetVertex; 6] {
    corners.map(|corner| {
        let [x, y, z] = corner.position;
        AssetVertex { uv: [(x + y) / SQUARE, (z + y) / SQUARE], ..corner }
    })
}

/// The same corners as those of a wall.
pub(crate) fn in_concrete(corners: [AssetVertex; 6]) -> [AssetVertex; 6] {
    corners.map(|corner| AssetVertex { color: CONCRETE.to_array(), uv: [0.0; 2], ..corner })
}

/// A piece of a street, `from` and `to` metres along it.
pub(crate) struct Stretch<'a> {
    network: &'a Network,
    ground: &'a Terrain,
    pub(crate) street: &'a Street,
    /// Its place among the network's streets.
    index: usize,
    from: f32,
    to: f32,
}

impl<'a> Stretch<'a> {
    pub(crate) fn new(network: &'a Network, ground: &'a Terrain, (index, from, to): (usize, f32, f32)) -> Self {
        Self { network, ground, street: &network.streets[index], index, from, to }
    }

    pub(crate) fn over(&self, s: f32, x: f32, lift: f32) -> Vec3 {
        let [px, pz] = self.street.beside(s, x);
        // Two streets of a type lie a little apart as well.
        let stacked = self.street.kind as usize as f32 * STACKED + (self.index % 3) as f32 * 0.004;
        Vec3::new(px, self.street.over(self.ground, s, x) + LIFT + stacked + lift, pz)
    }

    pub(crate) fn place(&self, s: f32, rib: Rib) -> Vec3 {
        if !rib.foot {
            return self.over(s, rib.x, rib.lift);
        }
        if self.street.bridge {
            return self.over(s, rib.x, -DECK);
        }
        self.footing(s, rib)
    }

    /// Where the bank of a street, or the wall a bridge ends at, stands.
    pub(crate) fn footing(&self, s: f32, rib: Rib) -> Vec3 {
        // Out by a share of how high it is, then into the ground.
        let edge = self.over(s, rib.x, 0.0);
        let raised = (edge.y - self.shaped([edge.x, edge.z])).max(0.0);
        let [x, z] = self.street.beside(s, rib.x + (SPREAD * raised).copysign(rib.x));
        Vec3::new(x, self.shaped([x, z]).min(edge.y) - BANK[1], z)
    }

    /// The ground's height as the streets have it.
    fn shaped(&self, at: [f32; 2]) -> f32 {
        self.network.grading.height(self.ground, at)
    }

    /// How far it lies over the ground.
    fn raised(&self, s: f32) -> f32 {
        let at = self.over(s, 0.0, 0.0);
        at.y - self.shaped([at.x, at.z])
    }

    /// Whether its sides are concrete there, not grass.
    pub(crate) fn walled(&self, s: f32) -> bool {
        self.street.bridge || self.raised(s) > WALLED
    }

    fn way(&self, s: f32, x: f32) -> Vec3 {
        (self.over(s + 1.0, x, 0.0) - self.over(s - 1.0, x, 0.0)).normalize()
    }

    fn clearance(&self, s: f32, x: f32) -> f32 {
        self.clear_of(s, x, |_| true)
    }

    /// The same of those streets that `of` takes. What passes under a bridge or
    /// over it is not in its way.
    fn clear_of(&self, s: f32, x: f32, of: impl Fn(&Street) -> bool) -> f32 {
        let streets = &self.network.streets;
        self.network.clearance(self.street.beside(s, x), |other| other != self.index && !self.street.goes_on.contains(&other) && streets[other].bridge == self.street.bridge && of(&streets[other]))
    }

    /// Whether the edge on that side (-1 left, 1 right) lies in the mouth of
    /// another street, where nothing may stand in the way.
    fn open(&self, s: f32, side: f32) -> bool {
        self.clearance(s, side * (self.street.carriage + 0.1)) < 0.0
    }

    /// Which of its looks this piece of it has.
    pub(crate) fn variant(&self) -> usize {
        let laid = (self.from / RESURFACED).floor() as i32;
        (hash(self.street.look, laid, 89 + self.street.kind as u32) * VARIANTS as f32) as usize
    }

    /// Where along it the ribbon needs a rib, so it keeps to the ground and
    /// the bends, and to the mouths of other streets.
    fn stations(&self, level: usize) -> Vec<f32> {
        let mut stations = vec![self.from];
        self.divide(level, self.from, self.to, &mut stations);
        stations
    }

    fn divide(&self, level: usize, from: f32, to: f32, out: &mut Vec<f32>) {
        let middle = (from + to) * 0.5;
        let half = self.street.half();
        let strays = [-half, 0.0, half].into_iter().any(|x| {
            let straight = (self.over(from, x, 0.0) + self.over(to, x, 0.0)) * 0.5;
            straight.distance(self.over(middle, x, 0.0)) > LEVELS[level].strays
        });
        let mouth = level == 0 && [-1.0, 1.0].into_iter().any(|side| [from, to].into_iter().any(|s| self.open(s, side) != self.open(middle, side)));
        if to - from > LEVELS[level].longest || ((strays || mouth) && to - from > 2.0 * SHORTEST) {
            self.divide(level, from, middle, out);
            self.divide(level, middle, to, out);
        } else {
            out.push(to);
        }
    }

    /// The ribbon itself.
    fn lay(&self, level: usize, mesh: &mut Mesh) {
        let kind = self.street.kind;
        let ribs = ribs(self.street, level);
        let detail = &LEVELS[level];
        let rank = 1.0 + detail.rank + detail.stacked * kind as usize as f32;
        let material = kind as usize * VARIANTS + self.variant();
        let (mut paving, mut banks, mut walls) = (Vec::new(), Vec::new(), Vec::new());
        let length = period(kind);
        // From the start of a picture, so the numbers stay small.
        let first = (self.from / length).floor() * length;
        let vertex = |s: f32, rib: Rib, normal: Vec3| {
            let right = self.way(s, 0.0).cross(Vec3::Y).normalize();
            AssetVertex {
                position: (self.place(s, rib) - Vec3::Y * detail.sunk).to_array(),
                normal: normal.to_array(),
                color: [1.0; 3],
                material: 0.0,
                uv: [across(self.street, rib.x), (s - first) / length],
                tangent: right.extend(rank).to_array(),
            }
        };
        for ends in self.stations(level).windows(2) {
            let [from, to] = [ends[0], ends[1]];
            let middle = (from + to) * 0.5;
            // Pavements and verges leave the mouths of other streets open.
            let open = [-1.0, 1.0].map(|side| level == 0 && self.open(middle, side));
            // A bridge has an underside too, from its right to its left.
            let under = self.street.bridge.then(|| [ribs[ribs.len() - 1], ribs[0]]);
            for [a, b] in ribs.windows(2).map(|pair| [pair[0], pair[1]]).chain(under) {
                let side = usize::from(a.x + b.x > 0.0);
                if !(a.driven && b.driven || a.foot && b.foot) && open[side] {
                    continue;
                }
                let normal = |s: f32| {
                    let across = self.place(s, b) - self.place(s, a);
                    across.cross(self.way(s, (a.x + b.x) * 0.5)).normalize()
                };
                let (near, far) = (normal(from), normal(to));
                let [a0, b0, a1, b1] = [vertex(from, a, near), vertex(from, b, near), vertex(to, a, far), vertex(to, b, far)];
                let corners = [a0, b0, b1, a0, b1, a1];
                if !(a.foot || b.foot) {
                    paving.extend(corners);
                } else if self.walled(middle) {
                    walls.extend(in_concrete(corners));
                } else {
                    banks.extend(on_grass(corners));
                }
            }
        }
        mesh.part(material).extend(paving);
        mesh.part(GROUNDS + GRASSED).extend(banks);
        mesh.part(PLAIN).extend(walls);
    }

    /// The walls a bridge ends at, which close what leads up to it.
    fn abut(&self, mesh: &mut Mesh) {
        let street = self.street;
        let paved = street.paved(0.0, street.length());
        let (Some(first), Some(last)) = (paved.first(), paved.last()) else { return };
        for (lands, s, here) in [(street.lands[0], first[0], self.from), (street.lands[1], last[1], self.to)] {
            if !lands || s != here {
                continue;
            }
            let half = street.half();
            let [left, right] = [-1.0, 1.0].map(|side| {
                let foot = Rib { x: side * (half + BANK[0]), lift: 0.0, driven: false, foot: true };
                [self.over(s, side * half, 0.0), self.footing(s, foot)]
            });
            mesh.quad(PLAIN, [left[1], right[1], right[0], left[0]], CONCRETE);
        }
    }

    /// White bars where it ends at a greater street, or crosses one.
    fn mark_ends(&self, mesh: &mut Mesh) {
        let kind = self.street.kind;
        if !matches!(kind, Kind::Lane | Kind::Country | Kind::Village) {
            return;
        }
        // Into one that runs across, not one it goes on as.
        let past = self.street.carriage + 2.5;
        let gives_way = |s: f32| [-past, 0.0, past].into_iter().all(|x| self.clear_of(s, x, |other| other.kind > kind) < 0.4);
        let half = self.street.carriage - 0.25;
        for s in self.from as i32..self.to as i32 {
            let s = s as f32;
            let (before, after) = (gives_way(s), gives_way(s + 1.0));
            // Across the lane that comes up to it: the right one going on, the
            // left one going back.
            let (at, lane) = match (before, after) {
                (false, true) => (s, [0.15, half]),
                (true, false) => (s + 1.0, [-half, -0.15]),
                _ => continue,
            };
            let [near, far] = [at - 0.2, at + 0.2].map(|s| lane.map(|x| self.over(s, x, CROWN + 0.02)));
            mesh.quad(PLAIN, [near[0], near[1], far[1], far[0]], PAINT);
        }
    }

    /// Barriers along highways, bridges and where the ground falls away, marker
    /// posts elsewhere along country roads, and what bridges stand on. Further
    /// off, no posts.
    fn furnish(&self, level: usize, mesh: &mut Mesh) {
        let (street, kind) = (self.street, self.street.kind);
        let fast = matches!(kind, Kind::Highway | Kind::Motorway);
        let raised = [self.from, (self.from + self.to) * 0.5, self.to].into_iter().any(|s| self.raised(s) > RAISED);
        if !(fast || street.bridge || raised || kind == Kind::Country) {
            return;
        }
        const SPAN: f32 = 8.0;
        let (mut plain, mut steel) = (Vec::new(), Vec::new());
        // Along the highways, now and then of concrete instead.
        let solid = fast && self.variant() == 2;
        // On a bridge at its edge, else just off what is driven on.
        let out = if street.bridge { street.half() - 0.15 } else { street.carriage + 0.45 };
        let kerb = if kind == Kind::Village && (street.bridge || raised) { KERB } else { 0.0 };
        for i in 0..((self.to - self.from) / SPAN).ceil() as i32 {
            let from = self.from + i as f32 * SPAN;
            let to = (from + SPAN).min(self.to);
            if to - from < 0.5 {
                continue;
            }
            // Round a bend it takes a few bars, each straight.
            let ways = [from, (from + to) * 0.5, to].map(|s| Vec2::from_array(street.at(s).1));
            let turn = ways[0].angle_to(ways[1]).abs() + ways[1].angle_to(ways[2]).abs();
            let bars = (turn / 0.12).ceil().clamp(1.0, 8.0) as usize;
            let line = |x: f32, lift: f32| -> Vec<Vec3> { (0..=bars).map(|bar| self.over(from + (to - from) * bar as f32 / bars as f32, x, lift)).collect() };
            for side in [-1.0, 1.0] {
                if [from, (from + to) * 0.5, to].into_iter().any(|s| self.open(s, side)) {
                    continue;
                }
                let x = side * out;
                let falls = street.bridge || self.raised(from) > RAISED || {
                    let beyond = street.beside(from, side * (street.half() + 6.0));
                    self.over(from, x, 0.0).y - self.shaped(beyond) > 1.7
                };
                if solid {
                    push_bars(&mut plain, &line(x, kerb + 0.42), [0.12, 0.42], CONCRETE);
                } else if fast || falls {
                    push_bars(&mut steel, &line(x, kerb + 0.62), [0.04, 0.155], GALVANISED);
                    // Over a drop, a handrail.
                    if street.bridge {
                        push_bars(&mut steel, &line(x, kerb + 1.05), [0.03, 0.03], GALVANISED);
                    }
                    if level == 0 {
                        let foot = self.over(from, x + side * 0.08, kerb + 0.35);
                        push_box(&mut steel, Pose::at(foot), Vec3::ZERO, Vec3::new(0.05, if street.bridge { 0.7 } else { 0.42 }, 0.05), GALVANISED);
                    }
                } else if level == 0 && i % 4 == 0 {
                    // White, with a black band round its head.
                    let foot = Pose::at(self.over(from, x, 0.0));
                    push_box(&mut plain, foot, Vec3::Y * 0.35, Vec3::new(0.06, 0.45, 0.06), PAINT);
                    push_box(&mut plain, foot, Vec3::Y * 0.88, Vec3::new(0.062, 0.08, 0.062), IRON);
                    push_box(&mut plain, foot, Vec3::Y * 1.0, Vec3::new(0.06, 0.04, 0.06), PAINT);
                }
            }
            if kind == Kind::Highway {
                push_bars(&mut plain, &line(0.0, 0.2), [0.3, 0.2], CONCRETE);
                push_bars(&mut plain, &line(0.0, 0.65), [0.12, 0.25], CONCRETE);
            }
            if street.bridge && i % 4 == 2 {
                self.push_pier(from, &mut plain);
            }
        }
        mesh.greybox(PLAIN, &plain);
        mesh.greybox(STEEL, &steel);
    }

    /// What holds a bridge up `s` metres along, where it is high enough to need
    /// it and no street runs under it.
    fn push_pier(&self, s: f32, out: &mut Vec<Vertex>) {
        let at = self.street.beside(s, 0.0);
        let streets = &self.network.streets;
        let bottom = self.ground.height(at[0], at[1]) - 3.0;
        let top = self.over(s, 0.0, -DECK).y;
        if top - bottom < 6.0 || self.network.clearance(at, |other| !streets[other].bridge) < 1.5 {
            return;
        }
        let way = Vec3::new(self.street.at(s).1[0], 0.0, self.street.at(s).1[1]);
        let turned = Quat::from_mat3(&Mat3::from_cols(way.cross(Vec3::Y), Vec3::Y, -way));
        let half = Vec3::new(self.street.carriage * 0.6, (top - bottom) * 0.5, 0.5);
        push_box(out, Pose::new(Vec3::new(at[0], (top + bottom) * 0.5, at[1]), turned), Vec3::ZERO, half, CONCRETE);
    }
}

/// Bars along `line`, from each of its points to the next, this much either side
/// of and over it.
fn push_bars(out: &mut Vec<Vertex>, line: &[Vec3], [aside, over]: [f32; 2], color: Vec3) {
    for ends in line.windows(2) {
        let span = ends[1] - ends[0];
        let forward = span.normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let turned = Quat::from_mat3(&Mat3::from_cols(right, right.cross(forward), -forward));
        push_box(out, Pose::new((ends[0] + ends[1]) * 0.5, turned), Vec3::ZERO, Vec3::new(aside, over, span.length() * 0.5), color);
    }
}

/// Standing on `foot`, +X toward the street.
fn stand(lamp: &Lamp, foot: Vec3) -> Pose {
    Pose::new(foot, Quat::from_rotation_y((-lamp.toward[1]).atan2(lamp.toward[0])))
}

/// Where its light comes from.
fn lens(lamp: &Lamp, foot: Vec3) -> Vec3 {
    let style = &LAMP_STYLES[lamp.style];
    stand(lamp, foot).point(Vec3::new(style.reach, style.height, 0.0))
}

/// The post and its head: whole near by, further off only its lines.
fn build_lamp(lamp: &Lamp, foot: Vec3, level: usize, mesh: &mut Mesh) {
    let pose = stand(lamp, foot);
    let LampShape { color, post, arm, head } = shape(lamp.style);
    let (sides, mut steel) = (if level == 0 { 10 } else { 3 }, Vec::new());
    push_cylinder(&mut steel, &pose, Vec3::Y * -0.4, Vec3::Y * post, POST * 0.8, sides, color);
    let arm: Vec<Vec3> = if level == 0 { arm } else { arm.first().into_iter().chain(arm.last()).copied().collect() };
    for joint in arm.windows(2) {
        push_cylinder(&mut steel, &pose, joint[0], joint[1], 0.04, sides, color);
    }
    for (centre, half) in &head[..if level == 0 { head.len() } else { 1 }] {
        push_box(&mut steel, pose, *centre, *half, color);
    }
    if level == 0 {
        // The sleeve at its foot, with the door to its fuses.
        push_cylinder(&mut steel, &pose, Vec3::Y * -0.4, Vec3::Y * 0.9, POST * 1.35, sides, color);
        push_box(&mut steel, pose, Vec3::new(-POST * 1.3, 0.6, 0.0), Vec3::new(0.02, 0.18, 0.05), color * 0.8);
    }
    mesh.greybox(STEEL, &steel);
}

struct LampShape {
    color: Vec3,
    /// How high its post is, and the points its arm runs through.
    post: f32,
    arm: Vec<Vec3>,
    /// The boxes its head is of, centres and half extents, the largest first.
    head: Vec<(Vec3, Vec3)>,
}

/// `LAMP_STYLES`, as they look.
fn shape(style: usize) -> LampShape {
    let at = |x: f32, y: f32| Vec3::new(x, y, 0.0);
    let (height, reach) = (LAMP_STYLES[style].height, LAMP_STYLES[style].reach);
    match style {
        // A gooseneck over a bell.
        0 => LampShape {
            color: Vec3::new(0.18, 0.27, 0.23),
            post: height - 0.5,
            arm: vec![at(0.0, height - 0.5), at(0.08, height - 0.05), at(0.35, height + 0.3), at(0.8, height + 0.42), at(1.12, height + 0.3), at(reach, height + 0.1)],
            head: vec![(at(reach, height + 0.07), Vec3::new(0.24, 0.05, 0.2)), (at(reach, height + 0.15), Vec3::new(0.12, 0.05, 0.1))],
        },
        // A lantern: a roof over four posts round the light, and the plate
        // it stands on.
        1 => LampShape {
            color: IRON,
            post: height - 0.26,
            arm: Vec::new(),
            head: [(at(0.0, height + 0.27), Vec3::new(0.22, 0.04, 0.22)), (at(0.0, height + 0.35), Vec3::new(0.1, 0.05, 0.1)), (at(0.0, height - 0.24), Vec3::new(0.14, 0.02, 0.14))]
                .into_iter()
                .chain([(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].map(|(x, z)| (Vec3::new(x * 0.15, height, z * 0.15), Vec3::new(0.012, 0.23, 0.012))))
                .collect(),
        },
        // A slim arm, straight out and a little up.
        2 => LampShape {
            color: GRAPHITE,
            post: height - 0.1,
            arm: vec![at(0.0, height - 0.12), at(reach - 0.3, height + 0.05)],
            head: vec![(at(reach, height + 0.05), Vec3::new(0.36, 0.03, 0.13))],
        },
        // A mast, its arm bent out over the lanes.
        _ => LampShape {
            color: GALVANISED,
            post: height - 0.8,
            arm: vec![at(0.0, height - 0.8), at(0.3, height - 0.2), at(1.0, height + 0.02), at(reach - 0.3, height + 0.08)],
            head: vec![(at(reach, height + 0.07), Vec3::new(0.42, 0.05, 0.17)), (at(reach - 0.35, height + 0.09), Vec3::new(0.12, 0.07, 0.1))],
        },
    }
}

/// What glows of it at `level`: its lens, or further off a ball around it.
fn build_glow(lamp: &Lamp, foot: Vec3, level: usize, mesh: &mut Mesh) {
    let mut out = Vec::new();
    if level == 0 {
        let half = match lamp.style {
            1 => Vec3::splat(0.12),
            0 => Vec3::new(0.2, 0.02, 0.16),
            _ => Vec3::new(0.3, 0.012, 0.1),
        };
        push_box(&mut out, Pose::new(lens(lamp, foot), stand(lamp, foot).rotation), Vec3::ZERO, half, Vec3::ONE);
    } else {
        // An octahedron, as round as a few pixels can tell. It is all glow: its
        // corners are shared, whichever way their faces look.
        let (centre, radius) = (Pose::at(lens(lamp, foot)), GLOWS[level].1);
        for sides in 0..8 {
            let sign = |bit: usize| if sides >> bit & 1 == 0 { radius } else { -radius };
            for corner in [Vec3::X * sign(0), Vec3::Y * sign(1), Vec3::Z * sign(2)] {
                push_vertex(&mut out, centre.point(corner), Vec3::Y, Vec3::ONE);
            }
        }
    }
    mesh.greybox(if level < NEAR { lamp.style } else { 0 }, &out);
}
