//! The streets of `flight_core::streets` as meshes: ribbons over the ground and
//! on bridges, kerbs, barriers and marker posts beside them, and the lamps.
//!
//! From afar they lie on the ground as plain ribbons; the nearer two levels of
//! detail have what stands on and beside them. At night every lamp glows, and
//! the near ones light what is under them. Which level a tile of the world
//! has goes by its size: see `tiles`.
use crate::geometry::{push_box, push_cylinder, push_vertex, Pose};
use crate::junctions;
use crate::surfaces;
use crate::surfaces::{period, picture, reach, square, SIZE};
use crate::land::Plot;
use crate::world::Mesh;
use cheet_core::terrain::Terrain;
use cheet_renderer::{AssetMesh, AssetVertex, Light, Material, TextureData, Uploads, Vertex};
use flight_core::streets::{Kind, Lamp, Network, Street, DECK, LAMP_STYLES, POST, RAISED, VARIANTS};
use glam::{Mat3, Quat, Vec2, Vec3};
use std::f32::consts::PI;

/// How long a piece of street goes to one tile, metres.
pub(crate) const PIECE: f32 = 96.0;
/// How far over the ground they lie, and how much further each type does than
/// the one before, which where they cross stays under it.
const LIFT: f32 = 0.08;
const STACKED: f32 = 0.015;
/// How far a pavement stands over its street, and a street's middle over its
/// sides, for the rain to run off.
pub(crate) const KERB: f32 = 0.12;
pub(crate) const CROWN: f32 = 0.04;
/// How far over its street a verge's outer edge lies.
pub(crate) const VERGE: f32 = -0.05;
/// The sides reach this far out, down onto the ground. A raised street's reach
/// out further by a share of how high it stands, and are walls from `WALLED`
/// metres on, which stand so deep in it.
pub(crate) const BANK: [f32; 2] = [0.6, 0.6];
const SPREAD: f32 = 0.2;
const WALLED: f32 = 1.0;
/// How far over the ground a side ends, unseen but clear of it, metres.
const HEM: f32 = 0.02;

/// A level of detail of the streets.
pub(crate) struct Level {
    /// The longest stretch it draws straight, and how far that may stray from
    /// the ground, metres.
    longest: f32,
    strays: f32,
    /// How far it is sunk, metres, and drawn before what lies as deep all the
    /// same: see the renderer's depth ranks. Where tiles of two levels meet the
    /// further lies out of sight under the nearer, and from afar it shows
    /// through the ground.
    pub(crate) sunk: f32,
    pub(crate) rank: f32,
    /// How much further before it each type of street is than the one before.
    pub(crate) stacked: f32,
}

pub(crate) const LEVELS: [Level; 3] = [
    Level { longest: 10.0, strays: 0.02, sunk: 0.0, rank: 0.4, stacked: 0.1 },
    Level { longest: 32.0, strays: 0.05, sunk: 0.03, rank: 0.2, stacked: 0.1 },
    // Past here a street is a pixel wide or two, lost in the haze.
    Level { longest: PIECE, strays: 0.3, sunk: 0.35, rank: 15.0, stacked: 0.0 },
];
/// The levels with what stands on and beside the streets.
const NEAR: usize = 2;
/// The level on tiles of `size`: none past where a street shows.
pub(crate) fn level(size: usize) -> Option<usize> {
    [0, 1, 2, 2].get(size).copied()
}
const SHORTEST: f32 = 1.0;

/// The lamps' glow by night on tiles of each size: its radius, so a lamp stays
/// wider than a pixel. The nearest is the lens itself. The same light comes
/// from each. Past the first two, which stand among near streets, all the lamps
/// glow alike.
pub(crate) const GLOWS: [f32; 5] = [0.0, 0.25, 1.2, 3.6, 7.2];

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
/// The materials, after the pictures of every type of street.
pub(crate) const PLAIN: usize = Kind::ALL.len() * VARIANTS;
const STEEL: usize = PLAIN + 1;
/// Junctions: see `surfaces::square`.
pub(crate) const GROUNDS: usize = STEEL + 1;
/// The pictures of every type of street again, cut out where they crumble.
pub(crate) const EDGES: usize = GROUNDS + surfaces::SQUARES;

pub(crate) const PAINT: Vec3 = Vec3::new(0.84, 0.84, 0.81);
const CONCRETE: Vec3 = Vec3::new(0.62, 0.61, 0.58);
const GALVANISED: Vec3 = Vec3::new(0.62, 0.64, 0.66);
const IRON: Vec3 = Vec3::new(0.10, 0.12, 0.11);
const GRAPHITE: Vec3 = Vec3::new(0.24, 0.25, 0.27);

/// How many pictures all streets draw with: of every type of street, then of
/// junctions.
pub(crate) const PICTURES: usize = PLAIN + surfaces::SQUARES;

pub(crate) fn picture_of(i: usize) -> Vec<u8> {
    if i < PLAIN { picture(Kind::ALL[i / VARIANTS], i % VARIANTS) } else { square(i - PLAIN) }
}

/// Holds all of them, uploaded once.
pub(crate) fn pictures(uploads: &Uploads, pictures: &[Vec<u8>]) -> Result<AssetMesh, String> {
    let mut sample = Mesh::default();
    sample.flat(PLAIN, [Vec3::ZERO, Vec3::Z, Vec3::X], PAINT);
    let (vertices, indices, ranges) = sample.flatten();
    Ok(uploads.create_asset_mesh(&vertices, &indices, &ranges, &materials(Some(pictures)))?.untraced())
}

/// The streets and lamps of `plots` at `level`, for `pictures` to be
/// shared with.
pub(crate) fn build(uploads: &Uploads, network: &Network, ground: &Terrain, plots: &[&Plot], level: usize) -> Result<Option<AssetMesh>, String> {
    let mut mesh = Mesh::default();
    for &(index, from, to) in plots.iter().flat_map(|plot| &plot.pieces) {
        if level >= NEAR {
            // From afar they are whole: a junction is a few pixels.
            Stretch::new(network, ground, (index, from, to)).lay(level, &mut mesh);
            continue;
        }
        for [from, to] in network.streets[index].paved(from, to) {
            let stretch = Stretch::new(network, ground, (index, from, to));
            stretch.lay(level, &mut mesh);
            stretch.furnish(level, &mut mesh);
            stretch.abut(&mut mesh);
            if level == 0 {
                stretch.mark_ends(&mut mesh);
            }
        }
    }
    if level < NEAR {
        for &junction in plots.iter().flat_map(|plot| &plot.junctions) {
            junctions::pave(network, ground, &network.junctions[junction], level, &mut mesh);
        }
        for lamp in plots.iter().flat_map(|plot| &plot.lamps) {
            build_lamp(lamp, foot(lamp), level, &mut mesh);
        }
    }
    mesh.build(uploads, &materials(None))
}

/// How the lamps of `plots` glow on a tile of `size`.
pub(crate) fn glow(uploads: &Uploads, plots: &[&Plot], size: usize) -> Result<Option<AssetMesh>, String> {
    if size >= GLOWS.len() {
        return Ok(None);
    }
    let mut mesh = Mesh::default();
    for lamp in plots.iter().flat_map(|plot| &plot.lamps) {
        build_glow(lamp, foot(lamp), size, &mut mesh);
    }
    mesh.build(uploads, &glowing(size))
}

/// The light `lamp` casts.
pub(crate) fn light(lamp: &Lamp) -> Light {
    let (color, intensity, radius) = LIGHTS[lamp.style];
    Light {
        // Under the housing, which would shade the street.
        position: (lens(lamp, foot(lamp)) - Vec3::Y * 0.12).to_array(),
        color,
        intensity,
        radius,
        source_radius: 0.15,
        shadow_clearance: 0.3,
        bounce: false,
    }
}

fn foot(lamp: &Lamp) -> Vec3 {
    let [x, z] = lamp.at;
    Vec3::new(x, lamp.foot, z)
}

/// What is driven on, as `picture` has it.
fn paved(picture: Option<&Vec<u8>>) -> Material<'_> {
    let picture = picture.map(|pixels| TextureData { width: SIZE[0] as u32, height: SIZE[1] as u32, pixels });
    Material { double_sided: false, casts_shadow: false, textures: [picture, None, None, None, None], ..Default::default() }
}

/// Every type of street in each of its looks, then what stands beside them,
/// junctions, and the streets' edges.
fn materials(pictures: Option<&[Vec<u8>]>) -> Vec<Material<'_>> {
    // Fresh asphalt shines a little; gravel and grass do not.
    const ASPHALT: [f32; VARIANTS] = [0.78, 0.9, 0.86];
    let roughness = |i: usize| if i / VARIANTS == Kind::Track as usize { 0.97 } else { ASPHALT[i % VARIANTS] };
    let street = |i: usize, alpha_cutoff: f32| Material { roughness: roughness(i), alpha_cutoff, ..paved(pictures.map(|p| &p[i])) };
    let mut materials: Vec<Material> = (0..PLAIN).map(|i| street(i, 0.0)).collect();
    // The greybox builders' winding is not to be trusted: both sides draw.
    materials.push(Material { roughness: 0.8, ..Default::default() });
    materials.push(Material { roughness: 0.45, metallic: 0.6, ..Default::default() });
    materials.extend((0..surfaces::SQUARES).map(|look| Material { roughness: ASPHALT.get(look).copied().unwrap_or(0.97), ..paved(pictures.map(|p| &p[PLAIN + look])) }));
    materials.extend((0..PLAIN).map(|i| street(i, 0.5)));
    materials
}

/// The lamps' glow at `level`, per style: as bright as what it lights says a
/// source of that size is.
fn glowing(level: usize) -> Vec<Material<'static>> {
    let styles: Vec<([f32; 3], f32)> = if level < NEAR { LIGHTS.iter().map(|light| (light.0, light.1)).collect() } else { vec![AFAR] };
    styles
        .into_iter()
        .map(|(color, intensity)| {
            let radius = GLOWS[level];
            let area = if level == 0 { 0.1 } else { 2.0 * radius * radius };
            Material { emissive: color.map(|v| v * intensity * PI / area), base_color: [0.0, 0.0, 0.0, 1.0], casts_shadow: false, ..Default::default() }
        })
        .collect()
}

/// A place across a street: how far right of its middle, how far over its
/// surface, and whether it belongs to what is driven on, or is the foot of its
/// bank, on the ground, or of its wall, in it or at the bottom of a bridge's deck.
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
        (0, _) => vec![rib(carriage, 0.0), rib(half, VERGE)],
        _ => vec![rib(half, 0.0)],
    };
    let side: Vec<Rib> = side.into_iter().chain([Rib { foot: true, ..rib(half + BANK[0], 0.0) }]).collect();
    let left = side.iter().rev().map(|r| Rib { x: -r.x, ..*r });
    // From afar nobody sees that its middle is higher.
    let middle = (level < NEAR).then(|| rib(0.0, CROWN));
    left.chain(middle).chain(side.iter().copied()).collect()
}

/// Where a street's pictures hold what is `x` right of its middle, 0 to 1: they
/// are as wide as its type usually is, and only what is driven on stretches.
pub(crate) fn across(street: &Street, x: f32) -> f32 {
    let (kind, off) = (street.kind, x.abs());
    let usual = if off <= street.carriage { off / street.carriage * kind.carriage() } else { kind.carriage() + off - street.carriage };
    ((usual / reach(kind)).min(0.995).copysign(x) + 1.0) * 0.5
}

/// A side's corners as those of a wall.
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
        Vec3::new(px, self.street.height(s) + LIFT + stacked + lift, pz)
    }

    /// Where `rib` is, whose foot is that of a wall or a bank.
    pub(crate) fn place(&self, s: f32, rib: Rib, walled: bool) -> Vec3 {
        if !rib.foot {
            return self.over(s, rib.x, rib.lift);
        }
        if self.street.bridge {
            return self.over(s, rib.x, -DECK);
        }
        self.footing(s, rib, walled)
    }

    /// Where the bank of a street ends, or its wall or the one a bridge ends at
    /// stands.
    pub(crate) fn footing(&self, s: f32, rib: Rib, walled: bool) -> Vec3 {
        // Out by a share of how high it is, then onto or into the ground.
        let edge = self.over(s, rib.x, 0.0);
        let raised = (edge.y - self.shaped([edge.x, edge.z])).max(0.0);
        let [x, z] = self.street.beside(s, rib.x + (SPREAD * raised).copysign(rib.x));
        Vec3::new(x, self.shaped([x, z]).min(edge.y) + if walled { -BANK[1] } else { HEM }, z)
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

    /// Whether its pavement or verge on that side (-1 left, 1 right) reaches
    /// onto what is driven on of another street, where nothing may stand in the
    /// way.
    fn open(&self, s: f32, side: f32) -> bool {
        self.clearance(s, side * (self.street.half() - 0.2)) < 0.0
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
        let material = kind as usize * VARIANTS + self.street.variant;
        let (mut paving, mut edges, mut walls) = (Vec::new(), Vec::new(), Vec::new());
        let length = period(kind);
        // From the start of a picture, so the numbers stay small.
        let first = (self.from / length).floor() * length;
        let vertex = |s: f32, rib: Rib, walled: bool, normal: Vec3| {
            let right = self.way(s, 0.0).cross(Vec3::Y).normalize();
            AssetVertex {
                position: (self.place(s, rib, walled) - Vec3::Y * detail.sunk).to_array(),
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
            let walled = self.walled(middle);
            // Pavements and verges leave the mouths of other streets open.
            let open = [-1.0, 1.0].map(|side| level == 0 && self.open(middle, side));
            // A bridge has an underside too, from its right to its left.
            let under = self.street.bridge.then(|| [ribs[ribs.len() - 1], ribs[0]]);
            for [a, b] in ribs.windows(2).map(|pair| [pair[0], pair[1]]).chain(under) {
                let side = usize::from(a.x + b.x > 0.0);
                if !(a.driven && b.driven || a.foot && b.foot) && open[side] {
                    continue;
                }
                // Nor a bank lower than a wall.
                if level == NEAR && a.foot != b.foot && !walled {
                    continue;
                }
                let side = (a.foot || b.foot) && !(a.foot && b.foot);
                let normal = |s: f32| {
                    // A bank is lit as the ground it runs out into.
                    let across = if side && !walled { self.over(s, b.x, 0.0) - self.over(s, a.x, 0.0) } else { self.place(s, b, walled) - self.place(s, a, walled) };
                    across.cross(self.way(s, (a.x + b.x) * 0.5)).normalize()
                };
                let (near, far) = (normal(from), normal(to));
                let [a0, b0, a1, b1] = [vertex(from, a, walled, near), vertex(from, b, walled, near), vertex(to, a, walled, far), vertex(to, b, walled, far)];
                let corners = [a0, b0, b1, a0, b1, a1];
                if (a.foot || b.foot) && walled {
                    walls.extend(in_concrete(corners));
                } else if a.driven && b.driven && kind != Kind::Track || walled {
                    paving.extend(corners);
                } else {
                    edges.extend(corners);
                }
            }
        }
        mesh.part(material).extend(paving);
        mesh.part(EDGES + material).extend(edges);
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
                [self.over(s, side * half, 0.0), self.footing(s, foot, true)]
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
        let solid = fast && self.street.variant == 2;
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
        let (centre, radius) = (Pose::at(lens(lamp, foot)), GLOWS[level]);
        for sides in 0..8 {
            let sign = |bit: usize| if sides >> bit & 1 == 0 { radius } else { -radius };
            for corner in [Vec3::X * sign(0), Vec3::Y * sign(1), Vec3::Z * sign(2)] {
                push_vertex(&mut out, centre.point(corner), Vec3::Y, Vec3::ONE);
            }
        }
    }
    mesh.greybox(if level < NEAR { lamp.style } else { 0 }, &out);
}
