//! The buildings' meshes: walls of whole windows and floors, and roofs with their
//! eaves, chimneys and balconies, drawn with the maps of `facades`.
use crate::facades::{self, Cover, BALCONIES, COLUMNS, ROWS};
use crate::world::Mesh;
use cheet_core::scenery::{normal_of, signed_area, Building, Form, FOOTING};
use cheet_core::terrain::Terrain;
use cheet_renderer::{AssetMesh, AssetVertex, Uploads};
use flight_core::scenery::{covers, Paint, Scene, Use};
use flight_core::terrain::hash;
use glam::{Vec2, Vec3};

/// Windows are fitted to a wall by at most this much less than their width, and a
/// wall lower than this share of a floor has none.
const NARROWEST: f32 = 0.7;
/// How thick a roof is at its eaves, metres, and how high the rim of a flat one is.
const THICK: f32 = 0.2;
const RIM: [f32; 2] = [0.35, 0.3];
/// How far roofs reach over the walls: houses' the most, and then apartment
/// blocks', old towns' and others'.
const EAVES: [f32; 4] = [0.75, 0.65, 0.45, 0.3];
/// How far a balcony stands out, how high its railing is and how thick its floor.
const BALCONY: [f32; 3] = [1.3, 1.0, 0.16];
/// Another building stands against a wall if it covers what is this far off it.
const AGAINST: f32 = 0.4;

const TIMBER: Vec3 = Vec3::new(0.44, 0.32, 0.23);
const SHEET: Vec3 = Vec3::new(0.62, 0.64, 0.65);
const PLINTH: Vec3 = Vec3::new(0.60, 0.59, 0.56);

/// Holds the maps all buildings draw with, uploaded once.
pub(crate) fn pictures(uploads: &Uploads) -> Result<AssetMesh, String> {
    let mut sample = Mesh::default();
    sample.flat(0, [Vec3::ZERO, Vec3::Z, Vec3::X], Vec3::ONE);
    let (vertices, indices, ranges) = sample.flatten();
    Ok(uploads.create_asset_mesh(&vertices, &indices, &ranges, &facades::materials(Some(&facades::maps())))?.untraced())
}

/// Those of the scene's buildings at `places`, without what is smaller than
/// `error` metres, drawn with `pictures`.
pub(crate) fn build(uploads: &Uploads, pictures: &AssetMesh, scene: &Scene, ground: &Terrain, places: impl Iterator<Item = u32>, error: f32) -> Result<Option<AssetMesh>, String> {
    let mut mesh = Mesh::default();
    for i in places {
        let index = i as usize;
        if let Some(building) = simpler(&scene.scenery.buildings[index], error) {
            House::new(scene, ground, index, &building).build(Detail::of(error), &mut mesh);
        }
    }
    // Walls face outward and roofs up, so their backs are left out.
    mesh.build(uploads, &facades::materials(None))?.map(|mesh| mesh.sharing_materials(pictures)).transpose()
}

/// How much of a building is built.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Detail {
    /// Walls and a roof.
    Plain,
    /// With all that stands out: eaves, chimneys and balconies.
    Shaped,
    /// With their undersides and insides, and the rims of flat roofs.
    Whole,
}

impl Detail {
    /// Without what is smaller than `error` metres.
    fn of(error: f32) -> Self {
        match error {
            0.0 => Self::Whole,
            error if error < EAVES[0] => Self::Shaped,
            _ => Self::Plain,
        }
    }
}

/// A building being built.
struct House<'a> {
    paint: &'a Paint,
    form: Form,
    /// Its footprint, each wall to the right of the last as seen from outside.
    ring: Vec<Vec2>,
    /// Whether another building stands against the wall from each corner on.
    joined: Vec<bool>,
    /// What is random about it.
    seed: i32,
}

/// Over the ground, at `y`.
fn over(at: Vec2, y: f32) -> Vec3 {
    Vec3::new(at.x, y, at.y)
}

/// The way out of a wall that runs along `along`.
fn outward(along: Vec2) -> Vec2 {
    Vec2::new(-along.y, along.x)
}

impl<'a> House<'a> {
    fn new(scene: &'a Scene, ground: &Terrain, index: usize, building: &Building) -> Self {
        let mut ring: Vec<Vec2> = building.ring.iter().copied().map(Vec2::from_array).collect();
        if signed_area(&building.ring) > 0.0 {
            ring.reverse();
        }
        let joined = (0..ring.len())
            .map(|i| {
                let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                let beside = ((a + b) * 0.5 + outward((b - a).normalize_or_zero()) * AGAINST).to_array();
                scene.scenery.buildings_near(beside, 0.0).into_iter().map(|other| other as usize).any(|other| {
                    // The lamps' posts are no neighbours.
                    other != index && other < scene.paints.len() && covers(&scene.scenery.buildings[other].ring, beside)
                })
            })
            .collect();
        Self { paint: &scene.paints[index], form: building.form(ground), ring, joined, seed: index as i32 }
    }

    fn lot(&self, n: i32) -> f32 {
        hash(self.seed, n, 1_400)
    }

    fn top(&self, at: Vec2) -> f32 {
        self.form.top(at.to_array())[1]
    }

    fn wall(&self) -> Vec3 {
        Vec3::from_array(self.paint.wall)
    }

    /// Of what its walls are, and its roof.
    fn covers(&self) -> [Cover; 2] {
        let walls = match self.paint.used {
            Use::House => Cover::House,
            Use::Apartment => Cover::Apartment,
            Use::OldTown => Cover::OldTown,
            Use::Office => Cover::Office,
            Use::Hall => Cover::Hall,
            Use::Shed => Cover::Boards,
            Use::Plain => Cover::Plaster,
        };
        let roof = match (self.form.rise > 0.0, self.paint.used) {
            (true, Use::Office | Use::Hall) => Cover::Metal,
            (true, _) => Cover::Tiles,
            (false, _) => Cover::Gravel,
        };
        [walls, roof]
    }

    fn build(&self, detail: Detail, mesh: &mut Mesh) {
        for i in 0..self.ring.len() {
            self.raise(i, detail, mesh);
        }
        if self.form.rise > 0.0 {
            if detail == Detail::Plain {
                return self.roof(&self.ring, 0.0, mesh);
            }
            self.eaves(detail, mesh);
            return self.chimneys(mesh);
        }
        let inner = if detail == Detail::Whole { self.rim(mesh) } else { None };
        let (outline, below) = inner.as_ref().map_or((&self.ring, 0.0), |inner| (inner, RIM[1]));
        self.roof(outline, below, mesh);
        if detail >= Detail::Shaped {
            self.stand(detail, below, mesh);
        }
    }

    /// The roof over `outline`, so far `below` its height.
    fn roof(&self, outline: &[Vec2], below: f32, mesh: &mut Mesh) {
        let outline: Vec<[f32; 2]> = outline.iter().map(|at| at.to_array()).collect();
        for corners in self.form.roof(&outline) {
            self.face(self.covers()[1], &corners.map(|corner| Vec3::from_array(corner) - Vec3::Y * below), Vec3::from_array(self.paint.roof), mesh);
        }
    }

    /// The flat face between `corners`, counter-clockwise, covered by what goes on
    /// over all of the building.
    fn face(&self, cover: Cover, corners: &[Vec3], color: Vec3, mesh: &mut Mesh) {
        let normal = Vec3::from_array(normal_of([corners[0], corners[1], corners[2]].map(|c| c.to_array())));
        let normal = if normal.length() > 1e-4 { normal.normalize() } else { Vec3::from_array(normal_of([corners[0], corners[2], corners[corners.len() - 1]].map(|c| c.to_array()))).normalize_or(Vec3::Y) };
        // Up the face, or on a flat one across the building.
        let across = Vec2::from_array(self.form.across);
        let steep = if normal.y.abs() > 0.999 { over(across, 0.0) } else { Vec3::Y };
        let up = (steep - normal * normal.dot(steep)).normalize();
        let right = up.cross(normal);
        let [wide, high] = cover.size();
        let from = over(self.ring[0], self.form.eave) - right * self.lot(1) * wide;
        self.fan(cover, corners, normal, right, color, |at| [(at - from).dot(right) / wide, -(at - from).dot(up) / high], mesh);
    }

    #[allow(clippy::too_many_arguments)]
    fn fan(&self, cover: Cover, corners: &[Vec3], normal: Vec3, right: Vec3, color: Vec3, uv: impl Fn(Vec3) -> [f32; 2], mesh: &mut Mesh) {
        let corner = |at: Vec3| AssetVertex {
            position: at.to_array(),
            normal: normal.to_array(),
            color: color.to_array(),
            material: 0.0,
            uv: uv(at),
            tangent: right.extend(1.0).to_array(),
        };
        let part = mesh.part(cover as usize);
        for k in 1..corners.len() - 1 {
            part.extend([corners[0], corners[k], corners[k + 1]].map(corner));
        }
    }

    /// The wall from corner `i` to the next.
    fn raise(&self, i: usize, detail: Detail, mesh: &mut Mesh) {
        let (a, b) = (self.ring[i], self.ring[(i + 1) % self.ring.len()]);
        let long = a.distance(b);
        if long < 0.01 {
            return;
        }
        let along = (b - a) / long;
        let (ground, color) = (self.form.ground, self.wall());
        let level = self.top(a).min(self.top(b));
        let [cover, _] = self.covers();
        let plain = if cover == Cover::Boards { cover } else { Cover::Plaster };
        let fitted = cover.cell().filter(|&[wide, high]| !self.joined[i] && long > wide * NARROWEST && level - ground > high * NARROWEST);
        let Some([wide, high]) = fitted else {
            self.face(plain, &[over(a, ground - FOOTING), over(b, ground - FOOTING), over(b, level), over(a, level)], color, mesh);
            self.gable(a, b, level, None, plain, mesh);
            return;
        };
        let (columns, floors) = ((long / wide).round().max(1.0), ((level - ground) / high).round().max(1.0) as usize);
        let first = (hash(self.seed, i as i32, 1_401) * COLUMNS as f32).floor();
        let storey = (level - ground) / floors as f32;
        let normal = over(outward(along), 0.0);
        let mut windows = |from: f32, to: f32, [left, right]: [f32; 2], floors: [usize; 2]| {
            let quad = [(from, floors[0], left), (to, floors[0], right), (to, floors[1], right), (from, floors[1], left)];
            let spots = quad.map(|(at, floor, _)| over(a + along * at, ground + storey * floor as f32));
            // The rows over the ground's again and again.
            let row = if floors[0] == 0 { 0 } else { 1 };
            let uv = |at: Vec3| {
                let share = (Vec2::new(at.x, at.z) - a).dot(along);
                let floor = (at.y - ground) / storey - floors[0] as f32 + row as f32;
                [(left + (share - from) / (to - from) * (right - left)) / COLUMNS as f32, 1.0 - floor / ROWS as f32]
            };
            self.fan(cover, &spots, normal, over(along, 0.0), color, uv, mesh);
        };
        let mut floor = 0;
        while floor < floors {
            let next = (floor + if floor == 0 { ROWS } else { ROWS - 1 }).min(floors);
            windows(0.0, long, [first, first + columns], [floor, next]);
            floor = next;
        }
        // In the gable, if there is room.
        let attic = (detail >= Detail::Shaped && matches!(self.paint.used, Use::House | Use::Apartment | Use::OldTown)).then_some([long / columns, storey]);
        self.gable(a, b, level, attic.map(|size| (cover, size)), if self.boarded() { Cover::Boards } else { plain }, mesh);
        if detail == Detail::Plain {
            return;
        }
        let whole = detail == Detail::Whole;
        if whole {
            self.face(plain, &[over(a, ground - FOOTING), over(b, ground - FOOTING), over(b, ground), over(a, ground)], PLINTH, mesh);
        }
        let step = long / columns;
        match self.paint.used {
            Use::Apartment => {
                for column in 0..columns as usize {
                    if BALCONIES.contains(&((first as usize + column) % COLUMNS)) && column + 2 <= columns as usize {
                        for floor in 1..floors {
                            self.balcony(a + along * step * (column as f32 + 0.1), along, step * 1.8, ground + storey * floor as f32, plain, color.lerp(Vec3::ONE, 0.4), whole, mesh);
                        }
                    }
                }
            }
            // One of timber along the gable's upper floor.
            Use::House if floors > 1 && long > 6.0 && self.lot(3) < 0.55 && self.form.crossing(a.to_array(), b.to_array()).is_some() => {
                self.balcony(a + along * 0.4, along, long - 0.8, ground + storey * (floors - 1) as f32, Cover::Boards, TIMBER * 1.15, whole, mesh);
            }
            _ => {}
        }
    }

    /// Whether its gables are of boards.
    fn boarded(&self) -> bool {
        self.paint.used == Use::House && self.lot(2) < 0.45
    }

    /// The wall from `a` to `b` above `level`, up to the roof, with a window as
    /// `attic` says.
    fn gable(&self, a: Vec2, b: Vec2, level: f32, attic: Option<(Cover, [f32; 2])>, plain: Cover, mesh: &mut Mesh) {
        let color = if plain == Cover::Boards && self.paint.used != Use::Shed { TIMBER } else { self.wall() };
        let ridge = self.form.crossing(a.to_array(), b.to_array()).map(Vec2::from_array);
        let (left, right) = (over(a, level), over(b, level));
        if let (Some((cover, [wide, high])), Some(middle), false) = (attic, ridge, plain == Cover::Boards) {
            let along = (b - a).normalize();
            let (from, to) = (middle - along * wide * 0.5, middle + along * wide * 0.5);
            let room = from.distance(a) + to.distance(b) + wide < a.distance(b) + 0.01;
            if room && self.top(from).min(self.top(to)) > level + high {
                let [low, end] = [over(from, level), over(to, level)];
                let [raised, corner] = [low + Vec3::Y * high, end + Vec3::Y * high];
                self.fan(cover, &[low, end, corner, raised], over(outward(along), 0.0), over(along, 0.0), color, |at| {
                    let share = (Vec2::new(at.x, at.z) - from).dot(along) / wide;
                    [(share + if cover == Cover::Apartment { 3.0 } else { 0.0 }) / COLUMNS as f32, 0.5 - (at.y - level) / high / ROWS as f32]
                }, mesh);
                self.face(plain, &[left, low, raised, over(from, self.top(from)), over(a, self.top(a))], color, mesh);
                self.face(plain, &[raised, corner, over(to, self.top(to)), over(middle, self.top(middle)), over(from, self.top(from))], color, mesh);
                self.face(plain, &[right, over(b, self.top(b)), over(to, self.top(to)), corner, end], color, mesh);
                return;
            }
        }
        let mut corners = vec![left, right];
        corners.extend((self.top(b) > level + 0.01).then(|| over(b, self.top(b))));
        corners.extend(ridge.map(|at| over(at, self.top(at))));
        corners.extend((self.top(a) > level + 0.01).then(|| over(a, self.top(a))));
        if corners.len() > 2 {
            self.face(plain, &corners, color, mesh);
        }
    }

    /// A balcony from `from` on, its floor at `y`; if not `whole`, what is seen of
    /// it from afar.
    #[allow(clippy::too_many_arguments)]
    fn balcony(&self, from: Vec2, along: Vec2, long: f32, y: f32, cover: Cover, color: Vec3, whole: bool, mesh: &mut Mesh) {
        let [deep, railing, slab] = BALCONY;
        let out = outward(along) * deep;
        let [a, b, c, d] = [from, from + along * long, from + along * long + out, from + out];
        let mut side = |a: Vec2, b: Vec2, low: f32| self.face(cover, &[over(a, y + low), over(b, y + low), over(b, y + railing), over(a, y + railing)], color, mesh);
        // Its outside, then its inside.
        for (a, b) in [(a, d), (d, c), (c, b)] {
            side(a, b, -slab);
            if whole {
                side(b, a, 0.0);
            }
        }
        self.face(Cover::Plaster, &[over(a, y), over(d, y), over(c, y), over(b, y)], PLINTH, mesh);
        if whole {
            self.face(Cover::Plaster, &[over(a, y - slab), over(b, y - slab), over(c, y - slab), over(d, y - slab)], PLINTH * 1.3, mesh);
        }
    }

    /// Its outline, each wall moved outward by as much as `by` says of it.
    fn outset(&self, by: impl Fn(usize) -> f32) -> Vec<Vec2> {
        let n = self.ring.len();
        let way = |i: usize| outward((self.ring[(i + 1) % n] - self.ring[i]).normalize_or_zero());
        (0..n)
            .map(|i| {
                let (before, after) = ((i + n - 1) % n, i);
                let ([p, q], [s, t]) = ([way(before), way(after)], [by(before), by(after)]);
                let turn = p.perp_dot(q);
                let most = if s.abs() > t.abs() { s } else { t };
                // Where the two moved walls meet; those almost in line, at their ends.
                let shift = if turn.abs() < 0.2 { (p + q).normalize_or_zero() * most } else { Vec2::new(s * q.y - t * p.y, t * p.x - s * q.x) / turn };
                self.ring[i] + shift.clamp_length_max(2.0 * most.abs())
            })
            .collect()
    }

    /// The pitched roof, reaching over the walls but for those another building
    /// stands against.
    fn eaves(&self, detail: Detail, mesh: &mut Mesh) {
        let [house, block, old, other] = EAVES;
        let (reach, cover, color) = match self.paint.used {
            Use::House | Use::Shed => (house, Cover::Boards, TIMBER),
            Use::Apartment => (block, Cover::Plaster, Vec3::splat(0.8)),
            Use::OldTown => (old, Cover::Plaster, Vec3::splat(0.78)),
            Use::Office | Use::Hall | Use::Plain => (other, Cover::Metal, SHEET),
        };
        let outline = self.outset(|i| if self.joined[i] { 0.0 } else { reach });
        self.roof(&outline, 0.0, mesh);
        if detail < Detail::Whole {
            return;
        }
        let n = self.ring.len();
        for i in (0..n).filter(|&i| !self.joined[i]) {
            let j = (i + 1) % n;
            let ends = |ring: &[Vec2]| {
                let (a, b) = (ring[i], ring[j]);
                let ridge = self.form.crossing(a.to_array(), b.to_array()).map(Vec2::from_array);
                [Some(a), ridge, Some(b)]
            };
            let (outer, inner) = (ends(&outline), ends(&self.ring));
            let pieces: &[[usize; 2]] = if outer[1].is_some() && inner[1].is_some() { &[[0, 1], [1, 2]] } else { &[[0, 2]] };
            for piece in pieces {
                let [a, b] = piece.map(|k| outer[k].expect("a piece has its ends"));
                let [c, d] = piece.map(|k| inner[k].expect("a piece has its ends"));
                let under = |at: Vec2| over(at, self.top(at) - THICK);
                self.face(cover, &[under(a), under(b), over(b, self.top(b)), over(a, self.top(a))], color, mesh);
                self.face(cover, &[under(c), under(d), under(b), under(a)], color, mesh);
            }
        }
    }

    /// The rim of sheet metal around a flat roof, if there is room for one, and the
    /// outline inside it.
    fn rim(&self, mesh: &mut Mesh) -> Option<Vec<Vec2>> {
        let [wide, deep] = RIM;
        let n = self.ring.len();
        let inner = self.outset(|_| -wide);
        // Every wall of it still runs the way it did.
        let room = (0..n).all(|i| (inner[(i + 1) % n] - inner[i]).dot(self.ring[(i + 1) % n] - self.ring[i]) > 0.0);
        if !room || self.form.eave - self.form.ground < 2.5 {
            return None;
        }
        let outer = self.outset(|i| if self.joined[i] { 0.0 } else { 0.06 });
        let y = self.form.eave;
        for i in 0..n {
            let j = (i + 1) % n;
            self.face(Cover::Metal, &[over(outer[i], y - THICK), over(outer[j], y - THICK), over(outer[j], y), over(outer[i], y)], SHEET, mesh);
            self.face(Cover::Metal, &[over(outer[i], y), over(outer[j], y), over(inner[j], y), over(inner[i], y)], SHEET, mesh);
            self.face(Cover::Plaster, &[over(inner[j], y - deep), over(inner[i], y - deep), over(inner[i], y), over(inner[j], y)], SHEET, mesh);
        }
        Some(inner)
    }

    /// What stands on a flat roof that lies `below` its rim: the lift's head, and
    /// air to the shafts.
    fn stand(&self, detail: Detail, below: f32, mesh: &mut Mesh) {
        let y = self.form.eave;
        let area = signed_area(&self.ring.iter().map(|at| at.to_array()).collect::<Vec<_>>()).abs() * 0.5;
        if area > 180.0 && y - self.form.ground > 7.0 {
            self.boxed(0.35, 0.0, [1.7, 1.4], [y - below, y + 1.9], self.wall(), mesh);
        }
        for k in 0..if detail == Detail::Whole { ((area / 160.0) as i32).min(8) } else { 0 } {
            self.boxed(self.lot(20 + k), self.lot(40 + k) * 1.4 - 0.7, [0.45; 2], [y - below, y + 0.5], SHEET, mesh);
        }
    }

    fn chimneys(&self, mesh: &mut Mesh) {
        if !matches!(self.paint.used, Use::House | Use::Apartment | Use::OldTown) || self.form.rise < 0.8 {
            return;
        }
        let count = match self.paint.used {
            Use::House => 1,
            _ => 3,
        };
        for k in 0..count {
            let off = (self.lot(10 + k) - 0.5) * 0.5;
            let y = self.form.eave + self.form.rise * (1.0 - off.abs());
            self.boxed((k as f32 + 0.25 + 0.5 * self.lot(13 + k)) / count as f32, off, [0.4, 0.3], [y - 0.8, self.form.eave + self.form.rise + 0.7], self.wall() * 0.93, mesh);
        }
    }

    /// A box upright on the roof, a share of the building along the ridge and
    /// `off` it, as a share of the way to the eaves; none where it would stand
    /// over the edge.
    fn boxed(&self, share: f32, off: f32, half: [f32; 2], [low, high]: [f32; 2], color: Vec3, mesh: &mut Mesh) {
        let across = Vec2::from_array(self.form.across);
        let along = Vec2::new(across.y, -across.x);
        let (from, to) = self.ring.iter().map(|at| at.dot(along)).fold((f32::INFINITY, f32::NEG_INFINITY), |m, v| (m.0.min(v), m.1.max(v)));
        let middle = along * (from + (to - from) * share) + across * (self.form.middle + off * self.form.half);
        let corner = |x: f32, z: f32| middle + along * x * half[0] + across * z * half[1];
        let corners = [corner(-1.0, 1.0), corner(1.0, 1.0), corner(1.0, -1.0), corner(-1.0, -1.0)];
        let ring: Vec<[f32; 2]> = self.ring.iter().map(|at| at.to_array()).collect();
        let clear = |x: f32, z: f32| covers(&ring, (middle + along * x * (half[0] + 0.5) + across * z * (half[1] + 0.5)).to_array());
        if ![(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].into_iter().all(|(x, z)| clear(x, z)) {
            return;
        }
        for i in 0..4 {
            let (a, b) = (corners[i], corners[(i + 1) % 4]);
            self.face(Cover::Plaster, &[over(a, low), over(b, low), over(b, high), over(a, high)], color, mesh);
        }
        self.face(Cover::Metal, &corners.map(|at| over(at, high)), SHEET * 0.75, mesh);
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

