//! The junctions of `flight_core::streets` as meshes: a surface in the middle,
//! and around it, from each street to the next, a kerb or verge that rounds the
//! corner.
use crate::streets::{across, in_concrete, on_grass, Rib, Stretch, BANK, CROWN, GROUNDS, KERB, LEVELS, PAINT, PLAIN};
use crate::surfaces::{period, GRASSED, GRAVELLED, SQUARE, VARIANTS};
use crate::world::Mesh;
use cheet_core::terrain::Terrain;
use cheet_renderer::AssetVertex;
use flight_core::streets::{Arm, Junction, Kind, Network};
use glam::{Vec2, Vec3, Vec3Swizzles};
use std::f32::consts::{PI, TAU};

/// How long the surface's triangles are at most, metres, to keep to the ground.
const LONGEST: f32 = 8.0;

/// An arm where its street starts.
struct End<'a> {
    arm: Arm,
    stretch: Stretch<'a>,
    /// The way back to the middle.
    inward: Vec2,
}

impl<'a> End<'a> {
    fn new(network: &'a Network, ground: &'a Terrain, arm: Arm) -> Self {
        let stretch = Stretch::new(network, ground, (arm.street, arm.from, arm.from));
        let inward = Vec2::from_array(stretch.street.at(arm.from).1) * -arm.out;
        Self { arm, stretch, inward }
    }

    fn kind(&self) -> Kind {
        self.stretch.street.kind
    }

    /// Its edge at `level`, on the right (1) or left (-1) as one leaves: where
    /// what is driven on ends, the kerb's top, the outer edge and the foot of
    /// the bank.
    fn edge(&self, side: f32, level: usize) -> [Vec3; 4] {
        let street = self.stretch.street;
        let (kerb, outer) = match (level, street.kind) {
            (0, Kind::Village) => (KERB, KERB),
            (0, _) => (0.0, -0.03),
            _ => (0.0, 0.0),
        };
        [(street.carriage, 0.0), (street.carriage + 0.02, kerb), (street.half(), outer), (street.half() + BANK[0], 0.0)]
            .map(|(x, lift)| Rib { x: x * side * self.arm.out, lift, driven: false, foot: x > street.half() })
            // Down to the ground where a bridge starts, too.
            .map(|rib| if rib.foot { self.stretch.footing(self.arm.from, rib) } else { self.stretch.place(self.arm.from, rib) })
    }
}

/// The surface's middle.
pub(crate) fn middle(network: &Network, ground: &Terrain, junction: &Junction) -> Vec3 {
    let arm = junction.arms.iter().max_by_key(|arm| network.streets[arm.street].kind).expect("streets meet at a junction");
    Stretch::new(network, ground, (arm.street, arm.node, arm.node)).over(arm.node, 0.0, CROWN)
}

/// Clockwise from `a` to `b`, as seen from above, it is positive.
fn turn(a: Vec2, b: Vec2) -> f32 {
    a.perp_dot(b)
}

/// The point a rounded corner bends toward, between edges that end at `a` and
/// `b` and would go on `along` each: where they meet, or halfway for want of
/// that within `reach`.
fn corner([a, b]: [Vec2; 2], along: [Vec2; 2], reach: f32) -> Vec2 {
    let across = turn(along[0], along[1]);
    let [u, v] = [turn(b - a, along[1]) / across, turn(b - a, along[0]) / across];
    if across.abs() > 0.05 && (0.0..reach).contains(&u) && (0.0..reach).contains(&v) { a + along[0] * u } else { (a + b) * 0.5 }
}

/// Lays `junction` at `level`, one of the near ones.
pub(crate) fn pave(network: &Network, ground: &Terrain, junction: &Junction, level: usize, mesh: &mut Mesh) {
    let ends: Vec<End> = junction.arms.iter().map(|&arm| End::new(network, ground, arm)).collect();
    let main = ends.iter().max_by_key(|end| end.kind()).expect("streets meet at a junction");
    let detail = &LEVELS[level];
    let rank = 1.0 + detail.rank + detail.stacked * main.kind() as usize as f32;
    let vertex = |at: Vec3, normal: Vec3, uv: [f32; 2], right: Vec3| AssetVertex {
        position: (at - Vec3::Y * detail.sunk).to_array(),
        normal: normal.to_array(),
        color: [1.0; 3],
        material: 0.0,
        uv,
        tangent: right.extend(rank).to_array(),
    };
    // Between places on it, it goes straight where streets are graded, else by
    // the ground.
    let base = |at: Vec2| if main.stretch.street.graded { 0.0 } else { ground.height(at.x, at.y) };
    let between = |at: Vec2, a: Vec3, b: Vec3, share: f32| {
        let over = |p: Vec3| p.y - base(p.xz());
        Vec3::new(at.x, base(at) + over(a) + (over(b) - over(a)) * share, at.y)
    };
    let middle = middle(network, ground, junction);
    let steps = [6, 2][level];

    let mut rim = Vec::new();
    for (i, a) in ends.iter().enumerate() {
        let b = &ends[(i + 1) % ends.len()];
        let (left, right) = (a.edge(-1.0, level), a.edge(1.0, level));
        rim.extend([left[0], a.stretch.over(a.arm.from, 0.0, CROWN), right[0]]);
        let next = b.edge(-1.0, level);
        let clockwise = (b.inward.to_angle() - a.inward.to_angle()).rem_euclid(TAU);
        // Too short to come clear of each other: they overlap.
        if clockwise < PI && turn(right[0].xz() - middle.xz(), next[0].xz() - middle.xz()) <= 0.0 {
            continue;
        }
        let reach = 3.0 * ((a.arm.from - a.arm.node).abs() + (b.arm.from - b.arm.node).abs());
        // Each line of the edge, from the one street to the next.
        let lines: [Vec<Vec3>; 4] = std::array::from_fn(|line| {
            let (from, to) = (right[line], next[line]);
            let bend = corner([from.xz(), to.xz()], [a.inward, b.inward], reach);
            let bent = (1..steps).map(|step| {
                let t = step as f32 / steps as f32;
                between(from.xz().lerp(bend, t).lerp(bend.lerp(to.xz(), t), t), from, to, t)
            });
            [from].into_iter().chain(bent).chain([to]).collect()
        });
        rim.extend(&lines[0][1..steps]);

        // Paved as the greater of the two is.
        let end = if b.kind() > a.kind() { b } else { a };
        let street = end.stretch.street;
        let across = [street.carriage, street.carriage + 0.02, street.half(), street.half() + BANK[0]].map(|x| across(street, x));
        let (mut paving, mut banks, mut walls) = (Vec::new(), Vec::new(), Vec::new());
        let walled = [a, b].into_iter().any(|end| end.stretch.walled(end.arm.from));
        let mut along = 0.0;
        for step in 0..steps {
            let on = along + lines[2][step].distance(lines[2][step + 1]) / period(end.kind());
            for line in 0..3 {
                let [a, b, c, d] = [lines[line][step], lines[line][step + 1], lines[line + 1][step + 1], lines[line + 1][step]];
                let normal = (c - a).cross(d - b).normalize_or(Vec3::Y);
                let right = (d - a).normalize_or(Vec3::X);
                let [a, b, c, d] = [(a, line, along), (b, line, on), (c, line + 1, on), (d, line + 1, along)].map(|(at, line, v)| vertex(at, normal, [across[line], v], right));
                let corners = [a, b, c, a, c, d];
                if line < 2 {
                    paving.extend(corners);
                } else if walled {
                    walls.extend(in_concrete(corners));
                } else {
                    banks.extend(on_grass(corners));
                }
            }
            along = on;
        }
        mesh.part(end.kind() as usize * VARIANTS + end.stretch.variant()).extend(paving);
        mesh.part(GROUNDS + GRASSED).extend(banks);
        mesh.part(PLAIN).extend(walls);
    }

    // The surface, in rings around the middle.
    let look = if main.kind() == Kind::Track { GRAVELLED } else { main.stretch.variant() };
    let furthest = rim.iter().map(|at| at.distance(middle)).fold(0.0, f32::max);
    let rings = (furthest / LONGEST).ceil().max(1.0) as usize;
    let sides: Vec<[Vec3; 2]> = (0..rim.len()).map(|i| [rim[i], rim[(i + 1) % rim.len()]]).filter(|[a, b]| turn(a.xz() - middle.xz(), b.xz() - middle.xz()) > 0.0).collect();
    let normal = sides.iter().map(|&[a, b]| (b - middle).cross(a - middle)).sum::<Vec3>().normalize_or(Vec3::Y);
    let part = mesh.part(GROUNDS + look);
    let place = |rim: Vec3, ring: usize| {
        let share = ring as f32 / rings as f32;
        let at = if ring == rings { rim } else { between(middle.xz().lerp(rim.xz(), share), middle, rim, share) };
        let from = (at - middle) / SQUARE;
        vertex(at, normal, [from.x + 0.5, from.z], Vec3::X)
    };
    for [from, to] in sides {
        for ring in 0..rings {
            let [a, b, c, d] = [place(from, ring), place(to, ring), place(to, ring + 1), place(from, ring + 1)];
            part.extend([a, c, d]);
            if ring > 0 {
                part.extend([a, b, c]);
            }
        }
    }

    // White bars where a street gives way to a greater one, across the lane
    // that comes in.
    if level > 0 || ends.len() < 3 {
        return;
    }
    for end in ends.iter().filter(|end| matches!(end.kind(), Kind::Lane | Kind::Country | Kind::Village) && end.kind() < main.kind()) {
        let ordered = |a: f32, b: f32| [a.min(b), a.max(b)];
        let out = end.arm.out;
        let lane = ordered(-0.15 * out, (0.25 - end.stretch.street.carriage) * out);
        let [near, far] = ordered(end.arm.from + 0.3 * out, end.arm.from + 0.7 * out).map(|s| lane.map(|x| end.stretch.over(s, x, CROWN + 0.02)));
        mesh.quad(PLAIN, [near[0], near[1], far[1], far[0]], PAINT);
    }
}
