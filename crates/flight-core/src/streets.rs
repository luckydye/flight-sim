//! Streets, and the lamps along them.
//!
//! They follow the centre lines OpenStreetMap has of them (streets.bin, by
//! tools/fetch_terrain.py), as evenly as streets are built: the ground beside
//! them is cut away or filled up. It knows nothing of embankments, so a bridge
//! is raised over what it crosses here, and the streets that lead to it climb
//! to meet it. What is built of all this is `flight_cockpit::streets`'s; the
//! lamps' posts stand among the scenery's buildings, to be collided with.
use crate::terrain::{hash, smoothstep};
use crate::water::Water;
use cheet_core::terrain::Terrain;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::f32::consts::TAU;

/// The types of street, the lesser first: where two cross, the later one's
/// surface runs on and the other's ends at it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// Two ruts, or two strips of concrete, into the fields.
    Track,
    /// A village's side street, one car wide and a bit.
    Lane,
    /// Two lanes between verges.
    Country,
    /// Two lanes between kerbs and pavements.
    Village,
    /// Two lanes and a shoulder each way, either side of a barrier.
    Highway,
    /// A motorway's two lanes one way, its shoulder on the right.
    Motorway,
}

impl Kind {
    pub const ALL: [Kind; 6] = [Kind::Track, Kind::Lane, Kind::Country, Kind::Village, Kind::Highway, Kind::Motorway];

    /// How far what is driven on reaches either side of the middle, metres,
    /// where nothing says how wide it is.
    pub fn carriage(self) -> f32 {
        [1.6, 2.5, 3.3, 3.0, 10.5, 5.1][self as usize]
    }

    /// The same of all of the street, with its verges or pavements.
    pub fn half(self) -> f32 {
        [2.2, 3.2, 4.3, 4.65, 11.5, 6.0][self as usize]
    }
}

/// How many ways each type of street looks. Those of all types that share a
/// number go together.
pub const VARIANTS: usize = 3;

/// A street along `points`, x and z.
pub struct Street {
    pub kind: Kind,
    /// What its lamps are drawn by lot from: a village's or a district's
    /// streets share one.
    pub look: i32,
    /// Which of its type's looks it has.
    pub variant: usize,
    /// Whether lamps stand along it.
    pub lit: bool,
    pub bridge: bool,
    /// Whether a bridge's start and its end are on the ground, not in the air
    /// at another bridge.
    pub lands: [bool; 2],
    /// How far what is driven on reaches either side of the middle, metres.
    pub carriage: f32,
    pub points: Vec<[f32; 2]>,
    /// How far along it each point is, metres.
    pub along: Vec<f32>,
    /// The way it runs at each point.
    pub ways: Vec<[f32; 2]>,
    /// At each point its height, level from side to side.
    pub heights: Vec<f32>,
    /// From where to where along it junctions take its place, in order.
    pub gaps: Vec<[f32; 2]>,
    /// The streets it goes on as, past its ends.
    pub goes_on: Vec<usize>,
}

/// Where streets meet: a surface of its own between where they stop.
pub struct Junction {
    pub at: [f32; 2],
    /// Clockwise, as seen from above.
    pub arms: Vec<Arm>,
}

/// A street as it leaves a junction.
#[derive(Clone, Copy, Debug)]
pub struct Arm {
    pub street: usize,
    /// Where along the street the junction's middle is, and where the street
    /// itself starts.
    pub node: f32,
    pub from: f32,
    /// Whether it leaves along the street (1) or back along it (-1).
    pub out: f32,
}

impl Street {
    pub fn new(kind: Kind, look: i32, carriage: f32, points: Vec<[f32; 2]>, heights: Vec<f32>) -> Self {
        assert!(points.len() >= 2, "a street leads somewhere");
        assert!(points.windows(2).all(|ends| distance(ends[0], ends[1]) >= 0.05), "a street's points lie apart");
        let last = points.len() - 1;
        let ways = (0..=last).map(|i| way(points[i.saturating_sub(1)], points[(i + 1).min(last)])).collect();
        let along = points
            .iter()
            .scan((0.0, points[0]), |(sum, before), &point| {
                *sum += distance(*before, point);
                *before = point;
                Some(*sum)
            })
            .collect();
        Self { kind, look, variant: 0, lit: false, bridge: false, lands: [false; 2], carriage, points, along, ways, heights, gaps: Vec::new(), goes_on: Vec::new() }
    }

    /// What of it between `from` and `to` no junction takes the place of.
    pub fn paved(&self, from: f32, to: f32) -> Vec<[f32; 2]> {
        const LEAST: f32 = 0.01;
        let mut paved = Vec::new();
        let mut at = from;
        for &[start, end] in &self.gaps {
            if start.min(to) - at > LEAST {
                paved.push([at, start.min(to)]);
            }
            at = at.max(end);
        }
        if to - at > LEAST {
            paved.push([at, to]);
        }
        paved
    }

    /// How far all of it reaches either side, with its verges or pavements.
    pub fn half(&self) -> f32 {
        self.carriage + self.kind.half() - self.kind.carriage()
    }

    pub fn length(&self) -> f32 {
        self.along[self.along.len() - 1]
    }

    /// Where it is `s` metres along, and the way it runs there. Past its ends
    /// it goes straight on.
    pub fn at(&self, s: f32) -> ([f32; 2], [f32; 2]) {
        let (i, share) = self.between(s);
        let turned = share.clamp(0.0, 1.0);
        (mix(self.points[i - 1], self.points[i], share), way([0.0; 2], mix(self.ways[i - 1], self.ways[i], turned)))
    }

    /// The point after `s` metres along, and how far on from the one before
    /// it that is, as a share.
    fn between(&self, s: f32) -> (usize, f32) {
        let i = self.along.partition_point(|&along| along <= s).clamp(1, self.points.len() - 1);
        (i, (s - self.along[i - 1]) / (self.along[i] - self.along[i - 1]))
    }

    /// Its `heights`, `s` metres along.
    pub fn height(&self, s: f32) -> f32 {
        let (i, share) = self.between(s);
        self.heights[i - 1] + (self.heights[i] - self.heights[i - 1]) * share.clamp(0.0, 1.0)
    }

    /// The point `s` metres along and `right` of the middle.
    pub fn beside(&self, s: f32, right: f32) -> [f32; 2] {
        let ([x, z], [dx, dz]) = self.at(s);
        [x - dz * right, z + dx * right]
    }
}

/// How a lamp is built, by its `style`: how high it hangs over the ground, and
/// how far out from the post.
pub struct LampStyle {
    pub height: f32,
    pub reach: f32,
}

/// A gooseneck, a lantern on its post, a slim LED arm, and a highway's mast.
pub const LAMP_STYLES: [LampStyle; 4] = [
    LampStyle { height: 5.95, reach: 1.25 },
    LampStyle { height: 3.9, reach: 0.0 },
    LampStyle { height: 6.6, reach: 1.6 },
    LampStyle { height: 10.0, reach: 2.4 },
];
const MAST: usize = 3;
/// Half a lamp post's width, as it is collided with.
pub const POST: f32 = 0.08;

#[derive(Clone, Copy, Debug)]
pub struct Lamp {
    pub at: [f32; 2],
    /// How high it stands: as its street lies there.
    pub foot: f32,
    /// Toward the street it lights.
    pub toward: [f32; 2],
    /// Its place among `LAMP_STYLES`.
    pub style: usize,
}

pub struct Network {
    pub streets: Vec<Street>,
    pub junctions: Vec<Junction>,
    pub lamps: Vec<Lamp>,
    pub grading: Grading,
    /// Per square, the stretches that pass within `REACH` of it: a street, and
    /// which of its points it starts from.
    pub cells: HashMap<[i32; 2], Vec<[usize; 2]>>,
}

/// The squares streets are found by, and how far from one it is still found.
const CELL: f32 = 32.0;
const REACH: f32 = 20.0;

/// A bridge's deck, from its surface down, and the room under it over a street
/// and over water, metres.
pub const DECK: f32 = 0.9;
const HEADROOM: f32 = 4.7;
const FREEBOARD: f32 = 3.0;
/// How steeply streets climb to a bridge, on top of the ground's own slope.
const RAMP: f32 = 0.07;
/// A street this far over the ground is a ramp, metres.
pub const RAISED: f32 = 2.0;

/// A junction reaches this far along a street, metres: at least, where only
/// the street's width changes, and at most.
const NARROWEST: f32 = 3.0;
const TAPER: f32 = 6.0;
const WIDEST: f32 = 40.0;

impl Network {

    /// A place's, from the bytes of its streets.bin. No lamp stands where
    /// something is `built`.
    pub fn surveyed(ground: &Terrain, water: &Water, bytes: &[u8], built: impl Fn([f32; 2]) -> bool) -> Result<Self, String> {
        let mut network = Self { streets: Vec::new(), junctions: Vec::new(), lamps: Vec::new(), grading: Grading::default(), cells: HashMap::new() };
        for street in read(bytes)? {
            network.add(street);
        }
        network.raise(ground, water);
        network.meet();
        network.light(ground, built);
        network.grading = Grading::new(ground, &network.streets);
        Ok(network)
    }

    /// Lifts bridges over what they cross, straight from end to end, and the
    /// streets around up to them.
    fn raise(&mut self, ground: &Terrain, water: &Water) {
        let key = |point: [f32; 2]| point.map(f32::to_bits);
        // Where bridges end on the ground, and where only at each other.
        let grounded: HashSet<[u32; 2]> = self.streets.iter().filter(|s| !s.bridge).flat_map(|s| &s.points).map(|&p| key(p)).collect();
        let bridges: Vec<usize> = (0..self.streets.len()).filter(|&i| self.streets[i].bridge).collect();
        let mut ends = BTreeMap::<[u32; 2], (f32, Vec<([u32; 2], f32)>)>::new();
        for &i in &bridges {
            let street = &self.streets[i];
            let last = street.points.len() - 1;
            for (from, to) in [(0, last), (last, 0)] {
                let (height, [from, to]) = (street.heights[from], [from, to].map(|i| street.points[i]));
                ends.entry(key(from)).or_insert((height, Vec::new())).1.push((key(to), street.length()));
            }
        }
        // One in the air hangs between those it leads to, the nearest most.
        for _ in 0..200 {
            let before: BTreeMap<[u32; 2], f32> = ends.iter().map(|(&end, (height, _))| (end, *height)).collect();
            for (end, (height, others)) in &mut ends {
                if others.len() > 1 && !grounded.contains(end) {
                    let weight: f32 = others.iter().map(|(_, away)| 1.0 / away).sum();
                    *height = others.iter().map(|(other, away)| before[other] / away).sum::<f32>() / weight;
                }
            }
        }

        // Where each point lies before anything is lifted, which on a bridge is
        // its straight line.
        let mut levels: HashMap<[u32; 2], f32> = self.streets.iter().flat_map(|s| s.points.iter().zip(&s.heights)).map(|(&p, &height)| (key(p), height)).collect();
        let mut raised = Vec::new();
        for &i in &bridges {
            let street = &self.streets[i];
            let length = street.length();
            let [from, to] = [street.points[0], street.points[street.points.len() - 1]].map(|p| ends[&key(p)].0);
            let straight = |s: f32| from + (to - from) * s / length;
            let mut lift = 0.0_f32;
            for (k, stretch) in street.points.windows(2).enumerate() {
                let [a, b] = [stretch[0], stretch[1]];
                let middle = mix(a, b, 0.5);
                if water.inside(middle[0], middle[1]) > 0.0 {
                    let s = (street.along[k] + street.along[k + 1]) * 0.5;
                    // Not a number where the map has no level: `max` leaves it.
                    lift = lift.max(water.level(middle[0], middle[1]) + FREEBOARD + DECK - straight(s));
                }
                for &[other, j] in self.near(middle) {
                    let below = &self.streets[other];
                    if below.bridge {
                        continue;
                    }
                    let Some(share) = crossing(a, b, below.points[j], below.points[j + 1]) else { continue };
                    let s = street.along[k] + (street.along[k + 1] - street.along[k]) * share;
                    // What it only meets at its ends does not pass under it.
                    if s > 2.0 && s < length - 2.0 {
                        let [x, z] = mix(a, b, share);
                        let top = below.heights[j].max(below.heights[j + 1]).max(ground.height(x, z));
                        lift = lift.max(top + HEADROOM + DECK - straight(s));
                    }
                }
            }
            for (&p, &s) in street.points.iter().zip(&street.along) {
                levels.insert(key(p), straight(s));
                raised.push((key(p), lift));
            }
        }
        // The most lifted first, each lifting what it leads to a little less.
        // Lifts are what fades, not heights: a hillside steeper than a ramp
        // would leave its streets in the air. They are never negative, so their
        // bits sort as they do.
        let mut lifts: HashMap<[u32; 2], f32> = levels.keys().map(|&point| (point, 0.0)).collect();
        let mut open = BinaryHeap::new();
        for (point, lift) in raised {
            let now = lifts.get_mut(&point).expect("every point has a lift");
            *now = now.max(lift);
            open.push((now.to_bits(), point));
        }
        let mut ways = HashMap::<[u32; 2], Vec<([u32; 2], f32)>>::new();
        for stretch in self.streets.iter().flat_map(|s| s.points.windows(2)) {
            let away = distance(stretch[0], stretch[1]);
            ways.entry(key(stretch[0])).or_default().push((key(stretch[1]), away));
            ways.entry(key(stretch[1])).or_default().push((key(stretch[0]), away));
        }
        while let Some((_, point)) = open.pop() {
            for (next, away) in &ways[&point] {
                let lift = lifts[&point] - RAMP * away;
                if lift > lifts[next] + 0.01 {
                    lifts.insert(*next, lift);
                    open.push((lift.to_bits(), *next));
                }
            }
        }
        for street in &mut self.streets {
            street.lands = [0, street.points.len() - 1].map(|i| street.bridge && grounded.contains(&key(street.points[i])));
            street.heights = street.points.iter().map(|&p| levels[&key(p)] + lifts[&key(p)]).collect();
        }
    }

    /// Finds where streets meet, and cuts them back for the junctions there. A
    /// street that goes on as one like it only bends the way that one does, and
    /// what leaves a highway or motorway lies beside it as it runs on.
    fn meet(&mut self) {
        const SIGHT: f32 = 6.0;
        let mut nodes = BTreeMap::<[u32; 2], Vec<(usize, usize)>>::new();
        for (index, street) in self.streets.iter().enumerate() {
            for (i, point) in street.points.iter().enumerate() {
                nodes.entry(point.map(f32::to_bits)).or_default().push((index, i));
            }
        }
        nodes.retain(|_, places| places.len() > 1);
        // Each arm with the point it leaves from, and the way it leaves.
        let mut met: Vec<([f32; 2], Vec<(Arm, usize, [f32; 2])>)> = Vec::new();
        let mut seams = Vec::new();
        for (point, places) in nodes {
            let at = point.map(f32::from_bits);
            let mut arms = Vec::new();
            for (index, i) in places {
                let street = &self.streets[index];
                let node = street.along[i];
                for (out, room) in [(-1.0, node), (1.0, street.length() - node)] {
                    if room > 0.0 {
                        let seen = room.min(SIGHT).min(street.length() * 0.5);
                        arms.push((Arm { street: index, node, from: node, out }, i, way(at, street.at(node + out * seen).0)));
                    }
                }
            }
            arms.sort_by(|a, b| a.2[1].atan2(a.2[0]).total_cmp(&b.2[1].atan2(b.2[0])));
            let of = |arm: &(Arm, usize, [f32; 2])| &self.streets[arm.0.street];
            let fast: Vec<_> = arms.iter().filter(|arm| of(arm).kind >= Kind::Highway).copied().collect();
            let through = if arms.len() == 2 { &arms } else { &fast };
            if let [a, b] = through[..] {
                let alike = of(&a).kind == of(&b).kind && of(&a).carriage == of(&b).carriage;
                if alike && a.2[0] * b.2[0] + a.2[1] * b.2[1] < -0.5 {
                    seams.extend([(a, b), (b, a)]);
                    continue;
                }
            }
            if fast.len() < 2 || arms.len() == 2 {
                if !arms.iter().all(|arm| of(arm).bridge) {
                    met.push((at, arms));
                }
            }
        }
        for ((arm, i, leaves), (other, _, returns)) in seams {
            let street = &mut self.streets[arm.street];
            street.ways[i] = way(returns, leaves).map(|v| v * arm.out);
            street.goes_on.push(other.street);
        }

        // No junction reaches past halfway to the next.
        let mut stops = HashMap::<usize, Vec<f32>>::new();
        for (arm, ..) in met.iter().flat_map(|(_, arms)| arms) {
            stops.entry(arm.street).or_default().push(arm.node);
        }
        for (at, arms) in met {
            let mut cuts = vec![NARROWEST; arms.len()];
            if let [a, b] = arms[..] {
                let wider = (self.streets[a.0.street].half() - self.streets[b.0.street].half()).abs();
                cuts = vec![TAPER.max(4.0 * wider); 2];
            }
            for i in 0..arms.len() {
                let next = (i + 1) % arms.len();
                let turn = (arms[next].2[1].atan2(arms[next].2[0]) - arms[i].2[1].atan2(arms[i].2[0])).rem_euclid(TAU);
                // Straight on, or round the outside of a bend, no corner.
                if turn > 0.94 * TAU / 2.0 {
                    continue;
                }
                let [a, b] = [i, next].map(|i| &self.streets[arms[i].0.street]);
                let (sin, cos) = turn.sin_cos();
                let round = 1.2 * a.carriage.min(b.carriage);
                cuts[i] = cuts[i].max((b.half() + a.half() * cos) / sin + round);
                cuts[next] = cuts[next].max((a.half() + b.half() * cos) / sin + round);
            }
            let arms = arms.into_iter().zip(cuts).map(|((arm, ..), cut)| {
                let street = &mut self.streets[arm.street];
                let away = |stop: f32| (stop - arm.node) * arm.out;
                let next = stops[&arm.street].iter().map(|&stop| away(stop)).filter(|&away| away > 0.0).fold(f32::INFINITY, f32::min);
                let end = away(if arm.out > 0.0 { street.length() } else { 0.0 });
                let from = arm.node + arm.out * cut.min(WIDEST).min(next * 0.5).min(end * 0.9);
                street.gaps.push([arm.node.min(from), arm.node.max(from)]);
                Arm { from, ..arm }
            });
            let arms = arms.collect();
            self.junctions.push(Junction { at, arms });
        }
        for street in &mut self.streets {
            street.gaps.sort_by(|a, b| a[0].total_cmp(&b[0]));
        }
    }

    fn add(&mut self, street: Street) {
        let index = self.streets.len();
        for (i, ends) in street.points.windows(2).enumerate() {
            let cell = |axis: usize, pick: fn(f32, f32) -> f32, out: f32| ((pick(ends[0][axis], ends[1][axis]) + out) / CELL).floor() as i32;
            for z in cell(1, f32::min, -REACH)..=cell(1, f32::max, REACH) {
                for x in cell(0, f32::min, -REACH)..=cell(0, f32::max, REACH) {
                    self.cells.entry([x, z]).or_default().push([index, i]);
                }
            }
        }
        self.streets.push(street);
    }

    /// Stands lamps along the streets that are lit, but for where something is
    /// `built`.
    fn light(&mut self, ground: &Terrain, built: impl Fn([f32; 2]) -> bool) {
        let mut lamps = Vec::new();
        for (index, street) in self.streets.iter().enumerate().filter(|(_, street)| street.lit) {
            let (gap, out, both) = match street.kind {
                Kind::Village => (28.0, street.half() - 0.35, true),
                Kind::Lane => (34.0, street.half() - 0.25, false),
                Kind::Country | Kind::Highway | Kind::Motorway => (30.0, street.half() - 0.3, true),
                Kind::Track => continue,
            };
            let lot = (hash(street.look, 7, 83) * 3.0) as usize;
            let style = match street.kind {
                Kind::Village => lot,
                // Lanterns in most, which their main street need not have.
                Kind::Lane => [1, 1, 2][lot],
                _ => MAST,
            };
            // Either side in turn.
            let step = if both { gap / 2.0 } else { gap };
            for i in 0..(street.length() / step) as i32 {
                let s = (i as f32 + 0.5) * step;
                let side = if both && i % 2 == 0 { -1.0 } else { 1.0 };
                let at = street.beside(s, side * out);
                // Not in a junction or the mouth of another street, nor on a
                // bridge or its ramps, nor in a house.
                if street.gaps.iter().any(|gap| (gap[0]..gap[1]).contains(&s)) || self.clearance(at, |other| other != index) < 0.7 || street.bridge || street.height(s) - ground.height(at[0], at[1]) > RAISED || built(at) {
                    continue;
                }
                let toward = way(at, street.at(s).0);
                lamps.push(Lamp { at, foot: street.height(s), toward, style });
            }
        }
        self.lamps = lamps;
    }

    /// The stretches of streets around `at`.
    fn near(&self, at: [f32; 2]) -> &[[usize; 2]] {
        self.cells.get(&at.map(|v| (v / CELL).floor() as i32)).map_or(&[][..], Vec::as_slice)
    }

    /// How far `at` lies outside what is driven on of the streets that `of`
    /// takes by their index: negative on one, and infinite past `REACH`.
    pub fn clearance(&self, at: [f32; 2], of: impl Fn(usize) -> bool) -> f32 {
        self.nearest(at, of).map_or(f32::INFINITY, |(away, _)| away)
    }

    /// The same, and the point nearest to `at` in the middle of that street.
    pub fn nearest(&self, at: [f32; 2], of: impl Fn(usize) -> bool) -> Option<(f32, [f32; 2])> {
        self.near(at)
            .iter()
            .filter(|&&[street, _]| of(street))
            .map(|&[street, i]| {
                let street = &self.streets[street];
                let (a, b) = (street.points[i], street.points[i + 1]);
                let middle = mix(a, b, nearest(at, a, b));
                (distance(at, middle) - street.carriage, middle)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }
}

/// The streets of a streets.bin (tools/fetch_terrain.py).
fn read(bytes: &[u8]) -> Result<Vec<Street>, String> {
    // A district's side, metres: its streets have lamps alike. All of a place's
    // are paved alike, as they run on into each other.
    const DISTRICT: f32 = 4_000.0;
    const LIT: u8 = 1;
    const BRIDGE: u8 = 2;
    let field = |at: usize| bytes.get(at..at + 4).map(|b| [b[0], b[1], b[2], b[3]]).ok_or_else(|| "streets.bin: truncated".to_string());
    let number = |at: usize| field(at).map(f32::from_le_bytes);
    if bytes.get(..4) != Some(b"STRT".as_slice()) {
        return Err("streets.bin: not a streets file".into());
    }
    if field(4)? != 3_u32.to_le_bytes() {
        return Err("streets.bin: of another version (run tools/fetch_terrain.py again)".into());
    }
    let mut streets = Vec::new();
    let mut at = 12;
    for _ in 0..u32::from_le_bytes(field(8)?) {
        let [low, high, kind, flags] = field(at)?;
        let kind = *Kind::ALL.get(kind as usize).ok_or(format!("streets.bin: no type {kind}"))?;
        let carriage = number(at + 4)?;
        at += 8;
        let count = u16::from_le_bytes([low, high]) as usize;
        let points = (0..count).map(|i| Ok([number(at + 12 * i)?, number(at + 12 * i + 4)?])).collect::<Result<Vec<[f32; 2]>, String>>()?;
        let heights = (0..count).map(|i| number(at + 12 * i + 8)).collect::<Result<Vec<f32>, String>>()?;
        at += 12 * count;
        let [x, z] = points.first().ok_or("streets.bin: a street without points")?.map(|v| (v / DISTRICT).round() as i32);
        let look = x * 1_000 + z;
        let street = Street { lit: flags & LIT != 0, bridge: flags & BRIDGE != 0, ..Street::new(kind, look, carriage, points, heights) };
        streets.push(street);
    }
    Ok(streets)
}

/// The ground as graded streets shape it: between which heights it may stand, at
/// the corners of cells `Grading::CELL` metres wide.
#[derive(Default)]
pub struct Grading {
    pub half: f32,
    /// Corners a side.
    pub size: usize,
    /// The least and the most.
    pub bounds: Vec<[f32; 2]>,
    /// How far off the edge of the nearest street is, metres, up to where its
    /// bank ends.
    pub beside: Vec<f32>,
}

impl Grading {
    pub const CELL: f32 = 10.0;
    /// Beside a street the ground is level with it for this far, metres, so
    /// that no cell with a corner past that reaches under it. Then for this
    /// much further it falls or rises to where it was, by so much a metre.
    const LEVEL: f32 = 9.0;
    const BANK: f32 = 12.0;
    const FALLS: f32 = 0.4;
    const RISES: f32 = 0.7;
    /// It is filled up by this much at most, metres: a higher ramp has walls.
    const FILLED: f32 = 3.0;
    /// Ground this near to a street's height is left as it is, metres: the
    /// street lies about as far over that.
    const LEFT: f32 = 0.06;
    /// Water takes no ground from this near to a street's edge, metres, and all
    /// it would from this far on, which is over a cell's diagonal short of where
    /// the street's bank ends: that has all corners of the cells up to there.
    const HELD: [f32; 2] = [3.0, 6.0];

    fn new(ground: &Terrain, streets: &[Street]) -> Self {
        let half = ground.half_extent;
        let size = (2.0 * half / Self::CELL).round() as usize + 1;
        let mut bounds = vec![[f32::NEG_INFINITY, f32::INFINITY]; size * size];
        let mut beside = vec![Self::LEVEL + Self::BANK; size * size];
        for street in streets.iter().filter(|street| !street.bridge) {
            let level = street.half() + Self::LEVEL;
            let reach = level + Self::BANK;
            for (i, ends) in street.points.windows(2).enumerate() {
                let [a, b] = [ends[0], ends[1]];
                let first = |axis: usize| ((a[axis].min(b[axis]) - reach + half) / Self::CELL).ceil().max(0.0) as usize;
                let last = |axis: usize| (((a[axis].max(b[axis]) + reach + half) / Self::CELL) as usize).min(size - 1);
                for row in first(1)..=last(1) {
                    for column in first(0)..=last(0) {
                        let at = [column, row].map(|v| v as f32 * Self::CELL - half);
                        let share = nearest(at, a, b);
                        let away = distance(at, mix(a, b, share));
                        if away < reach {
                            let height = street.heights[i] + (street.heights[i + 1] - street.heights[i]) * share;
                            let out = (away - level).max(0.0);
                            let [least, most] = &mut bounds[row * size + column];
                            *least = least.max(height - out * Self::FALLS);
                            *most = most.min(height + out * Self::RISES);
                            let edge = &mut beside[row * size + column];
                            *edge = edge.min(away - street.half());
                        }
                    }
                }
            }
        }
        Self { half, size, bounds, beside }
    }

    /// Ground of `height` as it is shaped at a corner of the cells, if it is.
    /// Between a higher street and a lower one, it stays under the lower.
    pub fn shaped(&self, [x, z]: [f32; 2], height: f32) -> Option<f32> {
        let [column, row] = [x, z].map(|v| ((v + self.half) / Self::CELL).round() as usize);
        let [least, most] = self.bounds[row * self.size + column];
        let filled = if height < least - Self::LEFT { least.min(height + Self::FILLED) } else { height };
        let shaped = if filled > most + Self::LEFT { most } else { filled };
        (shaped != height).then_some(shaped)
    }

    /// Ground of `height` at (`x`, `z`), shaped already, as `water` leaves it,
    /// which takes none from under a street.
    pub fn shored(&self, water: &Water, [x, z]: [f32; 2], height: f32) -> f32 {
        if !water.shapes(x, z) {
            return height;
        }
        let [(column, u), (row, v)] = [x, z].map(|v| {
            let at = ((v + self.half) / Self::CELL).clamp(0.0, self.size as f32 - 1.001);
            (at as usize, at.fract())
        });
        let between = |of: &dyn Fn(usize) -> f32| {
            let [a, b, c, d] = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(c, r)| of((row + r) * self.size + column + c));
            (a * (1.0 - u) + b * u) * (1.0 - v) + (c * (1.0 - u) + d * u) * v
        };
        let sunk = water.sunk(x, z, height);
        let held = 1.0 - smoothstep(Self::HELD[0], Self::HELD[1], between(&|i| self.beside[i]));
        if held == 0.0 {
            return sunk;
        }
        let least = between(&|i| self.bounds[i][0]);
        assert!(least.is_finite(), "a street at [{x}, {z}] shapes only some of the ground around it");
        sunk + (height.min(least) - sunk).max(0.0) * held
    }

    /// The height of `ground` anywhere, as it is shaped.
    pub fn height(&self, ground: &Terrain, [x, z]: [f32; 2]) -> f32 {
        let height = ground.height(x, z);
        let [(column, u), (row, v)] = [x, z].map(|v| {
            let at = ((v + self.half) / Self::CELL).clamp(0.0, (self.size - 2) as f32);
            (at.floor(), at.fract())
        });
        let mut shaped = height;
        for (c, r, share) in [(0.0, 0.0, (1.0 - u) * (1.0 - v)), (1.0, 0.0, u * (1.0 - v)), (0.0, 1.0, (1.0 - u) * v), (1.0, 1.0, u * v)] {
            let corner = [column + c, row + r].map(|v| v * Self::CELL - self.half);
            let before = ground.height(corner[0], corner[1]);
            shaped += self.shaped(corner, before).map_or(0.0, |after| after - before) * share;
        }
        shaped
    }
}

/// How far from `a` to `b` the point between them nearest `at` is, as a share.
fn nearest(at: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let (ab, ap) = ([b[0] - a[0], b[1] - a[1]], [at[0] - a[0], at[1] - a[1]]);
    ((ap[0] * ab[0] + ap[1] * ab[1]) / (ab[0] * ab[0] + ab[1] * ab[1])).clamp(0.0, 1.0)
}

/// How far from `a` to `b` the line from `c` to `d` crosses, as a share.
fn crossing(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]) -> Option<f32> {
    let (ab, cd, ac) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]], [c[0] - a[0], c[1] - a[1]]);
    let turn = |u: [f32; 2], v: [f32; 2]| u[0] * v[1] - u[1] * v[0];
    let across = turn(ab, cd);
    if across == 0.0 {
        return None;
    }
    let (along, other) = (turn(ac, cd) / across, turn(ac, ab) / across);
    ((0.0..=1.0).contains(&along) && (0.0..=1.0).contains(&other)).then_some(along)
}

fn distance(a: [f32; 2], b: [f32; 2]) -> f32 {
    ((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1])).sqrt()
}

fn mix(a: [f32; 2], b: [f32; 2], share: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share]
}

/// The way from `a` to `b`, a metre long.
fn way(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let length = distance(a, b);
    assert!(length > 0.0, "nothing leads from {a:?} to itself");
    [(b[0] - a[0]) / length, (b[1] - a[1]) / length]
}

/// How brightly a lamp `away` metres from the eye still lights the street, as
/// a share: it goes out before `reach`, unseen.
pub fn lamp_share(away: f32, reach: f32) -> f32 {
    1.0 - smoothstep(reach * 0.7, reach, away)
}
