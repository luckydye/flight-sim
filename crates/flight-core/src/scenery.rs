//! What stands on the ground: the woods and the buildings, planted once for
//! the engine to collide with and the world to be drawn from, so what you see
//! is what you hit.
use crate::streets::{Lamp, Network, LAMP_STYLES, POST};
use crate::terrain::{hash, smoothstep};
use crate::water::Water;
use cheet_core::scenery::{Building, Scenery, Tree, TreeKind};
use cheet_core::terrain::Terrain;
use std::f32::consts::TAU;
use std::sync::Arc;

/// The species tools/build_trees.py makes, as assets/trees names them, and
/// their shapes there.
pub const SPECIES: [&str; 4] = ["spruce", "larch", "pine", "beech"];
const KINDS: [TreeKind; 4] = [
    TreeKind { trunk: 0.018, crown: 0.2, bare: 0.11 },
    TreeKind { trunk: 0.018, crown: 0.17, bare: 0.15 },
    TreeKind { trunk: 0.02, crown: 0.22, bare: 0.58 },
    TreeKind { trunk: 0.025, crown: 0.3, bare: 0.3 },
];
const SPRUCE: usize = 0;
const LARCH: usize = 1;
const PINE: usize = 2;
const BEECH: usize = 3;

/// How far apart a place's trees are sown, metres: as far as the crowns of a
/// closed wood reach.
const SPACING: f32 = 9.0;

/// How a tree looks: its turn about the vertical, how wide it is next to its
/// species, and what that one's colour is multiplied by, sRGB.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub turn: f32,
    pub wide: f32,
    pub tint: [f32; 3],
}

/// What a building is used as, which says how its walls look, as
/// tools/fetch_terrain.py numbers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    House,
    Apartment,
    OldTown,
    Office,
    Hall,
    /// Of boards.
    Shed,
    /// Walls without windows: garages, and churches.
    Plain,
}

impl Use {
    pub const ALL: [Self; 7] = [Self::House, Self::Apartment, Self::OldTown, Self::Office, Self::Hall, Self::Shed, Self::Plain];
}

/// How a building looks: its colours are sRGB.
#[derive(Clone, Copy, Debug)]
pub struct Paint {
    pub used: Use,
    pub wall: [f32; 3],
    pub roof: [f32; 3],
}

/// The scenery, and how to draw it: a look for each tree, and a paint for each
/// building that is drawn as one. The street lamps' posts come after those,
/// drawn in more detail than they collide.
pub struct Scene {
    pub scenery: Arc<Scenery>,
    pub looks: Vec<Look>,
    pub paints: Vec<Paint>,
}

/// A square map of a place centred on the airfield: per cell, the share of it
/// that is covered, 0 to 255.
pub struct ShareMap {
    pub half: f32,
    pub cell: f32,
    pub size: usize,
    pub map: Vec<u8>,
}

impl ShareMap {
    /// The map of `key` in place.json, from its file's bytes.
    pub fn new(info: &serde_json::Value, key: &str, map: Vec<u8>) -> Result<Self, String> {
        let number = |name: &str| info[key][name].as_f64().ok_or(format!("place.json: no {name} of {key}"));
        let (half, cell) = (number("half_extent")?, number("cell")?);
        let size = (2.0 * half / cell).round() as usize;
        if map.len() != size * size {
            return Err(format!("{key}.bin: {} cells, not {size} * {size}", map.len()));
        }
        Ok(Self { half: half as f32, cell: cell as f32, size, map })
    }

    pub fn density(&self, x: f32, z: f32) -> f32 {
        let (cx, cz) = ((x + self.half) / self.cell, (z + self.half) / self.cell);
        if cx < 0.0 || cz < 0.0 || cx >= self.size as f32 || cz >= self.size as f32 {
            return 0.0;
        }
        f32::from(self.map[cz as usize * self.size + cx as usize]) / 255.0
    }
}

/// Smooth noise in -1..1, its swells about `size` metres wide, with half as
/// strong ones of a third of that on them.
fn swell(x: f32, z: f32, size: f32, seed: u32) -> f32 {
    let wave = |size: f32, seed: u32| {
        let part = |at: f32| ((at / size).floor() as i32, smoothstep(0.0, 1.0, at / size - (at / size).floor()));
        let ((ix, u), (iz, v)) = (part(x), part(z));
        let corner = |dx: i32, dz: i32| hash(ix + dx, iz + dz, seed);
        let along = |dz: i32| corner(0, dz) + (corner(1, dz) - corner(0, dz)) * u;
        (along(0) + (along(1) - along(0)) * v) * 2.0 - 1.0
    };
    (wave(size, seed) + 0.5 * wave(size / 3.0, seed + 1)) / 1.5
}

/// A tree of the woods as they grow in the Alps, `above` the valley, on ground
/// that falls toward the south by `sunny`, among others over `wooded` of what is
/// around it. Its species comes in stands, whose edges mix: beech low down, pine
/// on dry sunny slopes, larch toward the tree line and spruce all through; in
/// gardens and along streams mostly broadleaf. A stand is of an age and a tone,
/// and trees stay small toward the tree line.
fn grown(at: [f32; 2], above: f32, sunny: f32, wooded: f32, lot: impl Fn(u32) -> f32) -> (Tree, Look) {
    let [x, z] = at;
    let stand = |size, seed| swell(x, z, size, seed) + 0.3 * (lot(seed) - 0.5);
    let low = 1.0 - smoothstep(100.0, 750.0, above);
    let high = smoothstep(650.0, 1_250.0, above);
    let open = wooded < 0.4 && above < 350.0;
    let kind = if lot(23) < 0.02 {
        if lot(24) < low { BEECH } else { LARCH }
    } else if stand(420.0, 101) + 1.1 * low + if open { 0.9 } else { 0.0 } > 1.0 {
        BEECH
    } else if stand(300.0, 111) + 0.9 * sunny * (1.0 - high) > 0.75 {
        PINE
    } else if stand(380.0, 121) + 1.1 * high > 0.7 {
        LARCH
    } else {
        SPRUCE
    };
    // From a young plantation to old wood.
    let age = smoothstep(-0.75, 0.1, swell(x, z, 260.0, 131));
    let height = (10.0 + 14.0 * age) * (0.7 + 0.6 * lot(11)) * (1.0 - 0.7 * smoothstep(850.0, 1_500.0, above)) * if open { 0.65 } else { 1.0 };
    // Slender among others, broad where it has room.
    let wide = (1.25 - 0.35 * wooded) * (0.84 + 0.32 * lot(31));
    let shade = 0.88 + 0.16 * (lot(17) - 0.5) + 0.06 * swell(x, z, 200.0, 141);
    // Toward yellow, or toward blue.
    let warm = 0.10 * (lot(18) - 0.5) + 0.07 * swell(x, z, 320.0, 151);
    let mut tint = [shade * (1.0 + warm), shade, shade * (1.0 - 1.4 * warm)];
    // Now and then a dead one.
    if kind == SPRUCE && lot(29) < 0.004 {
        tint = [1.75, 1.35, 1.6];
    }
    (Tree { at, height, kind }, Look { turn: lot(19) * TAU, wide, tint })
}

/// A place's woods and buildings: the trees where its forest map has them, but
/// for those whose crowns it saw over water or that would stand on a cliff: see
/// `grown`. And its streets, which both keep clear of. `south` is the way there.
pub fn surveyed(ground: &Terrain, south: [f32; 2], forest: &ShareMap, water: &Water, buildings: &[u8], streets: &[u8]) -> Result<(Network, Scene), String> {
    let (mut buildings, paints) = read_buildings(buildings)?;
    let town = Scenery::new(Vec::new(), Vec::new(), buildings);
    let network = Network::surveyed(ground, water, streets, |at| town.buildings_near(at, 0.0).into_iter().any(|i| covers(&town.buildings[i as usize].ring, at)))?;
    buildings = town.buildings;
    let valley = ground.height(0.0, 0.0);
    let (mut trees, mut looks) = (Vec::new(), Vec::new());
    let steps = (2.0 * forest.half / SPACING) as i32;
    for (iz, ix) in (0..steps).flat_map(|iz| (0..steps).map(move |ix| (iz, ix))) {
        let lot = |seed| hash(ix, iz, seed);
        let place = |i: i32, seed| (i as f32 + 0.5 + 0.8 * (lot(seed) - 0.5)) * SPACING - forest.half;
        let (x, z) = (place(ix, 3), place(iz, 5));
        if lot(7) >= forest.density(x, z) || water.inside(x, z) > 0.0 || network.clearance([x, z], |_| true) < KERB {
            continue;
        }
        let slope = [(1.0, 0.0), (0.0, 1.0)].map(|(dx, dz)| (ground.height(x + dx * SLOPE, z + dz * SLOPE) - ground.height(x - dx * SLOPE, z - dz * SLOPE)) / (2.0 * SLOPE));
        let steep = slope[0].hypot(slope[1]);
        let around = [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)].map(|(dx, dz)| forest.density(x + dx * WOOD, z + dz * WOOD));
        let wooded = around.iter().sum::<f32>() / 4.0;
        // What the scan saw there are the rock's own edges.
        if wooded < smoothstep(0.7, 1.3, steep) * 0.6 {
            continue;
        }
        let sunny = -(slope[0] * south[0] + slope[1] * south[1]);
        let (tree, look) = grown([x, z], ground.height(x, z) - valley, sunny, wooded, lot);
        trees.push(tree);
        looks.push(look);
    }
    buildings.extend(network.lamps.iter().map(post));
    let scene = Scene { scenery: Arc::new(Scenery::new(KINDS.to_vec(), trees, buildings)), looks, paints };
    Ok((network, scene))
}

/// A street lamp's post, as it is collided with.
fn post(lamp: &Lamp) -> Building {
    let height = LAMP_STYLES[lamp.style].height;
    house(lamp.at, 0.0, [2.0 * POST; 2], height, height)
}

/// Whether `at` lies inside the footprint `ring` (even-odd).
pub fn covers(ring: &[[f32; 2]], at: [f32; 2]) -> bool {
    let crossed = |(i, a): (usize, &[f32; 2])| {
        let b = ring[(i + 1) % ring.len()];
        (a[1] > at[1]) != (b[1] > at[1]) && at[0] < a[0] + (b[0] - a[0]) * (at[1] - a[1]) / (b[1] - a[1])
    };
    ring.iter().enumerate().filter(|&edge| crossed(edge)).count() % 2 == 1
}

/// buildings.bin (tools/fetch_terrain.py): each building's footprint and
/// heights, and its paint.
fn read_buildings(bytes: &[u8]) -> Result<(Vec<Building>, Vec<Paint>), String> {
    let bad = || "buildings.bin: truncated".to_string();
    if bytes.get(..4) != Some(b"BLDG".as_slice()) {
        return Err("buildings.bin: not a buildings file".into());
    }
    let u32_at = |at: usize| bytes.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(bad);
    let f32_at = |at: usize| u32_at(at).map(f32::from_bits);
    let version = u32_at(4)?;
    if version != 2 {
        return Err(format!("buildings.bin: version {version}, not 2 (run tools/fetch_terrain.py with --buildings)"));
    }
    let (mut buildings, mut paints) = (Vec::new(), Vec::new());
    let mut at = 12;
    for _ in 0..u32_at(8)? {
        let head = bytes.get(at..at + 10).ok_or_else(bad)?;
        let corners = u16::from_le_bytes([head[0], head[1]]) as usize;
        let pitched = head[2] == 1;
        let used = *Use::ALL.get(head[3] as usize).ok_or_else(|| format!("buildings.bin: no use is {}", head[3]))?;
        let color = |from: usize| [0, 1, 2].map(|i| f32::from(head[from + i]) / 255.0);
        let (eave, ridge, along) = (f32_at(at + 10)?, f32_at(at + 14)?, f32_at(at + 18)?);
        at += 22;
        let ring = (0..corners).map(|i| Ok([f32_at(at + 8 * i)?, f32_at(at + 8 * i + 4)?])).collect::<Result<_, String>>()?;
        at += 8 * corners;
        // A roof hardly pitched is drawn flat.
        buildings.push(Building { ring, eave, ridge: if pitched && ridge > eave + 0.5 { ridge } else { eave }, along });
        paints.push(Paint { used, roof: color(4), wall: color(7) });
    }
    Ok((buildings, paints))
}

/// Trees stand at least this far off what is driven on, metres: the woods are
/// mapped around the streets.
const KERB: f32 = 1.0;
/// How far around a tree its ground's slope and its wood are taken over, metres.
const SLOPE: f32 = 20.0;
const WOOD: f32 = 25.0;

/// A house `length` along its ridge, which runs `along`, and `width` across.
fn house([x, z]: [f32; 2], along: f32, [length, width]: [f32; 2], eave: f32, ridge: f32) -> Building {
    let (sin, cos) = along.sin_cos();
    let ring = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
        .map(|(a, b)| (a * length, b * width))
        .map(|(a, b)| [x + cos * a - sin * b, z + sin * a + cos * b]);
    Building { ring: ring.to_vec(), eave, ridge, along }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{level, terrain::place, ControlInput, FlightSim, MagnetoSwitch, FIXED_DT};
    use cheet_core::level::Level;
    use cheet_core::sway::Sway;
    use cheet_core::{wire, Game};
    use glam::{Quat, Vec3};

    /// Alone over the flat airfield, among `trees` and `buildings` only, flying
    /// north at `speed` with the engine off.
    fn among(trees: Vec<Tree>, buildings: Vec<Building>, position: Vec3, speed: f32) -> FlightSim {
        let level = Level { scenery: Some(Arc::new(Scenery::new(KINDS.to_vec(), trees, buildings))), ..level::solo() };
        let mut game = Game::new(Arc::new(level)).expect("the level is valid");
        game.join(1, "Pilot".into(), false);
        let mut sim = FlightSim::joined(game, 1);
        sim.state.position = position;
        sim.state.orientation = Quat::IDENTITY;
        sim.state.velocity = Vec3::new(0.0, 0.0, -speed);
        sim
    }

    fn spruce(x: f32, height: f32) -> Tree {
        Tree { at: [x, -30.0], height, kind: SPRUCE }
    }

    fn lean(sim: &FlightSim) -> f32 {
        sim.game.state.sways.iter().map(Sway::angle).fold(0.0, f32::max)
    }

    #[test]
    fn a_building_stops_an_aircraft_at_any_speed() {
        for speed in [10.0, 30.0, 60.0, 80.0] {
            for (eave, ridge) in [(20.0, 20.0), (15.0, 25.0)] {
                let mut sim = among(vec![], vec![house([0.0, -40.0], 0.0, [30.0, 20.0], eave, ridge)], Vec3::new(0.0, 8.0, 0.0), speed);
                for _ in 0..360 {
                    sim.step(FIXED_DT);
                    let at = sim.state.position;
                    assert!(at.is_finite() && at.z > -30.0, "at {speed} m/s it got into the building, to {at}");
                }
            }
        }
    }

    #[test]
    fn a_trunk_stops_an_aircraft_low_down_and_a_treetop_gives_way() {
        let mut low = among(vec![spruce(0.2, 25.0)], vec![], Vec3::new(0.0, 1.5, 0.0), 25.0);
        let mut high = among(vec![spruce(0.2, 25.0)], vec![], Vec3::new(0.0, 22.0, 0.0), 45.0);
        for sim in [&mut low, &mut high] {
            for _ in 0..90 {
                sim.step(FIXED_DT);
                assert!(sim.state.position.is_finite() && sim.state.velocity.length() < 60.0, "it diverged: {:?}", sim.state);
            }
        }
        assert!(low.state.position.z > -30.0, "it went through the trunk, to {}", low.state.position);
        assert!(high.state.position.z < -40.0, "the treetop held it at {}", high.state.position);
    }

    #[test]
    fn a_struck_tree_bends_away_swings_and_comes_to_rest() {
        let mut sim = among(vec![spruce(4.0, 18.0)], vec![], Vec3::new(0.0, 14.0, 0.0), 40.0);
        let (mut bent, mut back) = (0.0_f32, 0.0_f32);
        for _ in 0..240 {
            sim.step(FIXED_DT);
            for sway in &sim.game.state.sways {
                (bent, back) = (bent.min(sway.lean[1]), back.max(sway.lean[1]));
            }
        }
        assert!(bent < -0.1, "struck by the wing it leans north, by {bent}");
        assert!(back > 0.01, "and swings back past the upright, by {back}");
        for _ in 0..3600 {
            sim.step(FIXED_DT);
        }
        assert_eq!(lean(&sim), 0.0, "a minute later it stands still");
        assert!(sim.game.state.sways.is_empty());
    }

    #[test]
    fn a_trunk_in_the_way_of_the_propeller_keeps_it_from_turning() {
        // Parked with the trunk beside the hub, within the blades' reach.
        let mut sim = among(vec![Tree { at: [1.15, -2.1], height: 18.0, kind: SPRUCE }], vec![], Vec3::new(0.0, crate::level::STANDS, 0.0), 0.0);
        sim.controls = ControlInput { brakes: 1.0, mixture: 1.0, master_switch: true, ignition: true, ..ControlInput::default() };
        sim.state.rpm = 700.0;
        for _ in 0..30 {
            sim.step(FIXED_DT);
        }
        assert_eq!(sim.state.rpm, 0.0, "the trunk stops a running engine");
        sim.controls.magnetos = MagnetoSwitch::Start;
        for _ in 0..300 {
            sim.step(FIXED_DT);
            assert!(sim.state.rpm < 20.0, "the starter turned the blades through the trunk, at {} rpm", sim.state.rpm);
        }
    }

    #[test]
    fn a_bent_tree_crosses_the_wire() {
        let mut sim = among(vec![spruce(4.0, 18.0)], vec![], Vec3::new(0.0, 14.0, 0.0), 40.0);
        while lean(&sim) < 0.1 {
            assert!(sim.game.state.tick < 120, "the wing never struck the tree");
            sim.step(FIXED_DT);
        }
        let mut encoder = wire::Encoder::new(sim.game.level.clone()).unwrap();
        let packet = encoder.snapshot(0, &sim.game.state);
        let mut reader = wire::Reader::new(&packet[3..]);
        let state = wire::read_state(&mut reader, &encoder.baseline, None).unwrap();
        assert_eq!(state.sways, sim.game.state.sways);
    }

    /// The document gives back the level it was written from, scenery and all.
    #[test]
    fn a_level_survives_its_document() {
        let level = level::online();
        let read: Level = serde_json::from_str(&level::export(&level).unwrap()).unwrap();
        read.validate().unwrap();
        assert_eq!(read.hash(), level.hash());
        assert_eq!(read.scenery.unwrap().buildings, level.scenery.unwrap().buildings);
    }

    /// Every one of a real town's footprints, however tangled, is a building
    /// that can be collided with and drawn.
    #[test]
    fn innsbruck_is_raised_whole() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/terrain/innsbruck");
        let (buildings, paints) = read_buildings(&std::fs::read(dir.join("buildings.bin")).unwrap()).unwrap();
        assert_eq!(buildings.len(), paints.len());
        let ground = &place().ground;
        for building in &buildings {
            let raised = building.raise(ground);
            assert!(!raised.walls.is_empty() && !raised.roof.is_empty(), "nothing stands on {:?}", building.ring);
        }
    }
}
