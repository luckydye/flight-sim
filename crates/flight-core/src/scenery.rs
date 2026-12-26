//! What stands on the ground: the woods and the buildings, planted once for
//! the engine to collide with and the world to be drawn from, so what you see
//! is what you hit.
use crate::streets::{Lamp, Network, LAMP_STYLES, POST};
use crate::terrain::hash;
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

/// A place's trees are sown by squares this wide, metres, each as dense all over.
const PLOT: f32 = 1_000.0;

/// How a tree looks: its turn about the vertical, and its shade of its
/// species' colour, sRGB.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub turn: f32,
    pub tint: f32,
}

/// Which of the wall and roof colours a building has.
#[derive(Clone, Copy, Debug)]
pub struct Paint {
    pub wall: usize,
    pub roof: usize,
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

/// A place's woods and buildings: the trees where its forest map has
/// them, but for those whose crowns it saw over water, their species by height
/// above the valley: broadleaf and pine low down, spruce on the slopes, larch
/// up to the tree line. Dense near the airfield, sparser and taller further
/// out. And its streets, which both keep clear of.
pub fn surveyed(ground: &Terrain, forest: &ShareMap, water: &Water, buildings: &[u8], streets: &[u8]) -> Result<(Network, Scene), String> {
    let (mut buildings, paints) = read_buildings(buildings)?;
    let town = Scenery::new(Vec::new(), Vec::new(), buildings);
    let network = Network::surveyed(ground, water, streets, |at| town.buildings_near(at, 0.0).into_iter().any(|i| covers(&town.buildings[i as usize].ring, at)))?;
    buildings = town.buildings;
    let valley = ground.height(0.0, 0.0);
    let (mut trees, mut looks) = (Vec::new(), Vec::new());
    let plots = (2.0 * forest.half / PLOT) as i32;
    for (tz, tx) in (0..plots).flat_map(|tz| (0..plots).map(move |tx| (tz, tx))) {
        let (x0, z0) = (tx as f32 * PLOT - forest.half, tz as f32 * PLOT - forest.half);
        let (cx, cz) = (x0 + PLOT * 0.5, z0 + PLOT * 0.5);
        let far = (((cx * cx + cz * cz).sqrt() - 3_000.0).max(0.0) / 5_000.0).min(1.0);
        let spacing = 11.0 + 13.0 * far;
        let steps = (PLOT / spacing) as i32;
        for (iz, ix) in (0..steps).flat_map(|iz| (0..steps).map(move |ix| (iz, ix))) {
            let (gx, gz) = (tx * 1000 + ix, tz * 1000 + iz);
            let jitter = |seed| (hash(gx, gz, seed) - 0.5) * spacing;
            let x = x0 + (ix as f32 + 0.5) * spacing + jitter(3);
            let z = z0 + (iz as f32 + 0.5) * spacing + jitter(5);
            if hash(gx, gz, 7) >= forest.density(x, z) || water.inside(x, z) > 0.0 || network.clearance([x, z], |_| true) < KERB {
                continue;
            }
            let roll = hash(gx, gz, 23);
            let kind = match ground.height(x, z) - valley {
                above if above < 150.0 => if roll < 0.45 { BEECH } else if roll < 0.8 { SPRUCE } else { PINE },
                above if above < 700.0 => if roll < 0.7 { SPRUCE } else if roll < 0.85 { LARCH } else { PINE },
                _ => if roll < 0.45 { LARCH } else if roll < 0.8 { SPRUCE } else { PINE },
            };
            let height = (14.0 + 14.0 * hash(gx, gz, 11)) * (1.0 + 0.4 * far);
            trees.push(Tree { at: [x, z], height, kind });
            looks.push(Look { turn: hash(gx, gz, 19) * TAU, tint: 0.85 + 0.15 * hash(gx, gz, 17) });
        }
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
fn covers(ring: &[[f32; 2]], at: [f32; 2]) -> bool {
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
    let (mut buildings, mut paints) = (Vec::new(), Vec::new());
    let mut at = 12;
    for _ in 0..u32_at(8)? {
        let head = bytes.get(at..at + 6).ok_or_else(bad)?;
        let corners = u16::from_le_bytes([head[0], head[1]]) as usize;
        let (pitched, roof, wall) = (head[2] == 1, head[3] as usize, head[4] as usize);
        let (eave, ridge, along) = (f32_at(at + 6)?, f32_at(at + 10)?, f32_at(at + 14)?);
        at += 18;
        let ring = (0..corners).map(|i| Ok([f32_at(at + 8 * i)?, f32_at(at + 8 * i + 4)?])).collect::<Result<_, String>>()?;
        at += 8 * corners;
        // A roof hardly pitched is drawn flat.
        buildings.push(Building { ring, eave, ridge: if pitched && ridge > eave + 0.5 { ridge } else { eave }, along });
        paints.push(Paint { wall, roof });
    }
    Ok((buildings, paints))
}

/// Trees stand at least this far off what is driven on, metres: the woods are
/// mapped around the streets.
const KERB: f32 = 1.0;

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
