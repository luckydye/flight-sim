//! The levels aircraft fly in: the ground, and Cessnas parked on it. Built the
//! same by the server and every client, which compare them by their hash.
use crate::{terrain, Cessna, Weather, INITIAL_FUEL_KG};
use cheet_core::level::Level;
use cheet_core::vehicle::VehicleSpec;
use serde_json::{json, Value};
use std::sync::{Arc, OnceLock};

/// All up, with fuel and a pilot, in kilograms.
pub const MASS: f32 = 1050.0;
/// How high the centre of gravity stands above the ground on the wheels.
pub const STANDS: f32 = 1.264;
/// The generated world's level; a real place's goes by its folder's name.
pub const GENERATED: &str = "valley";

/// Online, the stands along the runway's east side: clear of its edge by more
/// than a wing, and of each other.
const STAND_X: f32 = 32.0;
const STAND_SPACING: f32 = 16.0;

/// The type every aircraft is. Chassis space is the cockpit's: the pilot's
/// eye and centre of gravity at the origin, the fuselage right of them.
pub fn cessna() -> &'static VehicleSpec {
    static SPEC: OnceLock<VehicleSpec> = OnceLock::new();
    SPEC.get_or_init(|| serde_json::from_value(document()).expect("the Cessna's document is a vehicle"))
}

/// The eight corners of a box from `low` to `high`.
fn corners(low: [f32; 3], high: [f32; 3]) -> Value {
    let points: Vec<[f32; 3]> = (0..8)
        .map(|i| std::array::from_fn(|axis| if i >> axis & 1 == 0 { low[axis] } else { high[axis] }))
        .collect();
    json!(points)
}

fn document() -> Value {
    // A spring's travel, tyre and stiffness, and with them how far below the
    // centre of gravity its leg is mounted to stand at STANDS.
    let (rest, radius, stiffness) = (0.35, 0.2, 40_000.0);
    let sag = MASS * cheet_core::vehicle::GRAVITY / (3.0 * stiffness);
    let mount = rest + radius - sag - STANDS;
    let wheel = |x: f32, z: f32, nose: bool| {
        json!({
            "at": [x, mount, z], "radius": radius, "rest": rest,
            "stiffness": stiffness, "damping": 6_000.0, "anti_roll": 0.0, "grip": 0.8,
            "steer": nose, "drive": !nose, "brake": !nose,
        })
    };
    json!({
        "chassis": {
            "shape": "box",
            "half": [0.8, 0.9, 3.5],
            // Nose, cabin and tail, each a ring of four.
            "hull": [
                [-0.22, -0.75, -2.0], [0.68, -0.75, -2.0], [-0.22, -0.05, -2.0], [0.68, -0.05, -2.0],
                [-0.32, -0.9, -0.3], [0.78, -0.9, -0.3], [-0.32, 0.55, 0.0], [0.78, 0.55, 0.0],
                [-0.32, -0.9, 1.2], [0.78, -0.9, 1.2], [-0.32, 0.55, 1.2], [0.78, 0.55, 1.2],
                [0.11, -0.1, 5.3], [0.35, -0.1, 5.3], [0.11, 0.2, 5.3], [0.35, 0.2, 5.3],
            ],
            "density": 100.0, "friction": 0.55, "restitution": 0.05,
        },
        "center_of_mass": [0.0, 0.0, 0.0],
        "wheel_asset": "cessna-172",
        "wheels": [wheel(0.0, -1.55, true), wheel(-1.05, 0.55, false), wheel(1.05, 0.55, false)],
        "steering_wheel": { "asset": "cessna-172", "at": [0.0, -0.395, -0.36], "tilt": 0.0, "ratio": 1.0 },
        // No engine turns the wheels: only the brake counts, and the air's
        // drag is the flight model's.
        "engine": { "force": 1.0, "power": 1.0, "reverse": 1.0, "reverse_speed": 1.0, "brake": 6_500.0 },
        "aero": { "drag": 0.0001, "downforce": 0.0, "at": [0.0, 0.0, 0.0] },
        "steer": { "max": 0.45, "rate": 1.5 },
        "seats": [{ "at": [-0.3, -0.75, 0.1], "exit": [-1.7, -0.75, 0.1] }],
        "flight": {
            "mass": MASS,
            "inertia": [1800.0, 2500.0, 3200.0],
            // The wing, high enough to walk under, the tailplane and the fin.
            "surfaces": [
                corners([-5.27, 0.56, -0.6], [5.73, 0.72, 1.0]),
                corners([-1.47, 0.05, 4.2], [1.93, 0.15, 5.2]),
                corners([0.18, 0.1, 4.2], [0.28, 1.55, 5.3]),
            ],
            // Cold and dark.
            "parked": {
                "controls": {
                    "pitch": 0.0, "roll": 0.0, "yaw": 0.0, "trim": 0.0, "throttle": 0.0, "mixture": 0.0,
                    "flaps": 0, "magnetos": 0, "master": false, "reset": false,
                },
                "rpm": 0.0, "flap_deg": 0.0, "fuel_kg": INITIAL_FUEL_KG,
            },
        },
    })
}

/// One aircraft at the runway's start.
pub fn solo() -> Level {
    build("solo", &[[0.0, 0.0]])
}

/// The level a server hosts, on the ground this program has open: a stand for
/// as many aircraft as a room holds players.
pub fn online() -> Level {
    let stands: Vec<[f32; 2]> = (0..cheet_core::room::MAX_PLAYERS).map(|i| [STAND_X, -(i as f32) * STAND_SPACING]).collect();
    build(terrain::place(), &stands)
}

fn build(id: &str, stands: &[[f32; 2]]) -> Level {
    let aircraft = stands.iter().enumerate().map(|(index, &[x, z])| {
        json!({
            "id": format!("cessna-{index}"), "type": "prop", "asset": "cessna-172",
            "position": [x, terrain::ground_height(x, z), z],
            "physics": { "body": "dynamic", "vehicle": "cessna-172", "breakable": false, "pickable": false },
        })
    });
    // Beside each aircraft, for whoever is on foot when they come back.
    let spawns = stands.iter().enumerate().map(|(index, &[x, z])| {
        json!({ "id": format!("spawn-{index}"), "type": "player_spawn", "position": [x - 2.5, terrain::ground_height(x - 2.5, z), z] })
    });
    let mut level: Level = serde_json::from_value(json!({
        "version": 1, "id": id, "name": id, "untimed": true, "coop": true,
        "vehicles": { "cessna-172": document() },
        "brushes": [],
        "entities": aircraft.chain(spawns).collect::<Vec<_>>(),
    }))
    .expect("the level document is one");
    level.terrain = Some(terrain::ground());
    level.flight = Some(Arc::new(Cessna { weather: Weather::calm() }));
    level
}
