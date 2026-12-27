//! The levels aircraft fly in: the ground, what stands on it, and Cessnas
//! parked on it. Built the
//! same by the server and every client, which compare them by their hash.
use crate::{terrain, IDLE_RPM, INITIAL_FUEL_KG};
use cheet_core::level::Level;
use cheet_core::vehicle::VehicleSpec;
use serde_json::{json, Value};
use std::sync::OnceLock;

/// What the running engine burns, in kilograms a second: at a standstill, and
/// for each turn a minute.
pub const FUEL_FLOW: f64 = 0.00025;
pub const FUEL_PER_RPM: f64 = 0.000_003_3;
/// All up, with fuel and a pilot, in kilograms.
pub const MASS: f32 = 1050.0;
/// How high the centre of gravity stands above the ground on the wheels.
pub const STANDS: f32 = 1.35;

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

/// The wing's, metres, and the angle its aerofoil stalls at.
const SPAN: f32 = 11.0;
pub const STALL: f32 = 15.0_f32.to_radians();

/// What lifts it: four wing panels, the tailplane and the fin.
fn panels() -> Value {
    let (dihedral, fin) = (1.73_f32.to_radians(), 1.5_f32.to_radians());
    let wing = |side: f32, outer: bool| {
        let (out, up, back) = if outer { (0.82, 0.55, 0.12) } else { (0.5, 0.30, 0.08) };
        json!({
            "kind": if outer { "wing_outer" } else { "wing_inner" },
            "at": [side * SPAN / 2.0 * out, up, back], "area": 4.05,
            "cl0": 0.28, "cl_alpha": 5.2, "stall": STALL, "cd0": 0.010,
            "normal": [-side * dihedral.sin(), dihedral.cos(), 0.0],
            "washout": if outer { 2.0_f32.to_radians() } else { 0.0 },
            "flap_gain": if outer { 0.25 } else { 1.0 }, "control_gain": if outer { 0.16 } else { 0.0 },
        })
    };
    json!([
        wing(-1.0, false), wing(1.0, false), wing(-1.0, true), wing(1.0, true),
        {
            "kind": "horizontal_tail", "at": [0.0, 0.15, 4.35], "area": 2.6,
            "cl0": 0.0, "cl_alpha": 4.4, "stall": 0.30, "cd0": 0.008,
            "normal": [0.0, 1.0, 0.0], "washout": 0.0, "flap_gain": 0.0, "control_gain": 0.35,
        },
        {
            "kind": "vertical_tail", "at": [0.0, 0.85, 4.25], "area": 2.0,
            "cl0": 0.0, "cl_alpha": 0.9, "stall": 0.30, "cd0": 0.008,
            "normal": [fin.cos(), 0.0, -fin.sin()], "washout": 0.0, "flap_gain": 0.0, "control_gain": 0.22,
        },
    ])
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
        // The pilot's by the left door, and the co-pilot's by the right.
        "seats": [
            { "at": [-0.3, -0.75, 0.1], "exit": [-1.7, -0.75, 0.1] },
            { "at": [0.76, -0.75, 0.1], "exit": [2.16, -0.75, 0.1] },
        ],
        "flight": {
            "mass": MASS,
            "inertia": [1800.0, 2500.0, 3200.0],
            // The wing, high enough to walk under, the tailplane and the fin.
            "surfaces": [
                corners([-5.27, 0.56, -0.6], [5.73, 0.72, 1.0]),
                corners([-1.47, 0.05, 4.2], [1.93, 0.15, 5.2]),
                corners([0.18, 0.1, 4.2], [0.28, 1.55, 5.3]),
            ],
            "wing": { "span": SPAN, "area": 16.2, "efficiency": 0.75, "stall_drop": 4.0, "flap_lift": 1.3 },
            "panels": panels(),
            "fuselage": { "area": 0.35, "drag": 0.55, "side": 1.6 },
            // Lycoming IO-360-L2A, 180 hp: about 0.008 kg/s at a 2400 rpm cruise.
            "piston": {
                "idle_rpm": IDLE_RPM, "max_rpm": 2700.0, "lag": 0.45, "starter_rpm": 240.0, "catch_rpm": 180.0,
                "lean": 0.15, "one_magneto": 0.95, "fuel_flow": FUEL_FLOW, "fuel_per_rpm": FUEL_PER_RPM,
            },
            // McCauley, two blades of fixed pitch.
            "propeller": {
                "at": [0.0, 0.0, -1.95], "right": 2.0_f32.to_radians(), "down": 1.5_f32.to_radians(),
                "diameter": 1.88, "blades": 2.0,
                // Where the model has them, clear of the ground on its wheels.
                "hub": [0.23, -0.405, -2.042], "reach": 0.78, "inertia": 1.0,
                "chord": 0.08, "blade_span": 0.72, "works_at": 0.68,
                "pitch": 25.0_f32.to_radians(), "cl_alpha": 5.0, "stall": STALL, "stall_drop": 1.5,
                "cd0": 0.018, "aspect_ratio": 6.0, "efficiency": 0.8, "reaction": 0.25,
            },
            "flaps": { "detent": 10.0, "rate": 8.0 },
            // Trim tabs, against the propeller's pull at cruise.
            "rigging": { "aileron": 0.0018, "rudder": -0.11 },
            // Cold and dark.
            "parked": {
                "controls": {
                    "pitch": 0.0, "roll": 0.0, "yaw": 0.0, "trim": 0.0, "throttle": 0.0, "mixture": 0.0,
                    "flaps": 0, "magnetos": 0, "master": false, "reset": false,
                },
                "rpm": 0.0, "blade": 0.0, "flap_deg": 0.0, "fuel_kg": INITIAL_FUEL_KG,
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
    let stands: Vec<[f32; 2]> = (0..cheet_core::room::MAX_PLAYERS).map(|i| [STAND_X, 0.0 - i as f32 * STAND_SPACING]).collect();
    build(&terrain::place().name, &stands)
}

/// The level's document, as the Cloudflare worker serves it to its rooms. The
/// worker reads and writes it in JavaScript, which has one zero: a negative
/// one would change the hash that clients compare.
pub fn export(level: &Level) -> Result<String, String> {
    level.validate()?;
    let document = serde_json::to_string(level).map_err(|e| e.to_string())?;
    if let Some(at) = document.find("-0.0,").or_else(|| document.find("-0.0]")).or_else(|| document.find("-0.0}")) {
        return Err(format!("The level holds a negative zero: {}", &document[at.saturating_sub(80)..at + 4]));
    }
    Ok(document)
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
    level.terrain = Some(terrain::place().ground.clone());
    level.scenery = Some(terrain::place().scene.scenery.clone());
    level
}
