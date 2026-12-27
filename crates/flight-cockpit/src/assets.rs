//! Loaded cockpit part meshes and their live control-driven transforms.
//!
//! Each part is an individual `.cheetmesh` file referenced by name from
//! `aircraft.json` in the asset directory. Parts are authored around their
//! pivot origin in a right-handed Y-up meter space where the pilot eye is
//! `(0, 0, 0)` and the nose points along `-Z`; [`PartSpec::pivot`] places each
//! pivot in that cockpit-local space.

use crate::geometry::{needle_vibration, PLUNGER_TRAVEL, RUDDER_PEDAL_TRAVEL};
use crate::instruments::{EngineReadouts, GaugeReadouts};
use cheet_renderer::{AssetInstance, Renderer, Sweep};
use cheet_scene::Assets;
use flight_core::Shown;
use glam::{Mat4, Quat, Vec3};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

/// One mesh part in an aircraft asset directory.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub struct PartSpec {
    /// `.cheetmesh` file stem.
    pub mesh: String,
    /// Pivot in cockpit-local meters (pilot eye origin, Y up, nose `-Z`).
    pub pivot: [f32; 3],
    /// The hinge line a control surface turns about, through `pivot`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<[f32; 3]>,
}

/// The parts that make up the Cessna 172, each a field of its manifest and a
/// kind that `build_instances` moves in its own way. What each is, and how it
/// moves, is in `assets/cessna-172/README.md`.
macro_rules! parts {
    ($($role:ident $kind:ident,)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum PartKind {
            $($kind,)*
            /// The hub and spinner the propeller's blades turn with.
            Hub,
        }

        /// The listing of the aircraft's parts, `aircraft.json`.
        #[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
        pub struct AircraftManifest {
            $(pub $role: PartSpec,)*
        }

        impl AircraftManifest {
            pub fn parts(&self) -> Vec<(PartKind, &PartSpec)> {
                vec![$((PartKind::$kind, &self.$role)),*]
            }
        }
    };
}

parts! {
    cockpit_shell CockpitShell,
    panel Panel,
    avionics Avionics,
    displays Displays,
    exterior Exterior,
    airframe Airframe,
    propeller Propeller,
    yoke_l YokeL,
    yoke_r YokeR,
    throttle Throttle,
    mixture Mixture,
    flaps Flaps,
    trim_wheel TrimWheel,
    pedals_l PedalsL,
    pedals_r PedalsR,
    master_switch MasterSwitch,
    ignition_key IgnitionKey,
    needle_asi NeedleAsi,
    needle_alt NeedleAlt,
    needle_alt_thousands NeedleAltThousands,
    needle_vsi NeedleVsi,
    needle_tach NeedleTach,
    needle_hdg NeedleHdg,
    needle_fuel_l NeedleFuelL,
    needle_fuel_r NeedleFuelR,
    needle_egt NeedleEgt,
    needle_fuel_flow NeedleFuelFlow,
    needle_oil_temp NeedleOilTemp,
    needle_oil_press NeedleOilPress,
    needle_vacuum NeedleVacuum,
    needle_amps NeedleAmps,
    horizon Horizon,
    att_ball AttBall,
    turn_plane TurnPlane,
    compass_card CompassCard,
    nav_light_l NavLightL,
    nav_light_r NavLightR,
    nav_light_tail NavLightTail,
    flap_l FlapL,
    flap_r FlapR,
    aileron_l AileronL,
    aileron_r AileronR,
    elevator_l ElevatorL,
    elevator_r ElevatorR,
    rudder Rudder,
}

/// Yoke column travel per unit of pitch input, matching the greybox.
const YOKE_PITCH_TRAVEL: f32 = 0.055;
/// Yoke roll rotation in radians per unit of roll input, matching the greybox.
const YOKE_ROLL_ANGLE: f32 = 1.15;
/// Flap lever rotation in radians per detent (0..=3).
const FLAP_DETENT_ANGLE: f32 = 0.24;
/// Slip-ball lateral travel in meters at full deflection.
const SLIP_BALL_TRAVEL: f32 = 0.009;
/// The master rocker's tilt either way, and the ignition key's turn from one
/// position to the next, in radians.
const ROCKER_TILT: f32 = 0.35;
pub const KEY_STEP: f32 = 0.52;
/// Control surface travel at full deflection, in radians (C172S: ailerons
/// 20° up and 15° down, elevator 28° up and 23° down, rudder 16° each way).
const AILERON_UP: f32 = 20.0 * std::f32::consts::PI / 180.0;
const AILERON_DOWN: f32 = 15.0 * std::f32::consts::PI / 180.0;
const ELEVATOR_UP: f32 = 28.0 * std::f32::consts::PI / 180.0;
const ELEVATOR_DOWN: f32 = 23.0 * std::f32::consts::PI / 180.0;
const RUDDER_ANGLE: f32 = 16.0 * std::f32::consts::PI / 180.0;

static NEXT_MESH_ID: AtomicU32 = AtomicU32::new(1);

/// A mesh id no other mesh has.
pub(crate) fn next_mesh_id() -> u32 {
    NEXT_MESH_ID.fetch_add(1, Ordering::Relaxed)
}

struct LoadedPart {
    kind: PartKind,
    mesh_id: u32,
    pivot: Vec3,
    /// A control surface's hinge line: a positive turn about it moves the
    /// trailing edge down (or right, for the rudder).
    axis: Vec3,
}

/// A propeller as a frame draws it.
#[derive(Clone, Copy, Default)]
pub struct Propeller {
    /// How far its first blade stands past the top, clockwise from the cockpit,
    /// radians.
    pub blade: f32,
    /// How far it turned to get there since the frame before, which blurs it.
    pub turned: f32,
}

impl Propeller {
    /// With its first blade at `blade`, `dt` seconds of turning at `rpm` later.
    pub fn new(blade: f32, rpm: f32, dt: f32) -> Self {
        Self { blade, turned: rpm / 60.0 * std::f32::consts::TAU * dt }
    }
}

/// The part meshes loaded from an asset directory and registered with a renderer.
#[derive(Default)]
pub struct AircraftModelSet {
    parts: Vec<LoadedPart>,
}

impl AircraftModelSet {
    /// Loads `aircraft.json` from `dir` and registers every part it lists. A
    /// missing directory or manifest yields an empty set, which the greybox
    /// cockpit stands in for.
    pub fn load_from_dir(dir: &Path, renderer: &mut Renderer) -> Result<Self, String> {
        let manifest_path = dir.join("aircraft.json");
        if !manifest_path.is_file() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
        let manifest: AircraftManifest = serde_json::from_str(&text)
            .map_err(|e| format!("{}: {e}", manifest_path.display()))?;

        let mut assets = Assets::new(dir);
        let mut parts = Vec::new();
        for (kind, spec) in manifest.parts().into_iter().chain([(PartKind::Hub, &manifest.propeller)]) {
            let mesh = match kind {
                PartKind::Propeller => propeller(dir, &spec.mesh, false)?,
                PartKind::Hub => propeller(dir, &spec.mesh, true)?,
                _ => assets.mesh(&spec.mesh)?,
            };
            let uploaded = mesh
                .upload(renderer)
                .map_err(|e| format!("{}: {e}", spec.mesh))?;
            // A lens's light is its lamp's: see `lamps`.
            let uploaded = if lamp_color(kind).is_some() { uploaded.glowing_alone() } else { uploaded };
            let mesh_id = next_mesh_id();
            renderer.set_instance_mesh(mesh_id, uploaded)?;
            parts.push(LoadedPart {
                kind,
                mesh_id,
                pivot: Vec3::from_array(spec.pivot),
                axis: spec.axis.map_or(Vec3::X, |a| Vec3::from_array(a).normalize()),
            });
        }
        // The parts that never move on the airframe, in the cockpit frame:
        // the indirect light's body, lit by the sun bouncing about the cabin
        // however the aircraft turns.
        let body: Vec<_> = parts
            .iter()
            .filter(|part| part.kind.fixed())
            .map(|part| (part.mesh_id, Mat4::from_translation(part.pivot).to_cols_array()))
            .collect();
        renderer.set_indirect_body(&body, BODY_VOXEL)?;
        Ok(Self { parts })
    }

    /// The nav lights' lamps: where each shines from, in the cockpit frame,
    /// and its colour.
    pub fn lamps(&self) -> Vec<(Vec3, [f32; 3])> {
        self.parts.iter().filter_map(|part| Some((part.pivot, lamp_color(part.kind)?))).collect()
    }

    /// Whether a cockpit shell mesh was configured, present, and loaded.
    pub fn has_cockpit_shell(&self) -> bool {
        self.parts.iter().any(|part| part.kind == PartKind::CockpitShell)
    }

    /// Appends one live `AssetInstance` per loaded part of the aircraft
    /// `shown`, `offset` from the floating origin, posed from its controls
    /// and instruments. The flaps stand where the flap motor has them.
    pub fn build_instances(&self, offset: Vec3, shown: &Shown, elapsed_s: f32, propeller: Propeller, out: &mut Vec<AssetInstance>) {
        let Shown { state, controls, instruments } = shown;
        let readouts = GaugeReadouts::from_instruments(instruments, state.rpm);
        let engine = EngineReadouts::new(state, controls);
        let shake = |phase: f32| needle_vibration(elapsed_s, state.rpm, phase);

        let pitch = controls.pitch.clamp(-1.0, 1.0);
        let roll = controls.roll.clamp(-1.0, 1.0);
        let yaw = controls.yaw.clamp(-1.0, 1.0);
        let throttle = controls.throttle.clamp(0.0, 1.0);
        let mixture = controls.mixture.clamp(0.0, 1.0);
        let flap_angle = controls.flaps.min(3) as f32 * FLAP_DETENT_ANGLE;
        let trim_angle = controls.trim.clamp(-1.0, 1.0) * std::f32::consts::TAU * 2.0;
        let slip = readouts.slip_ball;
        // Surfaces: trailing edge down (right, for the rudder) is positive.
        // Roll right raises the right aileron and lowers the left; pulling
        // back, or trimming nose up, raises the elevator.
        let aileron = |r: f32| if r > 0.0 { r * AILERON_DOWN } else { r * AILERON_UP };
        let elevator_input = -(pitch + controls.trim.clamp(-1.0, 1.0) * 0.5).clamp(-1.0, 1.0);
        let elevator = if elevator_input > 0.0 { elevator_input * ELEVATOR_DOWN } else { elevator_input * ELEVATOR_UP };
        let flap_surface = state.flap_deg.clamp(0.0, 30.0).to_radians();
        let hinged = |part: &LoadedPart, angle: f32| {
            Mat4::from_translation(part.pivot) * Mat4::from_axis_angle(part.axis, angle)
        };

        let orientation_matrix = Mat4::from_rotation_translation(state.orientation, offset);
        for part in &self.parts {
            let needle = |angle: f32| needle_transform(part.pivot, -angle);
            let local = match part.kind {
                // Dark without power.
                PartKind::Displays if !controls.master_switch => continue,
                PartKind::CockpitShell | PartKind::Panel | PartKind::Avionics | PartKind::Displays
                | PartKind::Exterior | PartKind::Airframe
                | PartKind::NavLightL | PartKind::NavLightR | PartKind::NavLightTail => Mat4::from_translation(part.pivot),
                PartKind::Propeller | PartKind::Hub => {
                    Mat4::from_translation(part.pivot) * Mat4::from_quat(Quat::from_rotation_z(BLADE_FROM_TOP - propeller.blade))
                }
                PartKind::YokeL | PartKind::YokeR => {
                    let placed = part.pivot + Vec3::new(0.0, 0.0, pitch * YOKE_PITCH_TRAVEL);
                    Mat4::from_translation(placed)
                        * Mat4::from_quat(Quat::from_rotation_z(-roll * YOKE_ROLL_ANGLE))
                }
                PartKind::Throttle => Mat4::from_translation(
                    part.pivot + Vec3::new(0.0, 0.0, throttle * PLUNGER_TRAVEL),
                ),
                PartKind::Mixture => Mat4::from_translation(
                    part.pivot + Vec3::new(0.0, 0.0, mixture * PLUNGER_TRAVEL),
                ),
                PartKind::Flaps => {
                    Mat4::from_translation(part.pivot)
                        * Mat4::from_quat(Quat::from_rotation_x(flap_angle))
                }
                PartKind::TrimWheel => {
                    Mat4::from_translation(part.pivot)
                        * Mat4::from_quat(Quat::from_rotation_x(trim_angle))
                }
                PartKind::PedalsL => Mat4::from_translation(
                    part.pivot + Vec3::new(0.0, 0.0, yaw * RUDDER_PEDAL_TRAVEL),
                ),
                PartKind::PedalsR => Mat4::from_translation(
                    part.pivot + Vec3::new(0.0, 0.0, -yaw * RUDDER_PEDAL_TRAVEL),
                ),
                // The top pressed in for on.
                PartKind::MasterSwitch => {
                    let tilt = if controls.master_switch { -ROCKER_TILT } else { ROCKER_TILT };
                    Mat4::from_translation(part.pivot) * Mat4::from_rotation_x(tilt)
                }
                // Upright at Both, the fourth of its positions.
                PartKind::IgnitionKey => needle((controls.magnetos as u8 as f32 - 3.0) * KEY_STEP),
                PartKind::NeedleAsi => needle(readouts.airspeed_angle + shake(0.0)),
                PartKind::NeedleAlt => needle(readouts.altimeter_hundreds_angle + shake(2.3)),
                PartKind::NeedleAltThousands => needle(readouts.altimeter_thousands_angle + shake(2.3) * 0.3),
                PartKind::NeedleVsi => needle(readouts.vsi_angle + shake(5.0)),
                PartKind::NeedleTach => needle(readouts.tach_angle + shake(0.5) * 1.6),
                PartKind::NeedleHdg => needle(-readouts.heading_card_angle - shake(4.2)),
                PartKind::NeedleFuelL => needle(engine.fuel_l),
                PartKind::NeedleFuelR => needle(engine.fuel_r),
                PartKind::NeedleEgt => needle(engine.egt),
                PartKind::NeedleFuelFlow => needle(engine.fuel_flow + shake(1.7)),
                PartKind::NeedleOilTemp => needle(engine.oil_temp),
                PartKind::NeedleOilPress => needle(engine.oil_press + shake(3.7)),
                PartKind::NeedleVacuum => needle(engine.vacuum + shake(0.9)),
                PartKind::NeedleAmps => needle(engine.amps),
                PartKind::Horizon => {
                    Mat4::from_translation(part.pivot)
                        * Mat4::from_rotation_z(readouts.attitude_roll + shake(1.1) * 0.35)
                        * Mat4::from_rotation_x(instruments.pitch_rad)
                }
                // It keeps to the north as the aircraft turns about it.
                PartKind::CompassCard => Mat4::from_translation(part.pivot) * Mat4::from_rotation_y(instruments.heading_rad),
                PartKind::AttBall => Mat4::from_translation(
                    part.pivot + Vec3::new(slip * SLIP_BALL_TRAVEL, 0.0, 0.0),
                ),
                PartKind::FlapL | PartKind::FlapR => hinged(part, flap_surface),
                PartKind::AileronL => hinged(part, aileron(roll)),
                PartKind::AileronR => hinged(part, aileron(-roll)),
                PartKind::ElevatorL | PartKind::ElevatorR => hinged(part, elevator),
                PartKind::Rudder => hinged(part, yaw * RUDDER_ANGLE),
                PartKind::TurnPlane => needle(readouts.turn_bank_angle + shake(3.1) * 0.5),
            };
            let transform = (orientation_matrix * local).to_cols_array();
            let sweep = (part.kind == PartKind::Propeller).then_some(Sweep { axis: [0.0, 0.0, 1.0], angle: -propeller.turned });
            out.push(AssetInstance { sweep, ..AssetInstance::new(part.mesh_id, transform) });
        }
    }
}

impl PartKind {
    /// Whether it never moves on the airframe.
    fn fixed(self) -> bool {
        matches!(self, Self::CockpitShell | Self::Panel | Self::Avionics | Self::Exterior | Self::Airframe)
    }
}

/// A nav light's colour, aviation red, green and white, or none for a part
/// that is no lamp's lens.
fn lamp_color(kind: PartKind) -> Option<[f32; 3]> {
    match kind {
        PartKind::NavLightL => Some([1.0, 0.08, 0.05]),
        PartKind::NavLightR => Some([0.1, 1.0, 0.35]),
        PartKind::NavLightTail => Some([1.0, 0.95, 0.85]),
        _ => None,
    }
}

fn needle_transform(pivot: Vec3, angle: f32) -> Mat4 {
    Mat4::from_translation(pivot) * Mat4::from_quat(Quat::from_rotation_z(angle))
}

/// The indirect light's voxels over the airframe, in metres: fine enough
/// for the cabin's floor, seats and panel to each hold their own light.
const BODY_VOXEL: f32 = 0.1;

/// How far past the top the propeller's mesh has its first blade, clockwise
/// from the cockpit: 38 degrees up from the right.
const BLADE_FROM_TOP: f32 = 52.0 * std::f32::consts::PI / 180.0;

/// Narrower than this, in metres, a triangle is one of the blade's edge faces.
const PROPELLER_EDGE: f32 = 0.012;

/// The materials of the spinner and hub stay this close to the propeller's
/// axis, in metres, and those of its blades reach past it.
const HUB_RADIUS: f32 = 0.14;

/// The propeller's hub, which looks alike however it stands, or its blades,
/// which blur, with their edges shaded as rounded. Exported, an edge
/// is a flat face thinner than a pixel: when it faces the sun's reflection it
/// lights up whole, and a glossy blade drew a dotted white line along it. A
/// real edge is rounded, its normal sweeping from one face's to the other's,
/// so the glint is a thin line that fades out on either side. Each edge face's
/// corners take the mean normal of every face meeting there; across the face
/// the normal then sweeps as a rounded edge's does, and the shading's specular
/// antialiasing widens the highlight by that sweep. The broad faces keep
/// their own normals. Loaded apart from the shared cache, so it is this mesh's
/// only owner and can change before upload.
fn propeller(dir: &Path, stem: &str, hub: bool) -> Result<std::rc::Rc<cheet_scene::cheetmesh::CheetMesh>, String> {
    let mesh = Assets::new(dir).mesh(stem)?;
    let mut mesh = std::rc::Rc::try_unwrap(mesh).map_err(|_| format!("{stem}: shared before its edges were rounded"))?;
    let mut reach = vec![0f32; mesh.materials.len()];
    for vertex in &mesh.vertices {
        let reach = &mut reach[vertex.material as usize];
        *reach = reach.max(vertex.position[0].hypot(vertex.position[1]));
    }
    mesh.keep(|material| (reach[material] < HUB_RADIUS) == hub);
    let key = |p: [f32; 3]| p.map(|v| (v * 10_000.0).round() as i64);
    let corners = |mesh: &cheet_scene::cheetmesh::CheetMesh, t: usize| {
        [0, 1, 2].map(|k| Vec3::from_array(mesh.vertices[mesh.indices[t * 3 + k] as usize].position))
    };
    // Each corner's mean normal over the faces meeting there, area-weighted.
    let mut meeting: std::collections::HashMap<[i64; 3], Vec3> = std::collections::HashMap::new();
    let triangles = mesh.indices.len() / 3;
    for t in 0..triangles {
        let [a, b, c] = corners(&mesh, t);
        let face = (b - a).cross(c - a);
        for p in [a, b, c] {
            *meeting.entry(key(p.to_array())).or_insert(Vec3::ZERO) += face;
        }
    }
    let mut rounded = 0;
    for t in 0..triangles {
        let [a, b, c] = corners(&mesh, t);
        let area2 = (b - a).cross(c - a).length();
        let longest = (b - a).length().max((c - b).length()).max((a - c).length());
        if longest <= 0.0 || area2 / longest > PROPELLER_EDGE {
            continue;
        }
        rounded += 1;
        // Corners of their own, so the broad faces sharing them keep theirs.
        for k in 0..3 {
            let mut vertex = mesh.vertices[mesh.indices[t * 3 + k] as usize];
            let mean = meeting[&key(vertex.position)].normalize_or_zero();
            let own = Vec3::from_array(vertex.normal);
            if mean != Vec3::ZERO && mean.dot(own) > 0.0 {
                vertex.normal = mean.to_array();
            }
            mesh.indices[t * 3 + k] = mesh.vertices.len() as u32;
            mesh.vertices.push(vertex);
        }
    }
    if std::env::var_os("PROPELLER_DEBUG").is_some() {
        eprintln!("{stem}: {rounded} of {triangles} triangles shaded as rounded edges");
    }
    Ok(std::rc::Rc::new(mesh))
}