//! Loaded cockpit part meshes and their live control-driven transforms.
//!
//! Each part is an individual `.cheetmesh` file referenced by name from
//! `aircraft.json` in the asset directory. Parts are authored around their
//! pivot origin in a right-handed Y-up meter space where the pilot eye is
//! `(0, 0, 0)` and the nose points along `-Z`; [`PartSpec::pivot`] places each
//! pivot in that cockpit-local space.

use crate::geometry::{needle_vibration, PLUNGER_TRAVEL, RUDDER_PEDAL_TRAVEL};
use crate::instruments::GaugeReadouts;
use cheet_renderer::{AssetInstance, Renderer};
use cheet_scene::Assets;
use flight_core::{ControlInput, Instruments};
use glam::{Mat4, Quat, Vec3};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

/// One mesh part in an aircraft asset directory.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, Default)]
pub struct PartSpec {
    /// `.cheetmesh` file stem (or file name including `.cheetmesh`).
    pub mesh: String,
    /// Pivot in cockpit-local meters (pilot eye origin, Y up, nose `-Z`).
    #[serde(default)]
    pub pivot: [f32; 3],
}

/// Declarative listing of the parts that make up the Cessna 172 cockpit.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, Default)]
pub struct AircraftManifest {
    pub cockpit_shell: Option<PartSpec>,
    pub exterior: Option<PartSpec>,
    pub propeller: Option<PartSpec>,
    pub yoke_l: Option<PartSpec>,
    pub yoke_r: Option<PartSpec>,
    pub throttle: Option<PartSpec>,
    pub mixture: Option<PartSpec>,
    pub flaps: Option<PartSpec>,
    pub trim_wheel: Option<PartSpec>,
    pub pedals_l: Option<PartSpec>,
    pub pedals_r: Option<PartSpec>,
    pub needle_asi: Option<PartSpec>,
    pub needle_alt: Option<PartSpec>,
    pub needle_vsi: Option<PartSpec>,
    pub needle_tach: Option<PartSpec>,
    pub needle_hdg: Option<PartSpec>,
    pub att_ball: Option<PartSpec>,
    pub turn_plane: Option<PartSpec>,
}

/// Yoke column travel per unit of pitch input, matching the greybox.
const YOKE_PITCH_TRAVEL: f32 = 0.055;
/// Yoke roll rotation in radians per unit of roll input, matching the greybox.
const YOKE_ROLL_ANGLE: f32 = 1.15;
/// Flap lever rotation in radians per detent (0..=3).
const FLAP_DETENT_ANGLE: f32 = 0.24;
/// Slip-ball lateral travel in meters at full deflection.
const SLIP_BALL_TRAVEL: f32 = 0.009;

static NEXT_MESH_ID: AtomicU32 = AtomicU32::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PartKind {
    CockpitShell,
    Exterior,
    Propeller,
    YokeL,
    YokeR,
    Throttle,
    Mixture,
    Flaps,
    TrimWheel,
    PedalsL,
    PedalsR,
    NeedleAsi,
    NeedleAlt,
    NeedleVsi,
    NeedleTach,
    NeedleHdg,
    AttBall,
    TurnPlane,
}

struct LoadedPart {
    kind: PartKind,
    mesh_id: u32,
    pivot: Vec3,
}

/// The part meshes loaded from an asset directory and registered with a renderer.
#[derive(Default)]
pub struct AircraftModelSet {
    parts: Vec<LoadedPart>,
}

impl AircraftModelSet {
    /// Loads `aircraft.json` from `dir` if both exist and registers every part
    /// whose `.cheetmesh` file is present. A missing directory or manifest
    /// yields an empty set so the greybox cockpit keeps working.
    pub fn load_from_dir(dir: &Path, renderer: &mut Renderer) -> Result<Self, String> {
        let manifest_path = dir.join("aircraft.json");
        if !dir.is_dir() || !manifest_path.is_file() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
        let manifest: AircraftManifest = serde_json::from_str(&text)
            .map_err(|e| format!("{}: {e}", manifest_path.display()))?;

        let slots = [
            (PartKind::CockpitShell, &manifest.cockpit_shell),
            (PartKind::Exterior, &manifest.exterior),
            (PartKind::Propeller, &manifest.propeller),
            (PartKind::YokeL, &manifest.yoke_l),
            (PartKind::YokeR, &manifest.yoke_r),
            (PartKind::Throttle, &manifest.throttle),
            (PartKind::Mixture, &manifest.mixture),
            (PartKind::Flaps, &manifest.flaps),
            (PartKind::TrimWheel, &manifest.trim_wheel),
            (PartKind::PedalsL, &manifest.pedals_l),
            (PartKind::PedalsR, &manifest.pedals_r),
            (PartKind::NeedleAsi, &manifest.needle_asi),
            (PartKind::NeedleAlt, &manifest.needle_alt),
            (PartKind::NeedleVsi, &manifest.needle_vsi),
            (PartKind::NeedleTach, &manifest.needle_tach),
            (PartKind::NeedleHdg, &manifest.needle_hdg),
            (PartKind::AttBall, &manifest.att_ball),
            (PartKind::TurnPlane, &manifest.turn_plane),
        ];

        let mut assets = Assets::new(dir);
        let mut parts = Vec::new();
        for (kind, spec) in slots {
            let Some(spec) = spec else { continue };
            let stem = spec.mesh.strip_suffix(".cheetmesh").unwrap_or(&spec.mesh);
            let path = dir.join(format!("{stem}.cheetmesh"));
            if !path.is_file() {
                continue;
            }
            let mesh = assets.mesh(stem)?;
            let uploaded = mesh
                .upload(renderer)
                .map_err(|e| format!("{}: {e}", spec.mesh))?;
            let mesh_id = NEXT_MESH_ID.fetch_add(1, Ordering::Relaxed);
            renderer.set_instance_mesh(mesh_id, uploaded)?;
            parts.push(LoadedPart {
                kind,
                mesh_id,
                pivot: Vec3::from_array(spec.pivot),
            });
        }
        Ok(Self { parts })
    }

    /// Whether a cockpit shell mesh was configured, present, and loaded.
    pub fn has_cockpit_shell(&self) -> bool {
        self.parts.iter().any(|part| part.kind == PartKind::CockpitShell)
    }

    /// Appends one live `AssetInstance` per loaded part, oriented by the
    /// aircraft's world orientation and posed from the current controls and
    /// instrument readings.
    pub fn build_instances(
        &self,
        orientation: Quat,
        controls: &ControlInput,
        instruments: &Instruments,
        elapsed_s: f32,
        rpm: f32,
        out: &mut Vec<AssetInstance>,
    ) {
        let readouts = GaugeReadouts::from_instruments(instruments, rpm);
        let asiv = needle_vibration(elapsed_s, rpm, 0.0);
        let altv = needle_vibration(elapsed_s, rpm, 2.3);
        let turnv = needle_vibration(elapsed_s, rpm, 3.1);
        let hdgv = needle_vibration(elapsed_s, rpm, 4.2);
        let vsiv = needle_vibration(elapsed_s, rpm, 5.0);
        let tachv = needle_vibration(elapsed_s, rpm, 0.5);

        let pitch = controls.pitch.clamp(-1.0, 1.0);
        let roll = controls.roll.clamp(-1.0, 1.0);
        let yaw = controls.yaw.clamp(-1.0, 1.0);
        let throttle = controls.throttle.clamp(0.0, 1.0);
        let mixture = controls.mixture.clamp(0.0, 1.0);
        let flap_angle = controls.flaps.min(3) as f32 * FLAP_DETENT_ANGLE;
        let trim_angle = controls.trim.clamp(-1.0, 1.0) * std::f32::consts::TAU * 2.0;
        let slip = readouts.slip_ball;

        let orientation_matrix = Mat4::from_quat(orientation);
        for part in &self.parts {
            let local = match part.kind {
                PartKind::CockpitShell | PartKind::Exterior => Mat4::from_translation(part.pivot),
                PartKind::Propeller => {
                    let angle = elapsed_s * (rpm.max(0.0) / 60.0) * std::f32::consts::TAU;
                    Mat4::from_translation(part.pivot) * Mat4::from_quat(Quat::from_rotation_z(angle))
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
                PartKind::NeedleAsi => needle_transform(
                    part.pivot,
                    -(readouts.airspeed_angle + asiv),
                ),
                PartKind::NeedleAlt => needle_transform(
                    part.pivot,
                    -(readouts.altimeter_hundreds_angle + altv),
                ),
                PartKind::NeedleVsi => {
                    needle_transform(part.pivot, -(readouts.vsi_angle + vsiv))
                }
                PartKind::NeedleTach => {
                    needle_transform(part.pivot, -(readouts.tach_angle + tachv * 1.6))
                }
                PartKind::NeedleHdg => {
                    let angle = readouts.heading_card_angle + hdgv;
                    Mat4::from_translation(part.pivot)
                        * Mat4::from_quat(Quat::from_rotation_z(angle))
                }
                PartKind::AttBall => Mat4::from_translation(
                    part.pivot + Vec3::new(slip * SLIP_BALL_TRAVEL, 0.0, 0.0),
                ),
                PartKind::TurnPlane => {
                    let bank = readouts.turn_bank_angle + turnv * 0.5;
                    Mat4::from_translation(part.pivot)
                        * Mat4::from_quat(Quat::from_rotation_z(-bank))
                }
            };
            let transform = (orientation_matrix * local).to_cols_array();
            out.push(AssetInstance::new(part.mesh_id, transform));
        }
    }
}

fn needle_transform(pivot: Vec3, angle: f32) -> Mat4 {
    Mat4::from_translation(pivot) * Mat4::from_quat(Quat::from_rotation_z(angle))
}
