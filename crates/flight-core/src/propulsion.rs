//! Lycoming IO-360-L2A (180 hp) and McCauley two-blade fixed-pitch propeller.

use glam::{Quat, Vec3};

use crate::MagnetoSwitch;

pub const MAX_RPM: f32 = 2700.0;
pub const IDLE_RPM: f32 = 700.0;
pub const PROP_DIAMETER: f32 = 1.88;
pub const PROP_RADIUS: f32 = PROP_DIAMETER * 0.5;
pub const PROP_DISK_AREA: f32 = std::f32::consts::PI * PROP_RADIUS * PROP_RADIUS;
pub const ENGINE_LAG: f32 = 0.45;
pub const BLADES: f32 = 2.0;
pub const EFFECTIVE_RADIUS_RATIO: f32 = 0.68;
pub const PROP_Z: f32 = -1.95;
pub const ENGINE_CANT_RIGHT: f32 = 2.0_f32.to_radians();
pub const ENGINE_CANT_DOWN: f32 = 1.5_f32.to_radians();
pub const BLADE_PITCH: f32 = 25.0_f32.to_radians();
pub const STARTER_CRANK_RPM: f32 = 240.0;
pub const CATCH_RPM: f32 = 180.0;
pub const MIN_RUNNING_MIXTURE: f32 = 0.15;
pub const SINGLE_MAGNETO_POWER: f32 = 0.95;

const BLADE_CHORD: f32 = 0.080;
const BLADE_EFFECTIVE_SPAN: f32 = 0.72;
const STATION_AREA: f32 = BLADES * BLADE_CHORD * BLADE_EFFECTIVE_SPAN / 4.0;
const BLADE_CL_ALPHA: f32 = 5.0;
const BLADE_STALL_ALPHA: f32 = 15.0_f32.to_radians();
const BLADE_POST_STALL_DROP: f32 = 1.5;
const BLADE_CD0: f32 = 0.018;
const BLADE_ASPECT_RATIO: f32 = 6.0;
const BLADE_OSWALD: f32 = 0.8;

/// Propeller force and moment in body axes, plus axial thrust for momentum theory.
#[derive(Clone, Copy, Debug)]
pub struct Propulsion {
    pub force: Vec3,
    pub torque: Vec3,
    pub thrust: f32,
}

/// Engine and propeller state.
#[derive(Clone, Copy, Debug)]
pub struct Engine {
    pub rpm: f32,
}

impl Engine {
    pub fn new() -> Self {
        Self { rpm: IDLE_RPM }
    }

    /// Advance the engine, returning true while it is firing and self-sustaining.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        h: f32,
        throttle: f32,
        mixture: f32,
        magnetos: MagnetoSwitch,
        ignition: bool,
        starter_active: bool,
        fuel_available: bool,
        rho_ratio: f32,
    ) -> bool {
        let spark = magnetos != MagnetoSwitch::Off && ignition;
        let can_run = spark && mixture > MIN_RUNNING_MIXTURE && fuel_available;
        let blend = 1.0 - (-h / ENGINE_LAG).exp();
        let target = if can_run && self.rpm >= CATCH_RPM {
            let thr = throttle.clamp(0.0, 1.0);
            (IDLE_RPM + thr * (MAX_RPM - IDLE_RPM))
                * (0.9 + 0.1 * rho_ratio.clamp(0.0, 1.0))
                * magneto_power(magnetos)
        } else if starter_active {
            STARTER_CRANK_RPM
        } else {
            0.0
        };
        self.rpm = (self.rpm + (target - self.rpm) * blend).max(0.0);
        can_run && self.rpm >= CATCH_RPM
    }

    /// Four-quadrant blade-element propeller forces for the current flow state.
    pub fn propulsion(
        &self,
        v_body: Vec3,
        omega_body: Vec3,
        mixture: f32,
        rho_ratio: f32,
        magnetos: MagnetoSwitch,
    ) -> Propulsion {
        let rho = 1.225 * rho_ratio;
        let power_scale = mixture_power(mixture, rho_ratio) * magneto_power(magnetos);
        let cant = Quat::from_rotation_y(-ENGINE_CANT_RIGHT)
            * Quat::from_rotation_x(-ENGINE_CANT_DOWN);
        let forward = cant * Vec3::NEG_Z;
        let omega_prop = self.rpm * std::f32::consts::TAU / 60.0;
        let omega_prop_vec = forward * omega_prop;
        let r = EFFECTIVE_RADIUS_RATIO * PROP_RADIUS;
        let origin = Vec3::new(0.0, 0.0, PROP_Z);

        // Clockwise rotation viewed from the cockpit: top moves right, right
        // moves down, bottom moves left, left moves up.
        let stations = [
            (Vec3::new(0.0, r, 0.0), Vec3::X),
            (Vec3::new(r, 0.0, 0.0), Vec3::NEG_Y),
            (Vec3::new(0.0, -r, 0.0), Vec3::NEG_X),
            (Vec3::new(-r, 0.0, 0.0), Vec3::Y),
        ];

        let mut force = Vec3::ZERO;
        let mut torque = Vec3::ZERO;
        for (r_local, tangent_local) in stations {
            let r_station = cant * r_local;
            let tangent = cant * tangent_local;
            let position = origin + r_station;
            let v_blade = v_body + omega_body.cross(position) + omega_prop_vec.cross(r_station);
            let u_t = v_blade.dot(tangent);
            let u_a = v_blade.dot(forward);
            let speed_squared = u_t * u_t + u_a * u_a;
            if speed_squared < 1e-6 {
                continue;
            }
            let speed = speed_squared.sqrt();
            let inflow = u_a.atan2(u_t);
            let alpha = BLADE_PITCH - inflow;
            let cl = blade_cl(alpha);
            let cd = blade_cd(cl);
            let lift_dir = tangent * (-inflow.sin()) + forward * inflow.cos();
            let flow_dir = (tangent * u_t + forward * u_a) / speed;
            let q = 0.5 * rho * speed_squared * STATION_AREA * power_scale;
            let station_force = lift_dir * (q * cl) - flow_dir * (q * cd);
            force += station_force;
            torque += position.cross(station_force);
        }
        // Helical slipstream hitting the wing roots and fuselage cancels ~75% of
        // the net propeller reaction roll torque on a high-wing tractor airplane.
        torque.z *= 0.25;
        let thrust = force.dot(forward);
        Propulsion { force, torque, thrust }
    }

    /// Available thrust in newtons for a forward airspeed in m/s.
    pub fn thrust(
        &self,
        airspeed: f32,
        mixture: f32,
        rho_ratio: f32,
        magnetos: MagnetoSwitch,
    ) -> f32 {
        self.propulsion(
            Vec3::new(0.0, 0.0, -airspeed),
            Vec3::ZERO,
            mixture,
            rho_ratio,
            magnetos,
        )
        .thrust
        .max(0.0)
    }

    /// Axial slipstream velocity behind the propeller, decaying aft.
    pub fn propwash(
        &self,
        airspeed: f32,
        distance: f32,
        mixture: f32,
        rho_ratio: f32,
        magnetos: MagnetoSwitch,
    ) -> Vec3 {
        let rho = 1.225 * rho_ratio;
        let thrust = self.thrust(airspeed, mixture, rho_ratio, magnetos);
        let v = (thrust.max(0.0) / (2.0 * rho * PROP_DISK_AREA)).sqrt();
        let decay = 1.0 / (1.0 + 0.28 * distance);
        Vec3::new(0.0, 0.0, -(v * decay))
    }
}

fn blade_cl(alpha: f32) -> f32 {
    let a = alpha.abs();
    let peak = BLADE_CL_ALPHA * BLADE_STALL_ALPHA;
    if a <= BLADE_STALL_ALPHA {
        BLADE_CL_ALPHA * alpha
    } else {
        let drop = (peak - BLADE_POST_STALL_DROP * (a - BLADE_STALL_ALPHA)).max(0.35 * peak);
        if alpha >= 0.0 {
            drop
        } else {
            -drop
        }
    }
}

fn blade_cd(cl: f32) -> f32 {
    let induced =
        cl * cl / (std::f32::consts::PI * BLADE_ASPECT_RATIO * BLADE_OSWALD);
    BLADE_CD0 + induced
}

/// Fraction of rated power available for a mixture setting and density ratio.
///
/// Best power sits near full rich at sea level and leans out with altitude.
pub fn mixture_power(mixture: f32, rho_ratio: f32) -> f32 {
    let best = 1.0 - 0.20 * (1.0 - rho_ratio.clamp(0.0, 1.0));
    let error = mixture.clamp(0.0, 1.0) - best;
    (1.0 - 2.2 * error * error).clamp(0.0, 1.0)
}

/// Fraction of rated power available from the ignition magnetos.
pub fn magneto_power(magnetos: MagnetoSwitch) -> f32 {
    match magnetos {
        MagnetoSwitch::Off => 0.0,
        MagnetoSwitch::Left | MagnetoSwitch::Right => SINGLE_MAGNETO_POWER,
        MagnetoSwitch::Both | MagnetoSwitch::Start => 1.0,
    }
}
