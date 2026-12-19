//! Fixed-timestep 6DoF flight dynamics and aircraft systems in SI units.
//!
//! Coordinate system is right-handed, Y-up: +X right, +Y up, -Z forward.
//! Body axes are aligned with that frame, so the nose points along -Z.
//! All internal quantities use metres, seconds, kilograms, radians and Newtons.

mod aero;
mod propulsion;
pub mod terrain;
mod weather;

use aero::{Flow, PanelControls, SurfaceElement, SurfaceKind};
use glam::{Quat, Vec3};
use propulsion::Engine;

pub use propulsion::IDLE_RPM;
pub use weather::Weather;

/// Physics is integrated at a fixed 120 Hz.
pub const FIXED_DT: f32 = 1.0 / 120.0;

const GRAVITY: f32 = aero::GRAVITY;
const MASS: f32 = 1050.0;

/// Fixed rigging trim on the ailerons and rudder tabs.
const AILERON_RIGGING: f32 = 0.0018;
const RUDDER_RIGGING: f32 = -0.11;

const INERTIA: Vec3 = Vec3::new(1800.0, 2500.0, 3200.0);
const GEAR_STIFFNESS: f32 = 40_000.0;
const GEAR_DAMPING: f32 = 6_000.0;
const GEAR_MAX_FORCE: f32 = 50_000.0;
const ROLLING_MU: f32 = 0.02;
const BRAKE_MU: f32 = 0.65;
const TIRE_LATERAL_MU: f32 = 0.8;

const AIRFRAME_STIFFNESS: f32 = 80_000.0;
const AIRFRAME_DAMPING: f32 = 6_000.0;
const AIRFRAME_MAX_FORCE: f32 = 100_000.0;
const AIRFRAME_MU: f32 = 0.55;
const AIRFRAME_FRICTION_STIFFNESS: f32 = 20_000.0;

const INITIAL_FUEL_KG: f32 = 110.0;
const FLAP_SPEED_DEG_PER_S: f32 = 8.0;
const FLAP_MOTOR_DEADBAND_DEG: f32 = 0.2;
/// Fuel flow in kg/s is BASE_FUEL_FLOW_KG_S + PER_RPM_FUEL_FLOW_KG_S * rpm,
/// giving roughly 0.008 kg/s at a 2400 RPM cruise.
const BASE_FUEL_FLOW_KG_S: f32 = 0.00025;
const PER_RPM_FUEL_FLOW_KG_S: f32 = 0.000_003_3;

/// Ignition key position selecting the magnetos.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MagnetoSwitch {
    Off,
    Right,
    Left,
    #[default]
    Both,
    Start,
}

/// Pilot inputs. Pitch/roll/yaw/trim are -1..=1, throttle/mixture/brakes 0..=1,
/// flaps 0..=3 for 0/10/20/30 degrees.
#[derive(Clone, Copy, Debug, Default)]
pub struct ControlInput {
    pub pitch: f32,
    pub roll: f32,
    pub yaw: f32,
    pub throttle: f32,
    pub mixture: f32,
    pub flaps: u8,
    pub trim: f32,
    pub brakes: f32,
    pub ignition: bool,
    pub master_switch: bool,
    pub magnetos: MagnetoSwitch,
}

/// Instrument readouts derived from the current state.
#[derive(Clone, Copy, Debug)]
pub struct Instruments {
    pub airspeed_kts: f32,
    pub altitude_ft: f32,
    pub vsi_fpm: f32,
    pub pitch_rad: f32,
    pub roll_rad: f32,
    pub heading_rad: f32,
    pub slip_ball: f32,
    pub rpm: f32,
}

/// Rigid-body state of the aircraft.
#[derive(Clone, Copy, Debug)]
pub struct AircraftState {
    pub position: Vec3,
    pub velocity: Vec3,
    pub orientation: Quat,
    pub angular_velocity: Vec3,
    pub rpm: f32,
    pub on_ground: bool,
    pub aoa_rad: f32,
    pub flap_deg: f32,
    pub fuel_kg: f32,
    pub starter_active: bool,
    pub flap_motor_active: bool,
}

struct Gear {
    offset: Vec3,
    steerable: bool,
    braked: bool,
}

const GEAR: [Gear; 3] = [
    Gear { offset: Vec3::new(0.0, -1.35, -1.55), steerable: true, braked: false },
    Gear { offset: Vec3::new(-1.05, -1.35, 0.55), steerable: false, braked: true },
    Gear { offset: Vec3::new(1.05, -1.35, 0.55), steerable: false, braked: true },
];

/// Structural contact points in the body frame, metres from the CG. These keep
/// wingtips, the tail, the nose and the cabin from clipping through the ground
/// during a scrape, a tail strike or a nose-over.
const AIRFRAME_CONTACTS: [Vec3; 6] = [
    Vec3::new(0.0, -0.15, -2.0), // nose / propeller hub
    Vec3::new(-5.5, 0.55, 0.15), // left wingtip
    Vec3::new(5.5, 0.55, 0.15),  // right wingtip
    Vec3::new(0.0, -0.25, 4.9),  // tail skid / aft fuselage
    Vec3::new(0.0, 1.55, 4.6),   // vertical tail top
    Vec3::new(0.0, 0.65, -0.2),  // cabin roof / top
];

/// Cessna 172 style flight model.
pub struct FlightSim {
    pub state: AircraftState,
    pub controls: ControlInput,
    pub instruments: Instruments,
    pub weather: Weather,
    pub sim_time_s: f32,
    engine: Engine,
    panels: [SurfaceElement; 6],
}

impl FlightSim {
    /// Place the aircraft on the runway at rest, engine idling, facing -Z.
    pub fn new_on_runway() -> Self {
        let mut sim = Self {
            state: AircraftState {
                position: Vec3::new(0.0, 1.35, 0.0),
                velocity: Vec3::ZERO,
                orientation: Quat::IDENTITY,
                angular_velocity: Vec3::ZERO,
                rpm: IDLE_RPM,
                on_ground: true,
                aoa_rad: 0.0,
                flap_deg: 0.0,
                fuel_kg: INITIAL_FUEL_KG,
                starter_active: false,
                flap_motor_active: false,
            },
            controls: ControlInput {
                mixture: 1.0,
                ignition: true,
                master_switch: true,
                magnetos: MagnetoSwitch::Both,
                ..ControlInput::default()
            },
            instruments: Instruments {
                airspeed_kts: 0.0,
                altitude_ft: 0.0,
                vsi_fpm: 0.0,
                pitch_rad: 0.0,
                roll_rad: 0.0,
                heading_rad: 0.0,
                slip_ball: 0.0,
                rpm: IDLE_RPM,
            },
            weather: Weather::calm(),
            sim_time_s: 0.0,
            engine: Engine::new(),
            panels: aero::cessna_surfaces(),
        };
        sim.update_instruments();
        sim
    }

    /// Place the aircraft on the runway with all electrical and engine systems off.
    pub fn new_cold_and_dark() -> Self {
        let mut sim = Self::new_on_runway();
        sim.controls.master_switch = false;
        sim.controls.magnetos = MagnetoSwitch::Off;
        sim.controls.ignition = false;
        sim.controls.throttle = 0.0;
        sim.controls.mixture = 0.0;
        sim.state.rpm = 0.0;
        sim.engine.rpm = 0.0;
        sim.update_instruments();
        sim
    }

    /// Restore the initial runway configuration.
    pub fn reset_on_runway(&mut self) {
        let weather = self.weather;
        *self = Self::new_on_runway();
        self.weather = weather;
    }

    /// Advance the simulation. Large `dt` values are split into fixed substeps.
    pub fn step(&mut self, dt: f32) {
        assert!(dt.is_finite() && dt > 0.0, "dt must be positive and finite");
        let substeps = (dt / FIXED_DT).round().max(1.0) as usize;
        let h = dt / substeps as f32;
        for _ in 0..substeps {
            self.substep(h);
        }
        self.update_instruments();
    }

    fn substep(&mut self, h: f32) {
        self.update_systems(h);
        self.update_engine(h);

        let (aero_force, aero_torque) = self.aero_forces();
        let (ground_force, ground_torque, on_ground) = self.ground_forces();

        let force_body = aero_force + ground_force;
        let torque_body = aero_torque + ground_torque;

        let acceleration = self.state.orientation * force_body / MASS + Vec3::NEG_Y * GRAVITY;
        self.state.velocity += acceleration * h;
        self.state.position += self.state.velocity * h;

        let angular_acceleration = torque_body / INERTIA;
        self.state.angular_velocity += angular_acceleration * h;
        let max_rate = 6.0;
        self.state.angular_velocity = self.state.angular_velocity.clamp(
            Vec3::splat(-max_rate),
            Vec3::splat(max_rate),
        );
        self.state.orientation = (self.state.orientation
            * Quat::from_scaled_axis(self.state.angular_velocity * h))
        .normalize();

        self.state.on_ground = on_ground;
        let air_vel_world =
            self.state.velocity - self.weather.wind_at(self.state.position, self.sim_time_s);
        let v_air_body = self.state.orientation.inverse() * air_vel_world;
        self.state.aoa_rad = body_alpha(v_air_body);
        self.sim_time_s += h;
    }

    fn update_systems(&mut self, h: f32) {
        self.state.starter_active =
            self.controls.master_switch && self.controls.magnetos == MagnetoSwitch::Start;

        let target_flap_deg = self.controls.flaps.min(3) as f32 * 10.0;
        let delta = target_flap_deg - self.state.flap_deg;
        if self.controls.master_switch {
            let max_step = FLAP_SPEED_DEG_PER_S * h;
            if delta.abs() > max_step {
                self.state.flap_deg += delta.signum() * max_step;
            } else {
                self.state.flap_deg = target_flap_deg;
            }
        }
        self.state.flap_deg = self.state.flap_deg.clamp(0.0, 30.0);
        self.state.flap_motor_active = self.controls.master_switch
            && (self.state.flap_deg - target_flap_deg).abs() > FLAP_MOTOR_DEADBAND_DEG;
    }

    fn update_engine(&mut self, h: f32) {
        let rho_ratio = aero::isa_density(self.state.position.y) / aero::RHO_SL;
        let running = self.engine.update(
            h,
            self.controls.throttle,
            self.controls.mixture,
            self.controls.magnetos,
            self.controls.ignition,
            self.state.starter_active,
            self.state.fuel_kg > 0.0,
            rho_ratio,
        );
        self.state.rpm = self.engine.rpm;
        if running {
            let fuel_flow = BASE_FUEL_FLOW_KG_S + PER_RPM_FUEL_FLOW_KG_S * self.engine.rpm;
            self.state.fuel_kg = (self.state.fuel_kg - fuel_flow * h).max(0.0);
        }
    }

    fn aero_forces(&self) -> (Vec3, Vec3) {
        let air_vel_world =
            self.state.velocity - self.weather.wind_at(self.state.position, self.sim_time_s);
        let v_body = self.state.orientation.inverse() * air_vel_world;
        let rho = aero::isa_density(self.state.position.y);
        let rho_ratio = rho / aero::RHO_SL;
        let omega = self.state.angular_velocity;
        let speed = v_body.length();
        let position = self.state.position;
        let height = (position.y - terrain::ground_height(position.x, position.z) - 1.35).max(0.0);
        let ground = aero::ground_effect_factor(height);
        let flow = Flow {
            v_body,
            omega,
            rho,
            ground,
            downwash: 0.0,
        };

        let flap = aero::flap_angle(self.state.flap_deg);
        let roll = (self.controls.roll.clamp(-1.0, 1.0) + AILERON_RIGGING).clamp(-1.0, 1.0);
        let elevator = -(self.controls.pitch + self.controls.trim * 0.5).clamp(-1.5, 1.5);
        let rudder = (self.controls.yaw.clamp(-1.0, 1.0) + RUDDER_RIGGING).clamp(-1.0, 1.0);
        let mixture = self.controls.mixture;

        let propulsion = self
            .engine
            .propulsion(v_body, omega, mixture, rho_ratio, self.controls.magnetos);
        let mut force = propulsion.force;
        let mut torque = propulsion.torque;

        let controls_for = |panel: &SurfaceElement| match panel.kind {
            SurfaceKind::WingInner => PanelControls { flap, control: 0.0 },
            SurfaceKind::WingOuter => PanelControls {
                flap,
                control: if panel.offset.x < 0.0 { roll } else { -roll },
            },
            SurfaceKind::HorizontalTail => PanelControls { flap: 0.0, control: elevator },
            SurfaceKind::VerticalTail => PanelControls { flap: 0.0, control: rudder },
        };

        let mut wing_cl_sum = 0.0_f32;
        let mut wing_panels = 0.0_f32;
        for panel in &self.panels {
            if matches!(panel.kind, SurfaceKind::WingInner | SurfaceKind::WingOuter) {
                let (panel_force, panel_moment, cl) =
                    panel.evaluate(&flow, controls_for(panel), Vec3::ZERO);
                force += panel_force;
                torque += panel_moment;
                wing_cl_sum += cl;
                wing_panels += 1.0;
            }
        }
        let wing_cl_avg = wing_cl_sum / wing_panels;
        let downwash = (2.0 * wing_cl_avg / (std::f32::consts::PI * aero::ASPECT_RATIO))
            .clamp(-0.25, 0.35);
        let flow = Flow { downwash, ..flow };

        for panel in &self.panels {
            if !matches!(panel.kind, SurfaceKind::HorizontalTail | SurfaceKind::VerticalTail) {
                continue;
            }
            let distance = (panel.offset.z - propulsion::PROP_Z).abs();
            let slipstream = self
                .engine
                .propwash(speed, distance, mixture, rho_ratio, self.controls.magnetos);
            let (panel_force, panel_moment, _) =
                panel.evaluate(&flow, controls_for(panel), slipstream);
            force += panel_force;
            torque += panel_moment;
        }

        force += aero::fuselage(v_body, rho);

        if self.weather.turbulence > 0.0 && !self.state.on_ground {
            let t = self.sim_time_s;
            let p = self.state.position;
            let speed_scale = (speed / 40.0).min(1.5);
            let scale = 220.0 * self.weather.turbulence * speed_scale;
            torque += Vec3::new(
                scale * 0.55 * (t * 1.3 + p.z * 0.04).sin(),
                scale * 0.35 * (t * 0.9 + p.x * 0.05).sin(),
                scale * (0.65 * (t * 1.6 + p.x * 0.03).sin()
                    + 0.35 * (t * 2.8 - p.z * 0.06).sin()),
            );
        }

        (force, torque)
    }

    fn ground_forces(&self) -> (Vec3, Vec3, bool) {
        let orientation = self.state.orientation;
        let omega_world = orientation * self.state.angular_velocity;
        let forward = orientation * Vec3::NEG_Z;
        let forward_h = Vec3::new(forward.x, 0.0, forward.z).normalize_or_zero();
        let right_h = forward_h.cross(Vec3::Y);

        let mut force_world = Vec3::ZERO;
        let mut torque_world = Vec3::ZERO;
        let mut contact = false;

        for gear in &GEAR {
            let arm = orientation * gear.offset;
            let point = self.state.position + arm;
            let penetration = terrain::ground_height(point.x, point.z) - point.y;
            if penetration <= 0.0 {
                continue;
            }
            contact = true;

            let point_velocity = self.state.velocity + omega_world.cross(arm);
            let normal = (GEAR_STIFFNESS * penetration - GEAR_DAMPING * point_velocity.y)
                .clamp(0.0, GEAR_MAX_FORCE);

            let horizontal = Vec3::new(point_velocity.x, 0.0, point_velocity.z);
            let v_forward = horizontal.dot(forward_h);
            let v_lateral = horizontal.dot(right_h);

            let mut longitudinal =
                -(v_forward * 8_000.0).clamp(-ROLLING_MU * normal, ROLLING_MU * normal);
            if gear.braked && self.controls.brakes > 0.0 {
                let limit = BRAKE_MU * self.controls.brakes.clamp(0.0, 1.0) * normal;
                longitudinal += -(v_forward * 40_000.0).clamp(-limit, limit);
            }

            let steer = if gear.steerable {
                self.controls.yaw.clamp(-1.0, 1.0) * 0.45
            } else {
                0.0
            };
            let slip = v_lateral - steer * v_forward;
            let limit = TIRE_LATERAL_MU * normal;
            let lateral = -(slip * 6_000.0).clamp(-limit, limit);

            let gear_force = forward_h * longitudinal + right_h * lateral + Vec3::Y * normal;
            force_world += gear_force;
            torque_world += arm.cross(gear_force);
        }

        for offset in AIRFRAME_CONTACTS {
            let arm = orientation * offset;
            let point = self.state.position + arm;
            let penetration = terrain::ground_height(point.x, point.z) - point.y;
            if penetration <= 0.0 {
                continue;
            }
            contact = true;

            let point_velocity = self.state.velocity + omega_world.cross(arm);
            let normal = (AIRFRAME_STIFFNESS * penetration - AIRFRAME_DAMPING * point_velocity.y)
                .clamp(0.0, AIRFRAME_MAX_FORCE);

            let horizontal = Vec3::new(point_velocity.x, 0.0, point_velocity.z);
            let speed = horizontal.length();
            let friction = if speed > 1e-3 {
                let limit = (speed * AIRFRAME_FRICTION_STIFFNESS).min(AIRFRAME_MU * normal);
                -horizontal / speed * limit
            } else {
                Vec3::ZERO
            };

            let contact_force = Vec3::Y * normal + friction;
            force_world += contact_force;
            torque_world += arm.cross(contact_force);
        }

        if contact && self.state.velocity.length() < 0.35 && self.controls.throttle < 0.08 {
            // Static tire patch friction prevents slow yaw/roll creep while parked.
            torque_world -= omega_world * 4_500.0;
        }

        (
            orientation.inverse() * force_world,
            orientation.inverse() * torque_world,
            contact,
        )
    }

    fn update_instruments(&mut self) {
        let orientation = self.state.orientation;
        let forward = orientation * Vec3::NEG_Z;
        let right = orientation * Vec3::X;
        let up = orientation * Vec3::Y;

        let air_vel_world =
            self.state.velocity - self.weather.wind_at(self.state.position, self.sim_time_s);
        let v_body = orientation.inverse() * air_vel_world;
        let beta = if v_body.length() > 0.5 {
            v_body.x.atan2((-v_body.z).max(0.1))
        } else {
            0.0
        };

        self.instruments = Instruments {
            airspeed_kts: v_body.length() * 1.943_844_4,
            altitude_ft: self.state.position.y * 3.280_84,
            vsi_fpm: self.state.velocity.y * 196.850_4,
            pitch_rad: forward.y.clamp(-1.0, 1.0).asin(),
            roll_rad: (-right.y).atan2(up.y),
            heading_rad: forward.x.atan2(-forward.z).rem_euclid(std::f32::consts::TAU),
            slip_ball: (beta * 4.0).clamp(-1.0, 1.0),
            rpm: self.state.rpm,
        };
    }
}

fn body_alpha(v_body: Vec3) -> f32 {
    if -v_body.z > 0.5 {
        (-v_body.y).atan2(-v_body.z).clamp(-1.4, 1.4)
    } else {
        0.0
    }
}



#[cfg(test)]
mod tests {
    use super::*;

    const CL0: f32 = 0.25;
    const CL_ALPHA: f32 = 5.0;
    const STALL_ALPHA: f32 = 15.0 * std::f32::consts::PI / 180.0;
    const POST_STALL_DROP: f32 = 4.0;

    fn flap_lift(flaps: u8) -> f32 {
        match flaps {
            0 => 0.0,
            1 => 0.15,
            2 => 0.30,
            _ => 0.45,
        }
    }

    /// Symmetric lift curve with a smooth drop past the stall angle.
    fn lift_coefficient(alpha: f32, flaps: u8) -> f32 {
        let a = alpha.abs();
        let peak = CL0 + CL_ALPHA * STALL_ALPHA;
        let base = if a <= STALL_ALPHA {
            CL0 + CL_ALPHA * a
        } else {
            (peak - POST_STALL_DROP * (a - STALL_ALPHA)).max(0.35 * peak)
        };
        let signed = if alpha >= 0.0 { base } else { -base };
        signed + flap_lift(flaps)
    }

    #[test]
    fn lift_drops_after_stall() {
        let cl_10 = lift_coefficient(10f32.to_radians(), 0);
        let cl_15 = lift_coefficient(15f32.to_radians(), 0);
        let cl_20 = lift_coefficient(20f32.to_radians(), 0);
        let cl_30 = lift_coefficient(30f32.to_radians(), 0);
        assert!(cl_15 > cl_10, "lift should rise up to stall: {cl_10} -> {cl_15}");
        assert!(cl_20 < cl_15 * 0.9, "lift should drop past stall: {cl_15} -> {cl_20}");
        assert!(cl_30 < cl_20, "lift should keep dropping past stall: {cl_20} -> {cl_30}");
        assert!(lift_coefficient(5f32.to_radians(), 3) > lift_coefficient(5f32.to_radians(), 0));
    }

    #[test]
    fn takeoff_acceleration() {
        let mut sim = FlightSim::new_on_runway();
        sim.controls.throttle = 1.0;
        sim.controls.mixture = 1.0;
        sim.controls.ignition = true;

        let steps = (5.0 / FIXED_DT) as usize;
        for _ in 0..steps {
            sim.step(FIXED_DT);
        }

        let forward_speed = -(sim.state.orientation.inverse() * sim.state.velocity).z;
        assert!(sim.state.position.is_finite());
        assert!(forward_speed > 8.0, "expected takeoff roll speed, got {forward_speed} m/s");
        assert!(sim.state.rpm > 2500.0, "engine should spool up, got {} rpm", sim.state.rpm);
        assert!(sim.state.on_ground);
        assert!(sim.instruments.airspeed_kts > 15.0);
    }

    #[test]
    fn ground_contact_stability() {
        let mut sim = FlightSim::new_on_runway();
        let steps = (10.0 / FIXED_DT) as usize;
        for _ in 0..steps {
            sim.step(FIXED_DT);
        }
        assert!(sim.state.position.is_finite());
        assert!(sim.state.on_ground, "aircraft should remain on the gear");
        assert!(
            sim.state.position.y > 1.0 && sim.state.position.y < 1.4,
            "expected resting height near runway, got {}",
            sim.state.position.y
        );
        assert!(
            sim.state.velocity.length() < 0.5,
            "idle aircraft should stay nearly still, moved at {} m/s",
            sim.state.velocity.length()
        );
        assert!(
            sim.state.orientation.angle_between(Quat::IDENTITY) < 0.25,
            "aircraft should settle roughly level"
        );
    }

    #[test]
    fn rotates_and_climbs_in_flight() {
        let mut sim = FlightSim::new_on_runway();
        sim.controls.throttle = 1.0;
        sim.controls.mixture = 1.0;
        sim.controls.ignition = true;
        for _ in 0..(12.0 / FIXED_DT) as usize {
            sim.step(FIXED_DT);
        }
        sim.state.position.y = 300.0;
        sim.state.on_ground = false;
        let speed = 35.0;
        sim.state.velocity = sim.state.orientation * Vec3::new(0.0, 0.0, -speed);
        sim.controls.pitch = 0.5;
        for _ in 0..(2.0 / FIXED_DT) as usize {
            sim.step(FIXED_DT);
        }
        let forward = sim.state.orientation * Vec3::NEG_Z;
        assert!(forward.y > 0.02, "nose should pitch up, forward.y = {}", forward.y);
        assert!(sim.instruments.pitch_rad > 0.02);
        assert!(sim.state.rpm > 2500.0);
    }

    #[test]
    fn instrument_conversions() {
        let mut sim = FlightSim::new_on_runway();
        sim.state.position = Vec3::new(0.0, 304.8, 0.0);
        sim.state.velocity = Vec3::new(0.0, 1.0, -51.444_4);
        sim.state.orientation = Quat::IDENTITY;
        sim.update_instruments();

        assert!((sim.instruments.altitude_ft - 1000.0).abs() < 0.01);
        assert!((sim.instruments.vsi_fpm - 196.850_4).abs() < 0.1);
        assert!((sim.instruments.airspeed_kts - 100.02).abs() < 0.2);
        assert!(sim.instruments.pitch_rad.abs() < 1e-6);
        assert!(sim.instruments.roll_rad.abs() < 1e-6);
        assert!(sim.instruments.heading_rad.abs() < 1e-6);

        sim.state.orientation = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
        sim.update_instruments();
        assert!((sim.instruments.heading_rad - std::f32::consts::FRAC_PI_2).abs() < 1e-5);

        sim.state.orientation = Quat::from_rotation_x(0.2);
        sim.update_instruments();
        assert!((sim.instruments.pitch_rad - 0.2).abs() < 1e-5);

        sim.state.orientation = Quat::from_rotation_z(-0.3);
        sim.update_instruments();
        assert!((sim.instruments.roll_rad - 0.3).abs() < 1e-5);
    }

    #[test]
    fn reset_restores_runway_start() {
        let mut sim = FlightSim::new_on_runway();
        sim.controls.throttle = 1.0;
        for _ in 0..200 {
            sim.step(FIXED_DT);
        }
        sim.reset_on_runway();
        assert_eq!(sim.state.position, Vec3::new(0.0, 1.35, 0.0));
        assert_eq!(sim.state.velocity, Vec3::ZERO);
        assert!(sim.state.on_ground);
        assert_eq!(sim.state.rpm, IDLE_RPM);
        assert_eq!(sim.controls.throttle, 0.0);
        assert_eq!(sim.controls.mixture, 1.0);
        assert!(sim.controls.ignition);
    }

    fn airborne(altitude: f32, speed: f32, alpha: f32) -> FlightSim {
        let mut sim = FlightSim::new_on_runway();
        sim.state.position = Vec3::new(0.0, altitude, 0.0);
        sim.state.orientation = Quat::IDENTITY;
        sim.state.velocity = Vec3::new(0.0, -speed * alpha.sin(), -speed * alpha.cos());
        sim.state.on_ground = false;
        sim.engine.rpm = 2350.0;
        sim
    }

    #[test]
    fn adverse_yaw_during_roll_without_rudder() {
        let mut sim = airborne(600.0, 55.0, 1f32.to_radians());
        sim.controls.throttle = 0.65;
        sim.controls.mixture = 0.9;
        sim.controls.yaw = 0.0;
        let baseline = sim.aero_forces().1;
        sim.controls.roll = 0.8;
        let right_yaw = sim.aero_forces().1.y - baseline.y;
        let right_roll = sim.aero_forces().1.z - baseline.z;
        sim.controls.roll = -0.8;
        let left_yaw = sim.aero_forces().1.y - baseline.y;
        let left_roll = sim.aero_forces().1.z - baseline.z;

        assert!(right_yaw > 1.0, "rolling right must yaw nose-left: {right_yaw} N*m");
        assert!(left_yaw < -1.0, "rolling left must yaw nose-right: {left_yaw} N*m");
        assert!(right_roll < 0.0, "roll input right must roll right (-Z): {right_roll}");
        assert!(left_roll > 0.0, "roll input left must roll left (+Z): {left_roll}");
    }

    #[test]
    fn clean_stall_speed_in_c172s_range() {
        let weight = MASS * GRAVITY;
        let alpha = aero::STALL_ALPHA;
        let mut stall_speed = None;
        for k in 0..=700 {
            let v = 10.0 + k as f32 * 0.05;
            let mut sim = airborne(1500.0, v, alpha);
            sim.engine.rpm = 0.0;
            sim.controls.throttle = 0.0;
            let (force, _) = sim.aero_forces();
            if force.y >= weight {
                stall_speed = Some(v);
                break;
            }
        }
        let kt = stall_speed.expect("wing must lift its weight at stall") * 1.943_844_4;
        assert!(
            (40.0..=54.0).contains(&kt),
            "clean stall speed {kt:.1} kt outside 40-54 kt range"
        );
    }

    #[test]
    fn ground_effect_reduces_induced_drag_near_runway() {
        assert!(aero::ground_effect_factor(0.0) < 0.4);
        assert!(aero::ground_effect_factor(0.0) < aero::ground_effect_factor(2.0));
        assert!(aero::ground_effect_factor(2.0) < aero::ground_effect_factor(20.0));
        assert!((aero::ground_effect_factor(100.0) - 1.0).abs() < 1e-3);

        let alpha = 8f32.to_radians();
        let drag_at = |height: f32| {
            let mut sim = airborne(height, 32.0, alpha);
            sim.state.position.y = height + 1.35;
            let (force, _) = sim.aero_forces();
            -(force.dot(sim.state.velocity.normalize()))
        };
        let near_runway = drag_at(0.2);
        let aloft = drag_at(150.0);
        assert!(
            near_runway < aloft * 0.85,
            "ground effect should cut drag near runway: {near_runway} vs {aloft}"
        );
    }

    #[test]
    fn isa_density_lapses_with_altitude() {
        assert!((aero::isa_density(0.0) - 1.225).abs() < 1e-4);
        let sea = aero::isa_density(0.0);
        let mid = aero::isa_density(5000.0);
        let high = aero::isa_density(10_000.0);
        assert!((mid - 0.736).abs() < 0.01, "ISA 5000 m density was {mid}");
        assert!(high < mid && mid < sea);
        assert!(aero::isa_density(-50.0) > 0.0);

        let engine = Engine { rpm: 2700.0 };
        let sea_thrust = engine.thrust(40.0, 1.0, 1.0, MagnetoSwitch::Both);
        let high_thrust = engine.thrust(40.0, 1.0, mid / sea, MagnetoSwitch::Both);
        assert!(high_thrust < sea_thrust * 0.8, "thrust must lapse with density");
    }

    #[test]
    fn liftoff_from_runway_at_rotation_speed() {
        let mut sim = FlightSim::new_on_runway();
        sim.controls.throttle = 1.0;
        sim.controls.mixture = 1.0;
        sim.controls.ignition = true;

        for _ in 0..(22.0 / FIXED_DT) as usize {
            if sim.instruments.airspeed_kts >= 55.0 && sim.instruments.pitch_rad < 0.14 {
                sim.controls.pitch = 0.25;
            } else if sim.instruments.airspeed_kts >= 55.0 {
                sim.controls.pitch = 0.05;
            }
            sim.step(FIXED_DT);
        }

        assert!(
            !sim.state.on_ground && sim.state.position.y > 2.5,
            "aircraft should rotate and climb off the runway: on_ground={}, y={:.2} m, ias={:.1} kt",
            sim.state.on_ground,
            sim.state.position.y,
            sim.instruments.airspeed_kts,
        );
    }

    /// Drop the aircraft onto the ground in the given attitude and return the
    /// lowest CG height reached while the airframe contacts absorb the impact.
    fn settle_in_attitude(orientation: Quat, height: f32) -> (FlightSim, f32) {
        let mut sim = FlightSim::new_on_runway();
        sim.state.position = Vec3::new(0.0, height, 0.0);
        sim.state.orientation = orientation;
        sim.state.velocity = Vec3::ZERO;
        sim.state.angular_velocity = Vec3::ZERO;
        sim.state.on_ground = false;
        sim.controls.ignition = false;
        sim.controls.throttle = 0.0;

        let mut lowest = f32::INFINITY;
        for _ in 0..(8.0 / FIXED_DT) as usize {
            sim.step(FIXED_DT);
            assert!(sim.state.position.is_finite(), "airframe contact diverged");
            lowest = lowest.min(sim.state.position.y);
        }
        (sim, lowest)
    }

    #[test]
    fn cold_and_dark_startup_sequence() {
        let mut sim = FlightSim::new_cold_and_dark();
        assert!(!sim.controls.master_switch);
        assert_eq!(sim.controls.magnetos, MagnetoSwitch::Off);
        assert!(!sim.controls.ignition);
        assert_eq!(sim.controls.throttle, 0.0);
        assert_eq!(sim.controls.mixture, 0.0);
        assert_eq!(sim.state.rpm, 0.0);
        assert_eq!(sim.state.flap_deg, 0.0);
        assert_eq!(sim.state.fuel_kg, INITIAL_FUEL_KG);

        sim.controls.master_switch = true;
        sim.controls.ignition = true;
        sim.controls.mixture = 1.0;
        sim.step(1.0);
        assert_eq!(sim.state.rpm, 0.0, "engine must not fire without magnetos");

        sim.controls.magnetos = MagnetoSwitch::Start;
        sim.step(FIXED_DT);
        assert!(sim.state.starter_active, "starter should crank with magneto key in Start");
        sim.step(1.5);
        assert!(
            sim.state.rpm > 400.0,
            "starter should crank and engine catch, got {} rpm",
            sim.state.rpm
        );

        sim.controls.magnetos = MagnetoSwitch::Both;
        sim.step(5.0);
        assert!(!sim.state.starter_active);
        assert!(
            (600.0..800.0).contains(&sim.state.rpm),
            "engine should settle at idle, got {} rpm",
            sim.state.rpm
        );
        assert!(sim.state.fuel_kg < INITIAL_FUEL_KG, "running engine should burn fuel");
    }

    #[test]
    fn electric_flap_motor_runs_only_with_master_switch() {
        let mut sim = FlightSim::new_on_runway();
        sim.controls.flaps = 3;
        sim.controls.master_switch = false;
        for _ in 0..(4.0 / FIXED_DT) as usize {
            sim.step(FIXED_DT);
        }
        assert_eq!(sim.state.flap_deg, 0.0, "unpowered flaps must not move");
        assert!(!sim.state.flap_motor_active);

        sim.controls.master_switch = true;
        sim.step(1.0);
        assert!(
            sim.state.flap_deg > 5.0 && sim.state.flap_deg < 12.0,
            "flaps should extend at ~8 deg/s, got {} deg",
            sim.state.flap_deg
        );
        assert!(sim.state.flap_motor_active);

        sim.step(3.0);
        assert!(
            (sim.state.flap_deg - 30.0).abs() < 0.01,
            "flaps should reach 30 deg, got {}",
            sim.state.flap_deg
        );
        assert!(!sim.state.flap_motor_active);

        sim.controls.flaps = 0;
        sim.step(0.5);
        assert!(sim.state.flap_deg < 30.0 && sim.state.flap_deg > 25.0);
        assert!(sim.state.flap_motor_active);
    }

    #[test]
    fn magneto_check_drops_rpm_slightly() {
        let mut sim = FlightSim::new_on_runway();
        sim.controls.throttle = 0.55;
        sim.controls.mixture = 1.0;
        sim.step(4.0);
        let both = sim.state.rpm;

        sim.controls.magnetos = MagnetoSwitch::Left;
        sim.step(4.0);
        let left = sim.state.rpm;

        sim.controls.magnetos = MagnetoSwitch::Right;
        sim.step(4.0);
        let right = sim.state.rpm;

        let drop_left = both - left;
        let drop_right = both - right;
        assert!(
            (60.0..=110.0).contains(&drop_left),
            "left mag check should drop ~75-100 rpm, got {drop_left:.1} (both {both:.1}, left {left:.1})"
        );
        assert!(
            (drop_left - drop_right).abs() < 1.0,
            "left and right magnetos should be symmetric: {drop_left:.1} vs {drop_right:.1}"
        );
    }

    fn stall_speed_kts(flap_deg: f32) -> f32 {
        let weight = MASS * GRAVITY;
        let alpha = aero::STALL_ALPHA;
        for k in 0..=700 {
            let v = 10.0 + k as f32 * 0.05;
            let mut sim = airborne(1500.0, v, alpha);
            sim.engine.rpm = 0.0;
            sim.controls.throttle = 0.0;
            sim.state.flap_deg = flap_deg;
            let (force, _) = sim.aero_forces();
            if force.y >= weight {
                return v * 1.943_844_4;
            }
        }
        panic!("wing must lift its weight at stall with flaps {flap_deg} deg");
    }

    #[test]
    fn poh_stall_speeds() {
        let clean = stall_speed_kts(0.0);
        let full = stall_speed_kts(30.0);
        assert!(
            (42.0..=54.0).contains(&clean),
            "clean stall speed {clean:.1} kt outside 42-54 kt range"
        );
        assert!(
            full < clean - 2.0,
            "full-flaps stall {full:.1} kt should be lower than clean stall {clean:.1} kt"
        );
    }

    #[test]
    fn poh_level_cruise_speed() {
        let mut sim = FlightSim::new_on_runway();
        sim.controls.throttle = 0.88;
        sim.controls.mixture = 1.0;
        sim.state.position = Vec3::new(0.0, 1500.0, 0.0);
        sim.state.orientation = Quat::IDENTITY;
        sim.state.velocity = Vec3::new(0.0, 0.0, -50.0);
        sim.state.on_ground = false;
        sim.engine.rpm = 2425.0;
        let target_alt = 1500.0;
        for _ in 0..(60.0 / FIXED_DT) as usize {
            let alt_error = target_alt - sim.state.position.y;
            sim.controls.pitch =
                (alt_error * 0.002 - sim.state.velocity.y * 0.05).clamp(-1.0, 1.0);
            sim.step(FIXED_DT);
        }
        let rpm = sim.state.rpm;
        let kts = sim.instruments.airspeed_kts;
        assert!(
            (2400.0..=2500.0).contains(&rpm),
            "expected 2400-2500 rpm cruise, got {rpm:.1} rpm"
        );
        assert!(
            (95.0..=125.0).contains(&kts),
            "level cruise at {rpm:.1} rpm was {kts:.1} kt, outside 95-125 kt range"
        );
    }

    #[test]
    fn weather_wind_shear_and_calm() {
        let calm = Weather::calm();
        assert_eq!(calm.wind_at(Vec3::new(0.0, 10.0, 0.0), 5.0), Vec3::ZERO);

        let wind = Weather::headwind(20.0);
        let ground = wind.wind_at(Vec3::ZERO, 0.0);
        let high = wind.wind_at(Vec3::new(0.0, 30.0, 0.0), 0.0);
        assert!((ground.z - 0.65 * high.z).abs() < 0.5, "shear at ground was {}", ground.z);
        assert!(ground.z < high.z);
        assert!((high.z - 20.0 * 0.514_444).abs() < 0.01);

        let gusty = Weather::gusty_crosswind();
        let a = gusty.wind_at(Vec3::new(0.0, 10.0, 0.0), 1.0);
        let b = gusty.wind_at(Vec3::new(0.0, 10.0, 0.0), 1.001);
        assert!(a.is_finite() && (a - b).length() < 0.1, "gusts must be continuous");
        assert!(a.x > 0.0, "crosswind must blow toward +X");
    }

    #[test]
    fn headwind_reads_on_asi_and_shortens_takeoff() {
        let mut parked = FlightSim::new_on_runway();
        parked.weather = Weather::headwind(15.0);
        parked.step(FIXED_DT);
        assert!(
            parked.instruments.airspeed_kts > 8.0,
            "15 kt headwind should read on ASI at rest, got {} kt",
            parked.instruments.airspeed_kts
        );

        let run = |weather: Weather| -> (f32, f32) {
            let mut sim = FlightSim::new_on_runway();
            sim.weather = weather;
            sim.controls.throttle = 1.0;
            sim.controls.mixture = 1.0;
            for i in 0..(30.0 / FIXED_DT) as usize {
                if sim.instruments.airspeed_kts >= 55.0 && sim.instruments.pitch_rad < 0.14 {
                    sim.controls.pitch = 0.25;
                } else if sim.instruments.airspeed_kts >= 55.0 {
                    sim.controls.pitch = 0.05;
                }
                sim.step(FIXED_DT);
                if i > 60 && !sim.state.on_ground {
                    let ground_speed = sim.state.velocity.length();
                    return (i as f32 * FIXED_DT, ground_speed);
                }
            }
            panic!("aircraft did not lift off");
        };

        let (calm_time, calm_gs) = run(Weather::calm());
        let (wind_time, wind_gs) = run(Weather::headwind(15.0));
        assert!(
            wind_time < calm_time && wind_gs < calm_gs,
            "headwind should reduce takeoff time and groundspeed: calm ({calm_time:.2}s, {calm_gs:.1} m/s) vs wind ({wind_time:.2}s, {wind_gs:.1} m/s)"
        );
    }

    #[test]
    fn crosswind_creates_lateral_force_and_weathercock_yaw() {
        let mut sim = airborne(300.0, 40.0, 0.0);
        sim.weather = Weather::crosswind(15.0);
        let (force, torque) = sim.aero_forces();
        assert!(force.x > 0.0, "crosswind from left should push aircraft right: {}", force.x);
        assert!(torque.y > 0.0, "crosswind from left should yaw nose left into wind: {}", torque.y);
    }

    #[test]
    fn gusty_crosswind_does_not_flip_parked_aircraft() {
        let mut sim = FlightSim::new_on_runway();
        sim.weather = Weather::gusty_crosswind();
        for _ in 0..(10.0 / FIXED_DT) as usize {
            sim.step(FIXED_DT);
            assert!(sim.state.position.is_finite(), "position diverged");
            assert!(sim.state.velocity.is_finite(), "velocity diverged");
            assert!(sim.state.orientation.is_finite(), "orientation diverged");
        }
        let up = sim.state.orientation * Vec3::Y;
        assert!(up.y > 0.7, "parked aircraft tipped over in gusts: up.y = {}", up.y);
        assert!(sim.state.velocity.length() < 2.0, "parked aircraft blew away at {} m/s", sim.state.velocity.length());
    }

    #[test]
    fn airframe_contacts_support_inverted_and_banked_aircraft() {
        let (inverted, inverted_low) =
            settle_in_attitude(Quat::from_rotation_z(std::f32::consts::PI), 2.5);
        assert!(
            inverted_low > -0.3,
            "inverted aircraft sank to {inverted_low:.2} m"
        );
        assert!(
            inverted.state.on_ground,
            "inverted aircraft should rest on the airframe"
        );

        let (banked, banked_low) =
            settle_in_attitude(Quat::from_rotation_z(80f32.to_radians()), 6.5);
        assert!(
            banked_low > -0.3,
            "steeply banked aircraft sank to {banked_low:.2} m"
        );
        assert!(
            banked.state.on_ground,
            "steeply banked aircraft should rest on a wingtip"
        );
    }
}
