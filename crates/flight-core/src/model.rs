//! What the air and the engine do to a Cessna 172S, as the engine's flight
//! model: its systems, propeller and lifting surfaces for one tick.
use crate::aero::{self, Flow, PanelControls, SurfaceElement, SurfaceKind};
use crate::propulsion::{self, Engine};
use crate::{
    level, terrain, AircraftState, ControlInput, Instruments, MagnetoSwitch, Weather, BASE_FUEL_FLOW_KG_S, FIXED_DT,
    FLAP_MOTOR_DEADBAND_DEG, FLAP_SPEED_DEG_PER_S, PER_RPM_FUEL_FLOW_KG_S,
};
use cheet_core::flight::{Airborne, FlightModel, FlightState, Forces};
use glam::{Quat, Vec3};

/// Fixed rigging trim on the ailerons and rudder tabs.
const AILERON_RIGGING: f32 = 0.0018;
const RUDDER_RIGGING: f32 = -0.11;

/// The Cessna 172S in one weather, for every aircraft of a level.
#[derive(Clone, Copy, Debug)]
pub struct Cessna {
    pub weather: Weather,
}

impl FlightModel for Cessna {
    fn step(&self, flight: &mut FlightState, body: &Airborne, tick: u32) -> Forces {
        let orientation = Quat::from_array(body.rot);
        let mut airframe = Airframe {
            state: AircraftState {
                position: Vec3::from_array(body.pos),
                velocity: Vec3::from_array(body.vel),
                orientation,
                angular_velocity: orientation.inverse() * Vec3::from_array(body.spin),
                rpm: flight.rpm,
                on_ground: body.on_ground,
                aoa_rad: 0.0,
                flap_deg: flight.flap_deg,
                fuel_kg: flight.fuel_kg,
                starter_active: false,
                flap_motor_active: false,
            },
            controls: ControlInput::from_flight(&flight.controls, 0.0),
            weather: self.weather,
            time_s: tick as f32 * FIXED_DT,
        };
        airframe.update_systems(FIXED_DT);
        airframe.update_engine(FIXED_DT);
        let state = airframe.state;
        (flight.rpm, flight.flap_deg, flight.fuel_kg) = (state.rpm, state.flap_deg, state.fuel_kg);
        let (force, torque) = airframe.aero_forces();
        // The engine's gravity is a round 10 m/s².
        let lighter = Vec3::Y * level::MASS * (cheet_core::vehicle::GRAVITY - aero::GRAVITY);
        Forces { force: (orientation * force + lighter).to_array(), torque: (orientation * torque).to_array() }
    }
}

/// One aircraft in the air it flies through, at one moment.
#[derive(Clone, Copy, Debug)]
pub struct Airframe {
    pub state: AircraftState,
    pub controls: ControlInput,
    pub weather: Weather,
    pub time_s: f32,
}

impl Airframe {
    /// The air's flow past the aircraft, in body axes.
    pub fn air_velocity(&self) -> Vec3 {
        let wind = self.weather.wind_at(self.state.position, self.time_s);
        self.state.orientation.inverse() * (self.state.velocity - wind)
    }

    /// Which motors the switches have running.
    pub fn read_systems(&mut self) {
        let master = self.controls.master_switch;
        let lever = self.controls.flaps.min(3) as f32 * 10.0;
        self.state.starter_active = master && self.controls.magnetos == MagnetoSwitch::Start;
        self.state.flap_motor_active = master && (self.state.flap_deg - lever).abs() > FLAP_MOTOR_DEADBAND_DEG;
    }

    fn update_systems(&mut self, h: f32) {
        self.read_systems();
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
        self.read_systems();
    }

    fn update_engine(&mut self, h: f32) {
        let rho_ratio = aero::isa_density(self.state.position.y) / aero::RHO_SL;
        let mut engine = Engine { rpm: self.state.rpm };
        let running = engine.update(
            h,
            self.controls.throttle,
            self.controls.mixture,
            self.controls.magnetos,
            self.controls.ignition,
            self.state.starter_active,
            self.state.fuel_kg > 0.0,
            rho_ratio,
        );
        self.state.rpm = engine.rpm;
        if running {
            let fuel_flow = BASE_FUEL_FLOW_KG_S + PER_RPM_FUEL_FLOW_KG_S * engine.rpm;
            self.state.fuel_kg = (self.state.fuel_kg - fuel_flow * h).max(0.0);
        }
    }

    /// Newtons and Newton metres in body axes about the centre of gravity.
    pub fn aero_forces(&self) -> (Vec3, Vec3) {
        let v_body = self.air_velocity();
        let engine = Engine { rpm: self.state.rpm };
        let panels = aero::cessna_surfaces();
        let rho = aero::isa_density(self.state.position.y);
        let rho_ratio = rho / aero::RHO_SL;
        let omega = self.state.angular_velocity;
        let speed = v_body.length();
        let position = self.state.position;
        let height = (position.y - terrain::ground_height(position.x, position.z) - level::STANDS).max(0.0);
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

        let propulsion = engine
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
        for panel in &panels {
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

        for panel in &panels {
            if !matches!(panel.kind, SurfaceKind::HorizontalTail | SurfaceKind::VerticalTail) {
                continue;
            }
            let distance = (panel.offset.z - propulsion::PROP_Z).abs();
            let slipstream = engine
                .propwash(speed, distance, mixture, rho_ratio, self.controls.magnetos);
            let (panel_force, panel_moment, _) =
                panel.evaluate(&flow, controls_for(panel), slipstream);
            force += panel_force;
            torque += panel_moment;
        }

        force += aero::fuselage(v_body, rho);

        if self.weather.turbulence > 0.0 && !self.state.on_ground {
            let t = self.time_s;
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

    pub fn instruments(&self) -> Instruments {
        let orientation = self.state.orientation;
        let forward = orientation * Vec3::NEG_Z;
        let right = orientation * Vec3::X;
        let up = orientation * Vec3::Y;

        let v_body = self.air_velocity();
        let beta = if v_body.length() > 0.5 {
            v_body.x.atan2((-v_body.z).max(0.1))
        } else {
            0.0
        };

        Instruments {
            airspeed_kts: v_body.length() * 1.943_844_4,
            altitude_ft: self.state.position.y * 3.280_84,
            vsi_fpm: self.state.velocity.y * 196.850_4,
            pitch_rad: forward.y.clamp(-1.0, 1.0).asin(),
            roll_rad: (-right.y).atan2(up.y),
            heading_rad: forward.x.atan2(-forward.z).rem_euclid(std::f32::consts::TAU),
            slip_ball: (beta * 4.0).clamp(-1.0, 1.0),
            rpm: self.state.rpm,
        }
    }
}
