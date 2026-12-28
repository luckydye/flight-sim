//! The Cessna 172 and the levels it flies in, in SI units.
//!
//! The aircraft is a vehicle of the engine's: cheet-core moves its body, its
//! wheels and whatever it strikes, on the server and in every client's
//! prediction, by what [`level::cessna`] says of it.
//!
//! Coordinate system is right-handed, Y-up: +X right, +Y up, -Z forward.
//! Body axes are aligned with that frame, so the nose points along -Z.
//! All internal quantities use metres, seconds, kilograms, radians and Newtons.

pub mod files;
pub mod level;
mod model;
pub mod scenery;
pub mod streets;
pub mod terrain;
pub mod water;
pub mod weather;

use cheet_core::flight::FlightControls;
use cheet_core::sway::Sway;
use cheet_core::vehicle::{self, Control};
use cheet_core::{Game, Input, Player, Prop, State};
use glam::{Quat, Vec3};
use std::collections::BTreeMap;
use std::sync::Arc;

pub use model::Airframe;
pub use cheet_core::flight::Weather;

/// The engine's fixed tick, 60 Hz, which the server and every client step at.
pub const FIXED_DT: f32 = cheet_core::DT;

pub const IDLE_RPM: f32 = 700.0;
const INITIAL_FUEL_KG: f32 = 110.0;
/// Further than this in a tick, in metres, nobody walked: they were put there.
const STEPPED: f32 = 1.0;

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

impl MagnetoSwitch {
    /// The switch at one of the engine's numbered key positions.
    pub fn at(position: u8) -> Self {
        [Self::Off, Self::Right, Self::Left, Self::Both, Self::Start][position as usize]
    }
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

impl ControlInput {
    /// As the engine carries them.
    pub fn flight(&self) -> FlightControls {
        FlightControls {
            pitch: self.pitch,
            roll: self.roll,
            yaw: self.yaw,
            trim: self.trim,
            throttle: self.throttle,
            mixture: self.mixture,
            flaps: self.flaps.min(3),
            magnetos: if self.ignition { self.magnetos as u8 } else { MagnetoSwitch::Off as u8 },
            master: self.master_switch,
            reset: false,
        }
    }

    pub fn from_flight(flight: &FlightControls, brakes: f32) -> Self {
        let magnetos = MagnetoSwitch::at(flight.magnetos);
        Self {
            pitch: flight.pitch,
            roll: flight.roll,
            yaw: flight.yaw,
            throttle: flight.throttle,
            mixture: flight.mixture,
            flaps: flight.flaps,
            trim: flight.trim,
            brakes,
            ignition: magnetos != MagnetoSwitch::Off,
            master_switch: flight.master,
            magnetos,
        }
    }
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AircraftState {
    pub position: Vec3,
    pub velocity: Vec3,
    pub orientation: Quat,
    pub angular_velocity: Vec3,
    pub rpm: f32,
    /// How far the propeller's first blade stands past the top, clockwise from
    /// the cockpit, radians.
    pub blade: f32,
    pub on_ground: bool,
    pub aoa_rad: f32,
    pub flap_deg: f32,
    pub fuel_kg: f32,
    pub starter_active: bool,
    pub flap_motor_active: bool,
}

/// The brakes' share of full pressure: just short of locking the wheels.
const BRAKE_PRESSURE: f32 = 0.9 * vehicle::LOCK;
/// An airframe corner this near the ground touches it.
const TOUCHING: f32 = 0.05;

/// Where the pilot looks and walks, for a tick on foot. Yaw turns about +Y
/// from -Z, as the app keeps it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stride {
    pub forward: f32,
    pub strafe: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub jump: bool,
    pub walk: bool,
    pub crouch: bool,
    /// Get out of the seat, or into the aircraft in reach.
    pub board: bool,
    /// Put the aircraft back on its stand.
    pub reset: bool,
}

/// An aircraft as it is drawn: its own, or one of the others.
#[derive(Clone, Copy, Debug)]
pub struct Shown {
    pub state: AircraftState,
    pub controls: ControlInput,
    pub instruments: Instruments,
}

/// Someone in the game as they are drawn: on their feet, or aboard an
/// aircraft, in which of its seats, where it stands and how it is turned.
#[derive(Clone, Debug)]
pub struct Person {
    pub player: Player,
    pub feet: Vec3,
    pub aboard: Option<(usize, Vec3, Quat)>,
}

/// One pilot's view of the game: the engine's simulation of every aircraft,
/// and this pilot's own read out of it. Alone, [`FlightSim::step`] is the
/// authority; online, the server is, and [`FlightSim::predict`] runs ahead of
/// it until [`FlightSim::reconcile`] brings its word.
pub struct FlightSim {
    pub state: AircraftState,
    pub controls: ControlInput,
    pub instruments: Instruments,
    pub weather: Weather,
    pub game: Game,
    /// This pilot's player.
    pub id: u32,
    pub seq: u32,
    /// The aircraft this pilot sits in, or last sat in.
    pub aircraft: usize,
    /// Which of its seats: the first flies it, the second is the co-pilot's.
    /// `None` on foot.
    pub seat: Option<usize>,
    /// The pilot's eye on foot; `None` in the seat.
    pub eye: Option<Vec3>,
    /// What [`FlightSim::observe`] last read, so a state or weather set from
    /// outside is told apart and flown on from.
    observed: AircraftState,
    /// Every aircraft's pose, everyone's feet and the walking pilot's eye a
    /// tick ago, which frames between ticks are drawn from.
    before: Vec<(Vec3, Quat)>,
    feet_before: BTreeMap<u32, Vec3>,
    eye_before: Option<Vec3>,
}

impl FlightSim {
    /// Joins `game` as player `id`.
    pub fn joined(game: Game, id: u32) -> Self {
        let (aircraft, seat) = vehicle::seat_of(&game.state.props, id).expect("a joining pilot is seated");
        let shown = shown(&game.state.props[aircraft], None, &game.level.weather, game.state.tick);
        Self {
            state: shown.state,
            controls: shown.controls,
            instruments: shown.instruments,
            weather: game.level.weather,
            before: poses(&game.state.props),
            feet_before: BTreeMap::new(),
            game,
            id,
            seq: 0,
            aircraft,
            seat: Some(seat),
            eye: None,
            observed: shown.state,
            eye_before: None,
        }
    }

    /// Alone at the runway's start with all electrical and engine systems off.
    pub fn new_cold_and_dark() -> Self {
        let mut game = Game::new(Arc::new(level::solo())).expect("the solo level is valid");
        game.join(1, "Pilot".into(), false);
        Self::joined(game, 1)
    }

    /// Alone at the runway's start, engine idling, facing -Z.
    pub fn new_on_runway() -> Self {
        let mut sim = Self::new_cold_and_dark();
        sim.controls = ControlInput {
            mixture: 1.0,
            ignition: true,
            master_switch: true,
            magnetos: MagnetoSwitch::Both,
            ..ControlInput::default()
        };
        sim.state.rpm = IDLE_RPM;
        sim.place();
        sim.observe(1.0);
        sim
    }

    /// Restore the initial runway configuration.
    pub fn reset_on_runway(&mut self) {
        let weather = self.weather;
        *self = Self::new_on_runway();
        self.weather = weather;
    }

    /// Whether the pilot is out of the seat.
    pub fn on_foot(&self) -> bool {
        self.eye.is_some()
    }

    /// Whether the controls are this pilot's: in the first seat.
    pub fn flying(&self) -> bool {
        self.seat == Some(0)
    }

    /// Advance the simulation by whole ticks, in the seat.
    pub fn step(&mut self, dt: f32) {
        assert!(dt.is_finite() && dt > 0.0, "dt must be positive and finite");
        for _ in 0..(dt / FIXED_DT).round().max(1.0) as usize {
            let input = self.input(Stride::default());
            self.tick(input);
        }
        self.observe(1.0);
    }

    /// The next tick's input: the cockpit's controls in the pilot's seat, and
    /// `stride` on foot. The co-pilot only looks around and gets out.
    pub fn input(&mut self, stride: Stride) -> Input {
        self.seq += 1;
        // The engine's yaw turns the other way: forward is
        // (sin yaw, 0, -cos yaw).
        let look = Input { seq: self.seq, yaw: -stride.yaw, pitch: stride.pitch, r#use: stride.board, ..Input::default() };
        if self.flying() {
            return Input {
                brake: self.controls.brakes * BRAKE_PRESSURE,
                flight: Some(FlightControls { reset: stride.reset, ..self.controls.flight() }),
                ..look
            };
        }
        Input {
            forward: stride.forward,
            strafe: stride.strafe,
            jump: stride.jump,
            walk: stride.walk,
            crouch: stride.crouch,
            ..look
        }
    }

    /// One tick with this simulation as the authority.
    pub fn tick(&mut self, input: Input) {
        if self.state != self.observed {
            self.place();
        }
        if self.weather != self.game.level.weather {
            Arc::make_mut(&mut self.game.level).weather = self.weather;
        }
        self.remember();
        self.game.step(&BTreeMap::from([(self.id, input)]));
        self.settle();
    }

    /// One tick ahead of the server.
    pub fn predict(&mut self, input: Input) {
        self.remember();
        self.foresee(input);
    }

    /// Plays `input` a tick on. The engine predicts an aircraft for its pilot
    /// only; the co-pilot's is moved on here, by the controls as they were
    /// last seen, or it would stand still between the server's snapshots.
    pub fn foresee(&mut self, input: Input) {
        self.game.state.tick += 1;
        self.game.predict(self.id, input);
        if self.seat.is_none() || self.flying() {
            return;
        }
        let vehicle = self.game.state.props[self.aircraft].vehicle.as_ref().expect("every prop is an aircraft");
        let flight = vehicle.flight.expect("an aircraft flies").controls;
        let control = Control { throttle: 0.0, steer: flight.yaw, brake: 0.0, flight: Some(flight) };
        // With nobody in the pilot's seat it is parked, as the server has it.
        let controls: BTreeMap<_, _> = vehicle.seats[0].map(|_| (self.aircraft, control)).into_iter().collect();
        let (before, moving) = (self.game.moving_boxes_at(self.game.state.tick as f32 - 1.0), self.game.moving_boxes());
        self.game.step_props(&before, &moving, &controls, false);
    }

    /// Takes the server's word, and plays the inputs it has not seen yet
    /// over it.
    pub fn reconcile<'a>(&mut self, state: State, unseen: impl Iterator<Item = &'a Input>) {
        self.game.restore(state);
        self.settle();
        for input in unseen {
            self.foresee(*input);
        }
    }

    /// Takes the seat the game has this pilot in. Only a pilot who goes on
    /// flying keeps their own controls: anyone else sees the aircraft's as they
    /// are set, and flies on from them on taking the pilot's seat.
    pub fn settle(&mut self) {
        let at = vehicle::seat_of(&self.game.state.props, self.id);
        let aircraft = at.map_or(self.aircraft, |(aircraft, _)| aircraft);
        let flew = self.flying() && aircraft == self.aircraft;
        (self.aircraft, self.seat) = (aircraft, at.map(|(_, seat)| seat));
        if !(flew && self.flying()) {
            let vehicle = self.game.state.props[aircraft].vehicle.as_ref().expect("every prop is an aircraft");
            self.controls = ControlInput::from_flight(&vehicle.flight.expect("an aircraft flies").controls, 0.0);
        }
    }

    /// The server's last word on this pilot's inputs.
    pub fn acknowledged(state: &State, id: u32) -> u32 {
        state.players[&id].ack
    }

    /// Keeps where everything stands before a tick moves it.
    fn remember(&mut self) {
        self.before = poses(&self.game.state.props);
        self.feet_before = self.game.state.players.values().map(|p| (p.id, Vec3::from_array(p.pos))).collect();
        self.eye_before = self.feet_eye();
    }

    fn feet_eye(&self) -> Option<Vec3> {
        let seated = vehicle::seat_of(&self.game.state.props, self.id).is_some();
        (!seated).then(|| Vec3::from_array(self.game.state.players[&self.id].eye()))
    }

    /// Reads this pilot's aircraft out of the game, `share` of the way from
    /// the last tick to this one.
    pub fn observe(&mut self, share: f32) {
        let own = self.shown(self.aircraft, share);
        (self.state, self.instruments, self.observed) = (own.state, own.instruments, own.state);
        self.eye = self.feet_eye().map(|eye| self.eye_before.map_or(eye, |before| before.lerp(eye, share)));
    }

    /// Every aircraft but this pilot's own.
    pub fn others(&self, share: f32) -> Vec<Shown> {
        (0..self.game.state.props.len()).filter(|&index| index != self.aircraft).map(|index| self.shown(index, share)).collect()
    }

    /// The trees out of rest, `share` of the way from the last tick to this
    /// one: as far back as they moved in the rest of it.
    pub fn sways(&self, share: f32) -> Vec<Sway> {
        let back = (1.0 - share) * FIXED_DT;
        let at = |sway: &Sway| Sway { lean: [0, 1].map(|a| sway.lean[a] - sway.rate[a] * back), ..*sway };
        self.game.state.sways.iter().map(at).collect()
    }

    /// Everyone, this pilot too, `share` of the way from the last tick to this
    /// one. Whoever just joined or got out stands where they are.
    pub fn people(&self, share: f32) -> Vec<Person> {
        let props = &self.game.state.props;
        let person = |player: &Player| {
            let feet = Vec3::from_array(player.pos);
            let before = self.feet_before.get(&player.id).filter(|before| before.distance(feet) < STEPPED).unwrap_or(&feet);
            let aboard = vehicle::seat_of(props, player.id).map(|(index, seat)| {
                let ((from, turned), prop) = (self.before[index], &props[index]);
                (seat, from.lerp(Vec3::from_array(prop.pos), share), turned.slerp(Quat::from_array(prop.rot), share))
            });
            Person { player: player.clone(), feet: before.lerp(feet, share), aboard }
        };
        self.game.state.players.values().map(person).collect()
    }

    /// Every aircraft's wheels, `share` of the way from the last tick to this
    /// one, aircraft by aircraft: where each stands lowest.
    pub fn wheels(&self, share: f32) -> Vec<Vec3> {
        let spec = level::cessna();
        let props = self.game.state.props.iter().zip(&self.before);
        props
            .flat_map(|(prop, (from, turned))| {
                let at = from.lerp(Vec3::from_array(prop.pos), share);
                let rotation = turned.slerp(Quat::from_array(prop.rot), share);
                let vehicle = prop.vehicle.as_ref().expect("every prop is an aircraft");
                spec.wheels.iter().zip(&vehicle.wheels).map(move |(wheel, state)| {
                    at + rotation * (Vec3::from_array(wheel.at) - Vec3::Y * (state.travel + wheel.radius))
                })
            })
            .collect()
    }

    fn shown(&self, index: usize, share: f32) -> Shown {
        shown(&self.game.state.props[index], Some((self.before[index], share)), &self.weather, self.game.state.tick)
    }

    /// Puts the aircraft where `state` has been set to, with its controls.
    fn place(&mut self) {
        let state = self.state;
        let prop = &mut self.game.state.props[self.aircraft];
        prop.pos = state.position.to_array();
        prop.rot = state.orientation.to_array();
        prop.vel = state.velocity.to_array();
        prop.spin = (state.orientation * state.angular_velocity).to_array();
        let flight = prop.vehicle.as_mut().and_then(|v| v.flight.as_mut()).expect("an aircraft flies");
        (flight.rpm, flight.blade, flight.flap_deg, flight.fuel_kg) = (state.rpm, state.blade, state.flap_deg, state.fuel_kg);
        flight.controls = self.controls.flight();
        self.before = poses(&self.game.state.props);
        self.observed = state;
    }
}

fn poses(props: &[Prop]) -> Vec<(Vec3, Quat)> {
    props.iter().map(|prop| (Vec3::from_array(prop.pos), Quat::from_array(prop.rot))).collect()
}

/// An aircraft read out of its prop, drawn a share of the way from an earlier
/// pose where one is given.
fn shown(prop: &Prop, from: Option<((Vec3, Quat), f32)>, weather: &Weather, tick: u32) -> Shown {
    let vehicle = prop.vehicle.as_ref().expect("every prop is an aircraft");
    let flight = vehicle.flight.expect("an aircraft flies");
    let (position, orientation) = (Vec3::from_array(prop.pos), Quat::from_array(prop.rot));
    let velocity = Vec3::from_array(prop.vel);
    let spec = level::cessna();
    let rolling = spec.wheels.iter().zip(&vehicle.wheels).any(|(wheel, at)| at.travel < wheel.rest);
    let scraping = || {
        spec.hulls().flat_map(|hull| hull.corners()).any(|corner| {
            let corner = Vec3::from_array(vehicle::world_point(prop, corner));
            corner.y < terrain::ground_height(corner.x, corner.z) + TOUCHING
        })
    };
    let mut airframe = Airframe {
        state: AircraftState {
            position,
            velocity,
            orientation,
            angular_velocity: orientation.inverse() * Vec3::from_array(prop.spin),
            rpm: flight.rpm,
            blade: flight.blade,
            on_ground: rolling || scraping(),
            aoa_rad: 0.0,
            flap_deg: flight.flap_deg,
            fuel_kg: flight.fuel_kg,
            starter_active: flight.starting(),
            flap_motor_active: spec.flight.as_ref().expect("the Cessna flies").flaps_moving(&flight),
        },
        controls: ControlInput::from_flight(&flight.controls, 0.0),
        weather: *weather,
        time_s: tick as f32 * FIXED_DT,
    };
    airframe.state.aoa_rad = body_alpha(airframe.air_velocity());
    let instruments = airframe.instruments();
    if let Some(((before, turned), share)) = from {
        airframe.state.position = before.lerp(position, share);
        airframe.state.orientation = turned.slerp(orientation, share);
        airframe.state.blade -= flight.rpm / 60.0 * std::f32::consts::TAU * (1.0 - share) * FIXED_DT;
    }
    Shown { state: airframe.state, controls: airframe.controls, instruments }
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
    use cheet_core::flight::{aero, Airborne, FlightSpec, FlightState, STANDARD_GRAVITY};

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

    /// Braked, cold and idling: on the runway, its nose wheel right on an edge
    /// between the ground's cells, and on a hillside a tenth steep.
    #[test]
    fn a_parked_aircraft_stands_still() {
        for (x, z) in [(0.0, 0.0), (-575.0, 75.0)] {
            for mut sim in [FlightSim::new_cold_and_dark(), FlightSim::new_on_runway()] {
                sim.controls.brakes = 1.0;
                sim.state.position = Vec3::new(x, terrain::ground_height(x, z) + 1.5, z);
                sim.step(8.0);
                let settled = sim.state.position;
                for _ in 0..1800 {
                    sim.step(FIXED_DT);
                    assert!(sim.state.angular_velocity.length() < 0.01, "it rocks: {:?}", sim.state);
                }
                assert!(sim.state.position.distance(settled) < 0.01, "it rolled from {settled} to {}", sim.state.position);
            }
        }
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
        let mut sim = airborne(0.0, 0.0, 0.0);
        sim.state.position = Vec3::new(0.0, 304.8, 0.0);
        sim.state.velocity = Vec3::new(0.0, 1.0, -51.444_4);
        sim.state.orientation = Quat::IDENTITY;
        let instruments = sim.instruments();

        assert!((instruments.altitude_ft - 1000.0).abs() < 0.01);
        assert!((instruments.vsi_fpm - 196.850_4).abs() < 0.1);
        assert!((instruments.airspeed_kts - 100.02).abs() < 0.2);
        assert!(instruments.pitch_rad.abs() < 1e-6);
        assert!(instruments.roll_rad.abs() < 1e-6);
        assert!(instruments.heading_rad.abs() < 1e-6);

        sim.state.orientation = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
        let instruments = sim.instruments();
        assert!((instruments.heading_rad - std::f32::consts::FRAC_PI_2).abs() < 1e-5);

        sim.state.orientation = Quat::from_rotation_x(0.2);
        let instruments = sim.instruments();
        assert!((instruments.pitch_rad - 0.2).abs() < 1e-5);

        sim.state.orientation = Quat::from_rotation_z(-0.3);
        let instruments = sim.instruments();
        assert!((instruments.roll_rad - 0.3).abs() < 1e-5);
    }

    #[test]
    fn reset_restores_runway_start() {
        let mut sim = FlightSim::new_on_runway();
        sim.controls.throttle = 1.0;
        for _ in 0..200 {
            sim.step(FIXED_DT);
        }
        sim.reset_on_runway();
        assert_eq!(sim.state, FlightSim::new_on_runway().state);
        assert_eq!(sim.state.velocity, Vec3::ZERO);
        assert!(sim.state.on_ground);
        assert_eq!(sim.state.rpm, IDLE_RPM);
        assert_eq!(sim.controls.throttle, 0.0);
        assert_eq!(sim.controls.mixture, 1.0);
        assert!(sim.controls.ignition);
    }

    fn flies() -> &'static FlightSpec {
        level::cessna().flight.as_ref().expect("the Cessna flies")
    }

    /// The air's and the engine's force and moment, in body axes.
    fn forces(sim: &Airframe) -> (Vec3, Vec3) {
        let state = &sim.state;
        let body = Airborne {
            pos: state.position.to_array(),
            rot: state.orientation.to_array(),
            vel: state.velocity.to_array(),
            spin: (state.orientation * state.angular_velocity).to_array(),
            on_ground: state.on_ground,
        };
        let systems = FlightState { controls: sim.controls.flight(), rpm: state.rpm, blade: state.blade, flap_deg: state.flap_deg, fuel_kg: state.fuel_kg };
        let height = state.position.y - terrain::ground_height(state.position.x, state.position.z) - level::STANDS;
        let forces = flies().forces(&systems, &body, &sim.weather, height, sim.time_s);
        (Vec3::from_array(forces.force), Vec3::from_array(forces.torque))
    }

    fn airborne(altitude: f32, speed: f32, alpha: f32) -> Airframe {
        let runway = FlightSim::new_on_runway();
        let mut sim = Airframe { state: runway.state, controls: runway.controls, weather: runway.weather, time_s: 0.0 };
        sim.state.position = Vec3::new(0.0, altitude, 0.0);
        sim.state.orientation = Quat::IDENTITY;
        sim.state.velocity = Vec3::new(0.0, -speed * alpha.sin(), -speed * alpha.cos());
        sim.state.on_ground = false;
        sim.state.rpm = 2350.0;
        sim
    }

    #[test]
    fn adverse_yaw_during_roll_without_rudder() {
        let mut sim = airborne(600.0, 55.0, 1f32.to_radians());
        sim.controls.throttle = 0.65;
        sim.controls.mixture = 0.9;
        sim.controls.yaw = 0.0;
        let baseline = forces(&sim).1;
        sim.controls.roll = 0.8;
        let right_yaw = forces(&sim).1.y - baseline.y;
        let right_roll = forces(&sim).1.z - baseline.z;
        sim.controls.roll = -0.8;
        let left_yaw = forces(&sim).1.y - baseline.y;
        let left_roll = forces(&sim).1.z - baseline.z;

        assert!(right_yaw > 1.0, "rolling right must yaw nose-left: {right_yaw} N*m");
        assert!(left_yaw < -1.0, "rolling left must yaw nose-right: {left_yaw} N*m");
        assert!(right_roll < 0.0, "roll input right must roll right (-Z): {right_roll}");
        assert!(left_roll > 0.0, "roll input left must roll left (+Z): {left_roll}");
    }

    #[test]
    fn clean_stall_speed_in_c172s_range() {
        let weight = level::MASS * STANDARD_GRAVITY;
        let alpha = level::STALL;
        let mut stall_speed = None;
        for k in 0..=700 {
            let v = 10.0 + k as f32 * 0.05;
            let mut sim = airborne(1500.0, v, alpha);
            sim.state.rpm = 0.0;
            sim.controls.throttle = 0.0;
            let (force, _) = forces(&sim);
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
        assert!(flies().wing.ground_effect(0.0) < 0.4);
        assert!(flies().wing.ground_effect(0.0) < flies().wing.ground_effect(2.0));
        assert!(flies().wing.ground_effect(2.0) < flies().wing.ground_effect(20.0));
        assert!((flies().wing.ground_effect(100.0) - 1.0).abs() < 1e-3);

        let alpha = 8f32.to_radians();
        let drag_at = |height: f32| {
            let mut sim = airborne(height, 32.0, alpha);
            sim.state.position.y = height + 1.35;
            let (force, _) = forces(&sim);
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
        assert!((aero::density(0.0) - 1.225).abs() < 1e-4);
        let sea = aero::density(0.0);
        let mid = aero::density(5000.0);
        let high = aero::density(10_000.0);
        assert!((mid - 0.736).abs() < 0.01, "ISA 5000 m density was {mid}");
        assert!(high < mid && mid < sea);
        assert!(aero::density(-50.0) > 0.0);

        let thrust = |density| flies().propeller.thrust(2700.0, [0.0, 0.0, -40.0], [0.0; 3], density, 1.0).along;
        let (sea_thrust, high_thrust) = (thrust(sea), thrust(mid));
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
        let weight = level::MASS * STANDARD_GRAVITY;
        let alpha = level::STALL;
        for k in 0..=700 {
            let v = 10.0 + k as f32 * 0.05;
            let mut sim = airborne(1500.0, v, alpha);
            sim.state.rpm = 0.0;
            sim.controls.throttle = 0.0;
            sim.state.flap_deg = flap_deg;
            let (force, _) = forces(&sim);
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
        sim.state.rpm = 2425.0;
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
        let blows = |weather: Weather, y: f32, time: f32| Vec3::from_array(weather.wind_at([0.0, y, 0.0], time));
        assert_eq!(blows(Weather::default(), 10.0, 5.0), Vec3::ZERO);

        let wind = weather::headwind(20.0);
        let ground = blows(wind, 0.0, 0.0);
        let high = blows(wind, 30.0, 0.0);
        assert!((ground.z - 0.65 * high.z).abs() < 0.5, "shear at ground was {}", ground.z);
        assert!(ground.z < high.z);
        assert!((high.z - 20.0 * 0.514_444).abs() < 0.01);

        let gusty = weather::gusty_crosswind();
        let a = blows(gusty, 10.0, 1.0);
        let b = blows(gusty, 10.0, 1.001);
        assert!(a.is_finite() && (a - b).length() < 0.1, "gusts must be continuous");
        assert!(a.x > 0.0, "crosswind must blow toward +X");
    }

    #[test]
    fn headwind_reads_on_asi_and_shortens_takeoff() {
        let mut parked = FlightSim::new_on_runway();
        parked.weather = weather::headwind(15.0);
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

        let (calm_time, calm_gs) = run(Weather::default());
        let (wind_time, wind_gs) = run(weather::headwind(15.0));
        assert!(
            wind_time < calm_time && wind_gs < calm_gs,
            "headwind should reduce takeoff time and groundspeed: calm ({calm_time:.2}s, {calm_gs:.1} m/s) vs wind ({wind_time:.2}s, {wind_gs:.1} m/s)"
        );
    }

    #[test]
    fn crosswind_creates_lateral_force_and_weathercock_yaw() {
        let mut sim = airborne(300.0, 40.0, 0.0);
        sim.weather = weather::crosswind(15.0);
        let (force, torque) = forces(&sim);
        assert!(force.x > 0.0, "crosswind from left should push aircraft right: {}", force.x);
        assert!(torque.y > 0.0, "crosswind from left should yaw nose left into wind: {}", torque.y);
    }

    #[test]
    fn gusty_crosswind_does_not_flip_parked_aircraft() {
        let mut sim = FlightSim::new_on_runway();
        sim.weather = weather::gusty_crosswind();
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
