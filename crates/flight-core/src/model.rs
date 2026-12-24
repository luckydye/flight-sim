//! An aircraft as its pilot reads it: the instruments' view of the engine's
//! flight model, which `level::cessna` describes the Cessna 172S to.
use crate::{AircraftState, ControlInput, Instruments};
use cheet_core::flight::Weather;
use glam::Vec3;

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
        let wind = Vec3::from_array(self.weather.wind_at(self.state.position.to_array(), self.time_s));
        self.state.orientation.inverse() * (self.state.velocity - wind)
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
