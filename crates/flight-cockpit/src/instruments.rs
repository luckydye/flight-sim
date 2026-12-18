//! Instrument readout mapping from flight state to physical gauge motion.

use flight_core::Instruments;
use std::f32::consts::{PI, TAU};

/// Total clockwise sweep of a standard 270-degree gauge.
pub const GAUGE_SWEEP: f32 = 1.5 * PI;
/// Needle angle at the low end of a 270-degree gauge (lower-left, 7:30 clock).
pub const GAUGE_START: f32 = -0.75 * PI;

/// Degrees-to-radians convenience constant.
pub const DEG: f32 = PI / 180.0;

/// Full-scale airspeed of the Cessna 172 airspeed indicator.
pub const ASI_MAX_KTS: f32 = 200.0;
/// Full-scale engine speed of the tachometer.
pub const TACH_MAX_RPM: f32 = 3000.0;
/// Full-scale vertical speed of the VSI.
pub const VSI_MAX_FPM: f32 = 2000.0;
/// Horizon card travel in meters of gauge displacement per radian of pitch.
pub const ATTITUDE_PITCH_SCALE: f32 = 0.24;

/// Maps a normalized fraction `0..=1` onto the 270-degree gauge sweep.
/// Angles use the gauge convention: 0 is straight up, positive is clockwise.
pub fn gauge_angle(fraction: f32) -> f32 {
    GAUGE_START + fraction.clamp(0.0, 1.0) * GAUGE_SWEEP
}

/// Airspeed indicator needle angle (0..200 knots over 270 degrees).
pub fn airspeed_needle_angle(airspeed_kts: f32) -> f32 {
    gauge_angle(airspeed_kts / ASI_MAX_KTS)
}

/// Tachometer needle angle (0..3000 RPM over 270 degrees).
pub fn tach_needle_angle(rpm: f32) -> f32 {
    gauge_angle(rpm / TACH_MAX_RPM)
}

/// Altimeter needles: `(hundreds_angle, thousands_angle)`.
///
/// The fast needle makes one revolution per 1000 ft; the short thick needle
/// makes one revolution per 10000 ft. Angles are clockwise from straight up.
pub fn altimeter_needle_angles(altitude_ft: f32) -> (f32, f32) {
    let hundreds = altitude_ft.rem_euclid(1000.0) / 1000.0 * TAU;
    let thousands = altitude_ft.rem_euclid(10000.0) / 10000.0 * TAU;
    (hundreds, thousands)
}

/// Turn coordinator miniature-aircraft bank angle (clockwise positive).
pub fn turn_bank_angle(roll_rad: f32) -> f32 {
    roll_rad.clamp(-1.2, 1.2)
}

/// Heading indicator card rotation around +Z (CCW when viewed by the pilot).
///
/// Marks are laid out clockwise with heading, so rotating the card CCW by the
/// current heading brings the current heading under the top lubber line.
pub fn heading_card_angle(heading_rad: f32) -> f32 {
    heading_rad
}

/// VSI needle angle: 0 at 9 o'clock, climbing clockwise through the top,
/// descending counter-clockwise through the bottom, both full scales at 3.
pub fn vsi_needle_angle(vsi_fpm: f32) -> f32 {
    -0.5 * PI + (vsi_fpm / VSI_MAX_FPM).clamp(-1.0, 1.0) * PI
}

/// Attitude indicator horizon offset in the gauge plane (meters, local +Y up).
/// Positive pitch pushes the horizon line down.
pub fn attitude_horizon_shift(pitch_rad: f32) -> f32 {
    -pitch_rad.clamp(-PI, PI) * ATTITUDE_PITCH_SCALE
}

/// All needle/card positions for one frame, computed independently of geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaugeReadouts {
    pub airspeed_angle: f32,
    /// Roll of the horizon card in radians (counter-clockwise in gauge plane).
    pub attitude_roll: f32,
    /// Horizon line offset in gauge plane meters (negative = down).
    pub attitude_horizon_shift: f32,
    pub altimeter_hundreds_angle: f32,
    pub altimeter_thousands_angle: f32,
    pub turn_bank_angle: f32,
    pub slip_ball: f32,
    pub heading_card_angle: f32,
    pub vsi_angle: f32,
    pub tach_angle: f32,
    /// Normalized engine speed used for vibration amplitude (0..~1.3).
    pub rpm_ratio: f32,
}

impl GaugeReadouts {
    /// Converts flight instruments and engine RPM into gauge motion.
    pub fn from_instruments(instruments: &Instruments, rpm: f32) -> Self {
        let (hundreds, thousands) = altimeter_needle_angles(instruments.altitude_ft);
        Self {
            airspeed_angle: airspeed_needle_angle(instruments.airspeed_kts),
            attitude_roll: instruments.roll_rad.clamp(-PI, PI),
            attitude_horizon_shift: attitude_horizon_shift(instruments.pitch_rad),
            altimeter_hundreds_angle: hundreds,
            altimeter_thousands_angle: thousands,
            turn_bank_angle: turn_bank_angle(instruments.roll_rad),
            slip_ball: instruments.slip_ball.clamp(-1.0, 1.0),
            heading_card_angle: heading_card_angle(instruments.heading_rad),
            vsi_angle: vsi_needle_angle(instruments.vsi_fpm),
            tach_angle: tach_needle_angle(rpm),
            rpm_ratio: (rpm / 2700.0).clamp(0.0, 1.3),
        }
    }
}
