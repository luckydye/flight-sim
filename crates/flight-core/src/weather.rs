//! The weathers to pick from. The runway points along -Z.
use cheet_core::flight::Weather;

const KNOTS: f32 = 0.514_444;

/// Down the runway, against an aircraft taking off.
pub fn headwind(knots: f32) -> Weather {
    Weather { wind: [0.0, 0.0, knots * KNOTS], ..Weather::default() }
}

/// Across the runway, from the left of an aircraft taking off.
pub fn crosswind(knots: f32) -> Weather {
    Weather { wind: [knots * KNOTS, 0.0, 0.0], ..Weather::default() }
}

/// 10 knots from the left and 4 ahead, with gusts and moderate turbulence.
pub fn gusty_crosswind() -> Weather {
    Weather { wind: [10.0 * KNOTS, 0.0, 4.0 * KNOTS], gust: 3.0, turbulence: 0.35 }
}
