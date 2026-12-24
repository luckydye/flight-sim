//! Atmospheric wind, gusts and turbulence.

use glam::Vec3;

const KTS_TO_MPS: f32 = 0.514_444;
const SHEAR_FLOOR: f32 = 0.65;
const SHEAR_HEIGHT_M: f32 = 30.0;

/// Ambient weather seen by the aircraft.
///
/// `wind_world` is the mean wind vector in world coordinates (m/s), `gust_mps`
/// is the peak gust amplitude (m/s), and `turbulence` is a dimensionless
/// intensity in roughly 0..=1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Weather {
    pub wind_world: Vec3,
    pub gust_mps: f32,
    pub turbulence: f32,
}

impl Weather {
    /// No wind, no gusts, no turbulence.
    pub fn calm() -> Self {
        Self::default()
    }

    /// Steady wind blowing toward +Z, giving an aircraft facing -Z a headwind.
    pub fn headwind(kts: f32) -> Self {
        Self {
            wind_world: Vec3::new(0.0, 0.0, kts * KTS_TO_MPS),
            gust_mps: 0.0,
            turbulence: 0.0,
        }
    }

    /// Steady wind blowing toward +X, i.e. from the aircraft's left when
    /// facing -Z.
    pub fn crosswind(kts: f32) -> Self {
        Self {
            wind_world: Vec3::new(kts * KTS_TO_MPS, 0.0, 0.0),
            gust_mps: 0.0,
            turbulence: 0.0,
        }
    }

    /// A gusty crosswind: 10 kt from the left, 4 kt headwind, 3 m/s gusts and
    /// moderate turbulence.
    pub fn gusty_crosswind() -> Self {
        Self {
            wind_world: Vec3::new(10.0 * KTS_TO_MPS, 0.0, 4.0 * KTS_TO_MPS),
            gust_mps: 3.0,
            turbulence: 0.35,
        }
    }

    /// Wind vector at a world position and simulation time.
    ///
    /// Includes a surface boundary layer (0.65x at the ground ramping smoothly
    /// to 1.0x by 30 m) and smooth, deterministic multi-frequency gusts.
    pub fn wind_at(&self, pos: Vec3, time_s: f32) -> Vec3 {
        if self.wind_world == Vec3::ZERO && self.gust_mps == 0.0 && self.turbulence == 0.0 {
            return Vec3::ZERO;
        }

        let height_ratio = (pos.y.max(0.0) / SHEAR_HEIGHT_M).clamp(0.0, 1.0);
        let smooth = height_ratio * height_ratio * (3.0 - 2.0 * height_ratio);
        let shear = SHEAR_FLOOR + (1.0 - SHEAR_FLOOR) * smooth;

        let mut wind = self.wind_world;
        if self.gust_mps != 0.0 || self.turbulence != 0.0 {
            let amp = self.gust_mps + self.turbulence * 2.5;
            let t = time_s;
            let p = pos;
            let gx = 0.55 * (t * 1.7 + p.x * 0.05 + p.z * 0.031).sin()
                + 0.30 * (t * 3.1 + p.z * 0.11 - p.x * 0.07 + p.y * 0.05).sin()
                + 0.15 * (t * 5.3 + p.x * 0.17 + p.z * 0.09 - p.y * 0.11).sin();
            let gy = 0.45
                * (0.6 * (t * 2.3 + p.x * 0.08 + p.z * 0.06).sin()
                    + 0.4 * (t * 4.1 - p.z * 0.13 + p.y * 0.07).sin());
            let gz = 0.55 * (t * 1.9 - p.z * 0.04 + p.x * 0.029 + p.y * 0.03).sin()
                + 0.30 * (t * 3.7 + p.x * 0.09 - p.z * 0.07).sin()
                + 0.15 * (t * 6.1 + p.z * 0.15 + p.x * 0.11).sin();
            wind += Vec3::new(gx, gy, gz) * amp;
        }

        wind * shear
    }
}
