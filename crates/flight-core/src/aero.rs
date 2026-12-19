//! Lifting-surface aerodynamics for the Cessna 172S Skyhawk.
//!
//! Body axes match `lib.rs`: +X right, +Y up, -Z forward. Each panel is a
//! point lifting element; forces and moments are summed in `lib.rs`.

use glam::Vec3;

pub const GRAVITY: f32 = 9.80665;
pub const RHO_SL: f32 = 1.225;
pub const TEMP_LAPSE: f32 = 0.0065;
pub const TEMP_SL: f32 = 288.15;
pub const WING_AREA: f32 = 16.2;
pub const WING_SPAN: f32 = 11.0;
pub const ASPECT_RATIO: f32 = WING_SPAN * WING_SPAN / WING_AREA;
pub const OSWALD: f32 = 0.75;
pub const INDUCED_FACTOR: f32 = 1.0 / (std::f32::consts::PI * ASPECT_RATIO * OSWALD);
pub const DIHEDRAL: f32 = 1.73_f32 * std::f32::consts::PI / 180.0;
pub const VERTICAL_INCIDENCE: f32 = 1.5_f32 * std::f32::consts::PI / 180.0;
pub const WASHOUT: f32 = 2.0_f32 * std::f32::consts::PI / 180.0;
pub const CL_ALPHA: f32 = 5.2;
pub const STALL_ALPHA: f32 = 15.0_f32 * std::f32::consts::PI / 180.0;
pub const POST_STALL_DROP: f32 = 4.0;
pub const CD0_PANEL: f32 = 0.010;
pub const SIDE_FORCE_GAIN: f32 = 0.9;
/// Camber lift added per radian of flap deflection, scaled by panel flap_gain.
pub const FLAP_LIFT_GAIN: f32 = CL_ALPHA * 0.25;

/// ISA density in kg/m^3 for a geometric altitude in metres.
pub fn isa_density(altitude_m: f32) -> f32 {
    let h = altitude_m.max(0.0);
    let t = TEMP_SL - TEMP_LAPSE * h;
    assert!(t > 0.0, "ISA temperature must stay positive");
    RHO_SL * (t / TEMP_SL).powf(4.256)
}

/// Wieselsberger induced-drag ratio: 1 in free air, reduced near the ground.
pub fn ground_effect_factor(height_m: f32) -> f32 {
    let ratio = (2.0 * height_m.max(0.0) / WING_SPAN).clamp(0.0, 9.0);
    let reduction = 16.0 * ratio * ratio / (1.0 + 16.0 * ratio * ratio);
    reduction.clamp(0.3, 1.0)
}

/// Which structural element a surface belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SurfaceKind {
    WingInner,
    WingOuter,
    HorizontalTail,
    VerticalTail,
}

/// A single lifting panel.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceElement {
    pub kind: SurfaceKind,
    pub offset: Vec3,
    pub area: f32,
    pub cl0: f32,
    pub cl_alpha: f32,
    pub stall_alpha: f32,
    pub cd0: f32,
    pub normal: Vec3,
    pub washout: f32,
    pub flap_gain: f32,
    pub control_gain: f32,
}

/// Flow state shared by every surface during one evaluation.
#[derive(Clone, Copy, Debug)]
pub struct Flow {
    pub v_body: Vec3,
    pub omega: Vec3,
    pub rho: f32,
    pub ground: f32,
    pub downwash: f32,
}

/// Per-surface control deflections already resolved to this panel.
#[derive(Clone, Copy, Debug, Default)]
pub struct PanelControls {
    pub flap: f32,
    pub control: f32,
}

impl SurfaceElement {
    /// Local angle of attack seen by this panel, measured from its chord (-Z)
    /// toward its surface normal.
    pub fn local_alpha(&self, flow: &Flow, slipstream: Vec3) -> f32 {
        let v = flow.v_body + flow.omega.cross(self.offset) + slipstream;
        let chord_speed = v.dot(Vec3::NEG_Z);
        let normal_speed = v.dot(self.normal);
        let wash = if self.kind == SurfaceKind::HorizontalTail {
            flow.downwash
        } else {
            0.0
        };
        ((-normal_speed).atan2(chord_speed) - self.washout - wash).clamp(-1.4, 1.4)
    }

    /// Force, moment and lift coefficient in body axes for this panel.
    pub fn evaluate(
        &self,
        flow: &Flow,
        ctl: PanelControls,
        slipstream: Vec3,
    ) -> (Vec3, Vec3, f32) {
        let v = flow.v_body + flow.omega.cross(self.offset) + slipstream;
        let speed = v.length();
        if speed < 1e-3 {
            return (Vec3::ZERO, Vec3::ZERO, 0.0);
        }

        let alpha = self.local_alpha(flow, slipstream);
        let control = if self.kind == SurfaceKind::VerticalTail {
            -ctl.control * self.control_gain
        } else {
            ctl.control * self.control_gain
        };
        let a_eff = alpha + control;
        let flap_cl = ctl.flap * self.flap_gain * FLAP_LIFT_GAIN;

        let cl = self.panel_cl(a_eff) + flap_cl;
        let cd = self.panel_cd(cl, a_eff, flow.ground);

        let q = 0.5 * flow.rho * speed * speed * self.area;
        let v_hat = v / speed;
        let normal_perp = self.normal - v_hat * self.normal.dot(v_hat);
        let lift_dir = normal_perp.normalize_or_zero();

        let force = lift_dir * (q * cl) + (-v_hat) * (q * cd);
        let moment = self.offset.cross(force);
        (force, moment, cl)
    }

    /// Smooth lift curve: linear to the stall angle, then a soft drop.
    pub fn panel_cl(&self, alpha: f32) -> f32 {
        let a = alpha.abs();
        let peak = self.cl0 + self.cl_alpha * self.stall_alpha;
        if a <= self.stall_alpha {
            self.cl0 + self.cl_alpha * alpha
        } else {
            let drop = (peak - POST_STALL_DROP * (a - self.stall_alpha)).max(0.35 * peak);
            if alpha >= 0.0 {
                drop
            } else {
                -drop
            }
        }
    }

    /// Profile drag plus ground-effect-scaled induced drag.
    pub fn panel_cd(&self, cl: f32, alpha: f32, ground: f32) -> f32 {
        let induced = INDUCED_FACTOR * cl * cl * ground;
        let separation = if alpha.abs() > self.stall_alpha {
            0.5 * (alpha.abs() - self.stall_alpha)
        } else {
            0.0
        };
        self.cd0 + induced + separation
    }
}

fn wing(offset: Vec3, area: f32, outer: bool) -> SurfaceElement {
    let inward = if offset.x < 0.0 { 1.0 } else { -1.0 };
    SurfaceElement {
        kind: if outer { SurfaceKind::WingOuter } else { SurfaceKind::WingInner },
        offset,
        area,
        cl0: 0.28,
        cl_alpha: CL_ALPHA,
        stall_alpha: STALL_ALPHA,
        cd0: CD0_PANEL,
        normal: Vec3::new(inward * DIHEDRAL.sin(), DIHEDRAL.cos(), 0.0),
        washout: if outer { WASHOUT } else { 0.0 },
        flap_gain: if outer { 0.25 } else { 1.0 },
        control_gain: if outer { 0.16 } else { 0.0 },
    }
}

fn tail(
    kind: SurfaceKind,
    offset: Vec3,
    area: f32,
    normal: Vec3,
    cl_alpha: f32,
    stall_alpha: f32,
    control_gain: f32,
) -> SurfaceElement {
    SurfaceElement {
        kind,
        offset,
        area,
        cl0: 0.0,
        cl_alpha,
        stall_alpha,
        cd0: 0.008,
        normal,
        washout: 0.0,
        flap_gain: 0.0,
        control_gain,
    }
}

/// Cessna 172S geometry: four wing panels, horizontal and vertical tail.
pub fn cessna_surfaces() -> [SurfaceElement; 6] {
    let semi = WING_SPAN * 0.5;
    let vertical_normal = Vec3::new(
        VERTICAL_INCIDENCE.cos(),
        0.0,
        -VERTICAL_INCIDENCE.sin(),
    );
    [
        wing(Vec3::new(-semi * 0.5, 0.30, 0.08), 4.05, false),
        wing(Vec3::new(semi * 0.5, 0.30, 0.08), 4.05, false),
        wing(Vec3::new(-semi * 0.82, 0.55, 0.12), 4.05, true),
        wing(Vec3::new(semi * 0.82, 0.55, 0.12), 4.05, true),
        tail(
            SurfaceKind::HorizontalTail,
            Vec3::new(0.0, 0.15, 4.35),
            2.6,
            Vec3::Y,
            4.4,
            0.30,
            0.35,
        ),
        tail(
            SurfaceKind::VerticalTail,
            Vec3::new(0.0, 0.85, 4.25),
            2.0,
            vertical_normal,
            SIDE_FORCE_GAIN,
            0.30,
            0.22,
        ),
    ]
}

/// Fuselage parasite drag plus side force from sideslip.
pub fn fuselage(v_body: Vec3, rho: f32) -> Vec3 {
    let speed = v_body.length();
    if speed < 1e-3 {
        return Vec3::ZERO;
    }
    let q = 0.5 * rho * speed * speed;
    let beta = v_body.x.atan2((-v_body.z).max(0.1)).clamp(-1.4, 1.4);
    let drag = -v_body / speed * (q * 0.55 * 0.35);
    let side = Vec3::X * (-1.6 * beta * q * 0.35);
    drag + side
}

/// Convert a flap position in degrees into radians for the lifting surfaces.
pub fn flap_angle(flap_deg: f32) -> f32 {
    flap_deg.to_radians()
}
