//! Greybox 1:1 Cessna 172 cockpit and floating-origin world geometry.
//!
//! Coordinate system: right-handed, Y up, +X right, -Z forward. The pilot eye
//! is at the origin of cockpit-local space. All cockpit geometry is authored
//! directly in that space; world geometry is authored in absolute world
//! coordinates and then translated by `-aircraft_pos` (floating origin).

use crate::instruments::{GaugeReadouts, DEG};
use cheet_renderer::Vertex;
use flight_core::{ControlInput, Instruments};
use glam::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Material index for matte greybox surfaces.
pub const MATERIAL_MATTE: f32 = 0.0;

/// Cockpit-local pilot eye position.
pub const PILOT_EYE: Vec3 = Vec3::ZERO;

/// Forward (+Z toward the pilot) face of the instrument panel.
pub const PANEL_FRONT_Z: f32 = -0.58;
/// Panel horizontal center (the cabin is offset right of the pilot eye).
pub const PANEL_CENTER_X: f32 = 0.23;
/// Panel span in X and Y.
pub const PANEL_HALF_WIDTH: f32 = 0.50;
pub const PANEL_TOP_Y: f32 = -0.14;
pub const PANEL_BOTTOM_Y: f32 = -0.50;
/// Panel slab thickness behind the front face.
pub const PANEL_THICKNESS: f32 = 0.04;

/// Cabin center and half-width; the pilot eye sits in the left seat at X = 0.
pub const CABIN_CENTER_X: f32 = 0.23;
pub const CABIN_HALF_WIDTH: f32 = 0.51;
pub const SIDE_WALL_LEFT_X: f32 = -0.28;
pub const SIDE_WALL_RIGHT_X: f32 = 0.74;
/// Cabin half-width (distance from the cabin center to each sidewall).
pub const SIDE_WALL_X: f32 = CABIN_HALF_WIDTH;
/// Cabin floor height.
pub const FLOOR_Y: f32 = -0.86;
/// Cabin roof interior and windshield top frame height.
pub const ROOF_Y: f32 = 0.28;

/// Glare shield shelf thickness and forward overhang beyond the panel face.
pub const GLARE_SHIELD_THICKNESS: f32 = 0.025;
pub const GLARE_SHIELD_OVERHANG: f32 = 0.06;

/// Instrument gauge geometry dimensions (local gauge space, +Z toward pilot).
pub const GAUGE_RADIUS: f32 = 0.040;
pub const BEZEL_OUTER_RADIUS: f32 = 0.045;
pub const GAUGE_DIAL_Z: f32 = 0.026;
pub const GAUGE_TICK_Z: f32 = 0.029;
pub const GAUGE_NEEDLE_Z: f32 = 0.032;

/// Six-pack and tachometer panel layout (pilot cluster centered on X = 0).
pub const GAUGE_COLUMN_LEFT: f32 = -0.095;
pub const GAUGE_COLUMN_CENTER: f32 = 0.0;
pub const GAUGE_COLUMN_RIGHT: f32 = 0.095;
pub const GAUGE_ROW_TOP: f32 = -0.205;
pub const GAUGE_ROW_BOTTOM: f32 = -0.297;
pub const GAUGE_ROW_THIRD: f32 = -0.389;
pub const TACHOMETER_POSITION: [f32; 2] = [GAUGE_COLUMN_LEFT, GAUGE_ROW_THIRD];

/// Pilot and copilot yoke shaft exits at the panel face.
pub const PILOT_YOKE_SHAFT: Vec3 = Vec3::new(0.0, -0.395, PANEL_FRONT_Z);
pub const COPILOT_YOKE_SHAFT: Vec3 = Vec3::new(0.52, -0.395, PANEL_FRONT_Z);
/// Copilot seat center.
pub const COPILOT_SEAT_X: f32 = 0.52;
/// The eye in each of the aircraft's seats: the pilot's, then the copilot's.
pub const SEAT_EYES: [Vec3; 2] = [Vec3::ZERO, Vec3::new(COPILOT_SEAT_X, 0.0, 0.0)];

/// Throttle, mixture, and flap lever panel positions.
pub const THROTTLE_POSITION: [f32; 2] = [0.23, -0.455];
pub const MIXTURE_POSITION: [f32; 2] = [0.31, -0.455];
pub const FLAP_LEVER_POSITION: [f32; 2] = [0.39, -0.455];
/// Physical travel of the throttle and mixture plungers in meters.
pub const PLUNGER_TRAVEL: f32 = 0.085;

/// Center radio / GPS / transponder stack envelope.
pub const RADIO_STACK_CENTER_X: f32 = 0.29;
pub const RADIO_STACK_HALF_WIDTH: f32 = 0.11;
pub const RADIO_STACK_TOP_Y: f32 = -0.17;
pub const RADIO_STACK_BOTTOM_Y: f32 = -0.39;

/// Center pedestal body between the seats.
pub const PEDESTAL_CENTER: Vec3 = Vec3::new(0.27, -0.64, -0.48);
pub const PEDESTAL_HALF_EXTENTS: Vec3 = Vec3::new(0.06, 0.14, 0.10);

/// Vertical elevator trim wheel on the left side of the pedestal.
pub const TRIM_WHEEL_CENTER: Vec3 = Vec3::new(0.19, -0.58, -0.46);

/// Rudder pedal row (floor level) and travel with yaw input.
pub const RUDDER_PEDAL_Y: f32 = -0.74;
pub const RUDDER_PEDAL_Z: f32 = -0.62;
pub const RUDDER_PEDAL_TRAVEL: f32 = 0.035;

/// Simple copilot-side gauge row above the right yoke.
pub const COPILOT_GAUGE_LEFT_X: f32 = 0.46;
pub const COPILOT_GAUGE_RIGHT_X: f32 = 0.62;
pub const COPILOT_GAUGE_ROW_Y: f32 = -0.34;

/// Runway dimensions in world space.
pub const RUNWAY_HALF_WIDTH: f32 = 15.0;
pub const RUNWAY_LENGTH: f32 = 1500.0;
pub const RUNWAY_NEAR_Z: f32 = 150.0;
pub const RUNWAY_FAR_Z: f32 = RUNWAY_NEAR_Z - RUNWAY_LENGTH;
pub const RUNWAY_TOP_Y: f32 = 0.03;

/// Palette (linear-ish greybox colors).
pub const C_PANEL: Vec3 = Vec3::new(0.095, 0.10, 0.11);
pub const C_PANEL_LIGHT: Vec3 = Vec3::new(0.15, 0.155, 0.17);
pub const C_DARK: Vec3 = Vec3::new(0.045, 0.048, 0.054);
pub const C_GLARE: Vec3 = Vec3::new(0.032, 0.035, 0.04);
pub const C_PLASTIC: Vec3 = Vec3::new(0.038, 0.04, 0.045);
pub const C_RUBBER: Vec3 = Vec3::new(0.022, 0.022, 0.026);
pub const C_STEEL: Vec3 = Vec3::new(0.36, 0.37, 0.40);
pub const C_BEZEL: Vec3 = Vec3::new(0.105, 0.11, 0.12);
pub const C_RIM: Vec3 = Vec3::new(0.30, 0.31, 0.33);
pub const C_DIAL: Vec3 = Vec3::new(0.020, 0.023, 0.028);
pub const C_WHITE: Vec3 = Vec3::new(0.92, 0.92, 0.89);
pub const C_DIM_WHITE: Vec3 = Vec3::new(0.66, 0.67, 0.68);
pub const C_ORANGE: Vec3 = Vec3::new(0.95, 0.45, 0.06);
pub const C_RED: Vec3 = Vec3::new(0.72, 0.07, 0.05);
pub const C_GREEN: Vec3 = Vec3::new(0.12, 0.52, 0.21);
pub const C_YELLOW: Vec3 = Vec3::new(0.86, 0.70, 0.10);
pub const C_SKY: Vec3 = Vec3::new(0.075, 0.24, 0.48);
pub const C_HORIZON_GROUND: Vec3 = Vec3::new(0.34, 0.20, 0.085);
pub const C_WALL: Vec3 = Vec3::new(0.46, 0.47, 0.46);
pub const C_HEADLINER: Vec3 = Vec3::new(0.37, 0.38, 0.37);
pub const C_FLOOR: Vec3 = Vec3::new(0.075, 0.07, 0.065);
pub const C_SEAT: Vec3 = Vec3::new(0.14, 0.115, 0.10);
pub const C_SEAT_TRIM: Vec3 = Vec3::new(0.085, 0.075, 0.07);
pub const C_DISPLAY: Vec3 = Vec3::new(0.05, 0.105, 0.085);
pub const C_GRASS: Vec3 = Vec3::new(0.115, 0.175, 0.085);
pub const C_GRASS_STRIP: Vec3 = Vec3::new(0.145, 0.22, 0.105);
pub const C_ASPHALT: Vec3 = Vec3::new(0.24, 0.24, 0.25);
pub const C_TAXIWAY: Vec3 = Vec3::new(0.30, 0.30, 0.31);
pub const C_MARKING: Vec3 = Vec3::new(0.86, 0.86, 0.82);
pub const C_CONCRETE: Vec3 = Vec3::new(0.52, 0.52, 0.50);
pub const C_HANGAR_DOOR: Vec3 = Vec3::new(0.09, 0.10, 0.11);
pub const C_AIRFRAME: Vec3 = Vec3::new(0.79, 0.80, 0.81);
pub const C_ACCENT_BLUE: Vec3 = Vec3::new(0.085, 0.16, 0.34);
pub const C_PROP_BLADE: Vec3 = Vec3::new(0.055, 0.055, 0.062);

/// VFR world landmark palette.
pub const C_FIELD_MEADOW: Vec3 = Vec3::new(0.16, 0.27, 0.11);
pub const C_FIELD_OLIVE: Vec3 = Vec3::new(0.24, 0.25, 0.11);
pub const C_FIELD_WHEAT: Vec3 = Vec3::new(0.45, 0.35, 0.13);
pub const C_FIELD_SOIL: Vec3 = Vec3::new(0.28, 0.17, 0.095);
pub const C_FIELD_PASTURE: Vec3 = Vec3::new(0.20, 0.30, 0.14);
pub const C_ROAD: Vec3 = Vec3::new(0.12, 0.125, 0.13);
pub const C_LAKE: Vec3 = Vec3::new(0.07, 0.25, 0.30);
pub const C_TOWER_SHAFT: Vec3 = Vec3::new(0.72, 0.69, 0.61);
pub const C_TOWER_GLASS: Vec3 = Vec3::new(0.04, 0.10, 0.14);
pub const C_TOWER_ROOF: Vec3 = Vec3::new(0.14, 0.15, 0.17);
pub const C_HILL_GREEN: Vec3 = Vec3::new(0.17, 0.21, 0.16);
pub const C_HILL_BLUE: Vec3 = Vec3::new(0.16, 0.20, 0.24);
pub const C_TREE_DARK: Vec3 = Vec3::new(0.055, 0.13, 0.055);
pub const C_TREE_LIGHT: Vec3 = Vec3::new(0.09, 0.18, 0.075);
pub const C_TRUNK: Vec3 = Vec3::new(0.16, 0.105, 0.06);

/// Extent and landmark anchor constants for the VFR world.
pub const FIELD_MIN: f32 = -6000.0;
pub const FIELD_MAX: f32 = 6000.0;
pub const LAKE_CENTER_X: f32 = -1050.0;
pub const LAKE_CENTER_Z: f32 = -1050.0;
pub const LAKE_RADIUS_X: f32 = 400.0;
pub const LAKE_RADIUS_Z: f32 = 250.0;

/// Rigid transform helper used to place local greybox parts into a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub translation: Vec3,
    pub rotation: Quat,
}

impl Pose {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    pub fn new(translation: Vec3, rotation: Quat) -> Self {
        Self { translation, rotation }
    }

    pub fn at(translation: Vec3) -> Self {
        Self::new(translation, Quat::IDENTITY)
    }

    pub fn point(&self, p: Vec3) -> Vec3 {
        self.translation + self.rotation * p
    }

    pub fn direction(&self, d: Vec3) -> Vec3 {
        self.rotation * d
    }

    /// Composes a child pose expressed in this pose's local space.
    pub fn then(&self, child: &Pose) -> Pose {
        Pose::new(self.point(child.translation), self.rotation * child.rotation)
    }
}

/// Appends one vertex with matte material.
pub fn push_vertex(out: &mut Vec<Vertex>, position: Vec3, normal: Vec3, color: Vec3) {
    out.push(Vertex {
        position: position.to_array(),
        normal: normal.to_array(),
        color: color.to_array(),
        material: MATERIAL_MATTE,
    });
}

/// Appends one flat-shaded triangle. `a`, `b`, `c` are in `pose` local space.
pub fn push_tri(out: &mut Vec<Vertex>, pose: Pose, a: Vec3, b: Vec3, c: Vec3, color: Vec3) {
    let a = pose.point(a);
    let b = pose.point(b);
    let c = pose.point(c);
    let cross = (b - a).cross(c - a);
    assert!(cross.length_squared() > 1e-14, "degenerate triangle");
    let normal = cross.normalize();
    push_vertex(out, a, normal, color);
    push_vertex(out, b, normal, color);
    push_vertex(out, c, normal, color);
}

/// Appends one flat-shaded quad as two triangles (counter-clockwise winding).
pub fn push_quad(out: &mut Vec<Vertex>, pose: Pose, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: Vec3) {
    let a = pose.point(a);
    let b = pose.point(b);
    let c = pose.point(c);
    let d = pose.point(d);
    let cross = (b - a).cross(c - a);
    assert!(cross.length_squared() > 1e-14, "degenerate quad");
    let normal = cross.normalize();
    push_vertex(out, a, normal, color);
    push_vertex(out, b, normal, color);
    push_vertex(out, c, normal, color);
    push_vertex(out, a, normal, color);
    push_vertex(out, c, normal, color);
    push_vertex(out, d, normal, color);
}

/// Appends an axis-aligned-in-local-space box.
pub fn push_box(out: &mut Vec<Vertex>, pose: Pose, center: Vec3, half: Vec3, color: Vec3) {
    assert!(half.x > 0.0 && half.y > 0.0 && half.z > 0.0, "box half extents must be positive");
    let min = center - half;
    let max = center + half;
    // +X
    push_quad(out, pose, Vec3::new(max.x, min.y, min.z), Vec3::new(max.x, max.y, min.z), Vec3::new(max.x, max.y, max.z), Vec3::new(max.x, min.y, max.z), color);
    // -X
    push_quad(out, pose, Vec3::new(min.x, min.y, max.z), Vec3::new(min.x, max.y, max.z), Vec3::new(min.x, max.y, min.z), Vec3::new(min.x, min.y, min.z), color);
    // +Y
    push_quad(out, pose, Vec3::new(min.x, max.y, min.z), Vec3::new(min.x, max.y, max.z), Vec3::new(max.x, max.y, max.z), Vec3::new(max.x, max.y, min.z), color);
    // -Y
    push_quad(out, pose, Vec3::new(min.x, min.y, min.z), Vec3::new(max.x, min.y, min.z), Vec3::new(max.x, min.y, max.z), Vec3::new(min.x, min.y, max.z), color);
    // +Z
    push_quad(out, pose, Vec3::new(min.x, min.y, max.z), Vec3::new(max.x, min.y, max.z), Vec3::new(max.x, max.y, max.z), Vec3::new(min.x, max.y, max.z), color);
    // -Z
    push_quad(out, pose, Vec3::new(min.x, min.y, min.z), Vec3::new(min.x, max.y, min.z), Vec3::new(max.x, max.y, min.z), Vec3::new(max.x, min.y, min.z), color);
}

/// Appends a capped cylinder from local `a` to local `b`.
pub fn push_cylinder(out: &mut Vec<Vertex>, pose: &Pose, a: Vec3, b: Vec3, radius: f32, sides: usize, color: Vec3) {
    assert!(radius > 0.0, "cylinder radius must be positive");
    assert!(sides >= 3, "cylinder needs at least 3 sides");
    let axis = b - a;
    assert!(axis.length_squared() > 1e-12, "cylinder axis has zero length");
    let axis = axis.normalize();
    let reference = if axis.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let u = axis.cross(reference).normalize();
    let v = axis.cross(u);
    let ring = |center: Vec3, i: usize| -> Vec3 {
        let angle = TAU * i as f32 / sides as f32;
        center + u * (angle.cos() * radius) + v * (angle.sin() * radius)
    };
    for i in 0..sides {
        let i1 = (i + 1) % sides;
        push_quad(out, *pose, ring(a, i), ring(a, i1), ring(b, i1), ring(b, i), color);
    }
    for i in 0..sides {
        let i1 = (i + 1) % sides;
        push_tri(out, *pose, b, ring(b, i), ring(b, i1), color);
        push_tri(out, *pose, a, ring(a, i1), ring(a, i), color);
    }
}

/// Appends a rectangular beam spanning local points `a` to `b`.
pub fn push_beam(out: &mut Vec<Vertex>, pose: Pose, a: Vec3, b: Vec3, width: f32, depth: f32, color: Vec3) {
    let span = b - a;
    let length = span.length();
    assert!(length > 1e-6, "beam has zero length");
    let rotation = Quat::from_rotation_arc(Vec3::Y, span / length);
    let beam_pose = pose.then(&Pose::new((a + b) * 0.5, rotation));
    push_box(out, beam_pose, Vec3::ZERO, Vec3::new(width * 0.5, length * 0.5, depth * 0.5), color);
}

/// Appends a flat disc facing local +Z.
pub fn push_disc_z(out: &mut Vec<Vertex>, pose: &Pose, center: Vec3, radius: f32, sides: usize, color: Vec3) {
    assert!(radius > 0.0 && sides >= 3, "invalid disc");
    let normal = pose.direction(Vec3::Z);
    let c = pose.point(center);
    for i in 0..sides {
        let a0 = TAU * i as f32 / sides as f32;
        let a1 = TAU * (i + 1) as f32 / sides as f32;
        let p0 = pose.point(Vec3::new(
            center.x + a0.cos() * radius,
            center.y + a0.sin() * radius,
            center.z,
        ));
        let p1 = pose.point(Vec3::new(
            center.x + a1.cos() * radius,
            center.y + a1.sin() * radius,
            center.z,
        ));
        push_vertex(out, c, normal, color);
        push_vertex(out, p0, normal, color);
        push_vertex(out, p1, normal, color);
    }
}

/// Appends a flat annulus facing local +Z.
pub fn push_ring_z(
    out: &mut Vec<Vertex>,
    pose: &Pose,
    center: Vec3,
    inner_radius: f32,
    outer_radius: f32,
    sides: usize,
    color: Vec3,
) {
    assert!(inner_radius > 0.0 && outer_radius > inner_radius, "invalid ring radii");
    assert!(sides >= 3, "ring needs at least 3 sides");
    let normal = pose.direction(Vec3::Z);
    let point = |radius: f32, angle: f32| {
        pose.point(Vec3::new(
            center.x + angle.cos() * radius,
            center.y + angle.sin() * radius,
            center.z,
        ))
    };
    for i in 0..sides {
        let a0 = TAU * i as f32 / sides as f32;
        let a1 = TAU * (i + 1) as f32 / sides as f32;
        let i0 = point(inner_radius, a0);
        let o0 = point(outer_radius, a0);
        let o1 = point(outer_radius, a1);
        let i1 = point(inner_radius, a1);
        push_vertex(out, i0, normal, color);
        push_vertex(out, o0, normal, color);
        push_vertex(out, o1, normal, color);
        push_vertex(out, i0, normal, color);
        push_vertex(out, o1, normal, color);
        push_vertex(out, i1, normal, color);
    }
}

/// Appends a flat arc band facing local +Z. Angles are in gauge convention
/// (0 = straight up, positive clockwise) and `end >= start`.
pub fn push_arc_z(
    out: &mut Vec<Vertex>,
    pose: &Pose,
    z: f32,
    inner_radius: f32,
    outer_radius: f32,
    start_angle: f32,
    end_angle: f32,
    segments: usize,
    color: Vec3,
) {
    assert!(inner_radius > 0.0 && outer_radius > inner_radius, "invalid arc radii");
    assert!(segments >= 1 && end_angle >= start_angle, "invalid arc");
    let normal = pose.direction(Vec3::Z);
    let point = |radius: f32, angle: f32| {
        pose.point(Vec3::new(angle.sin() * radius, angle.cos() * radius, z))
    };
    for i in 0..segments {
        let t0 = i as f32 / segments as f32;
        let t1 = (i + 1) as f32 / segments as f32;
        let a0 = start_angle + (end_angle - start_angle) * t0;
        let a1 = start_angle + (end_angle - start_angle) * t1;
        let in0 = point(inner_radius, a0);
        let in1 = point(inner_radius, a1);
        let out1 = point(outer_radius, a1);
        let out0 = point(outer_radius, a0);
        push_vertex(out, in0, normal, color);
        push_vertex(out, in1, normal, color);
        push_vertex(out, out1, normal, color);
        push_vertex(out, in0, normal, color);
        push_vertex(out, out1, normal, color);
        push_vertex(out, out0, normal, color);
    }
}

/// Appends a radial tick facing local +Z at `angle` (gauge convention).
pub fn push_radial_tick(
    out: &mut Vec<Vertex>,
    pose: Pose,
    angle: f32,
    inner_radius: f32,
    outer_radius: f32,
    half_width: f32,
    z: f32,
    color: Vec3,
) {
    let d = Vec2::new(angle.sin(), angle.cos());
    let t = Vec2::new(angle.cos(), -angle.sin());
    let corner = |r: f32, side: f32| {
        Vec3::new(
            d.x * r + t.x * side * half_width,
            d.y * r + t.y * side * half_width,
            z,
        )
    };
    push_quad(
        out,
        pose,
        corner(inner_radius, -1.0),
        corner(inner_radius, 1.0),
        corner(outer_radius, 1.0),
        corner(outer_radius, -1.0),
        color,
    );
}

/// Appends a tapered 3D gauge needle (trapezoid extruded in Z) rooted at the
/// gauge center in `pose`. `angle` is clockwise from straight up.
pub fn push_needle(
    out: &mut Vec<Vertex>,
    pose: &Pose,
    z: f32,
    angle: f32,
    length: f32,
    tail: f32,
    counterweight_half_width: f32,
    tip_half_width: f32,
    color: Vec3,
) {
    let needle_pose = pose.then(&Pose::new(Vec3::new(0.0, 0.0, z), Quat::from_rotation_z(-angle)));
    let h = 0.001;
    let a = Vec2::new(-counterweight_half_width, -tail);
    let b = Vec2::new(counterweight_half_width, -tail);
    let c = Vec2::new(tip_half_width, length);
    let d = Vec2::new(-tip_half_width, length);
    let p = |v: Vec2, z: f32| Vec3::new(v.x, v.y, z);
    // Front face (+Z) and back face (-Z).
    push_quad(out, needle_pose, p(a, h), p(b, h), p(c, h), p(d, h), color);
    push_quad(out, needle_pose, p(b, -h), p(a, -h), p(d, -h), p(c, -h), color);
    // Side walls.
    let edges = [(a, b), (b, c), (c, d), (d, a)];
    for (u, v) in edges {
        push_quad(out, needle_pose, p(u, -h), p(v, -h), p(v, h), p(u, h), color);
    }
}

/// Appends a convex polygon in the local XY plane at local `z`, facing +Z.
pub fn push_polygon_z(out: &mut Vec<Vertex>, pose: Pose, z: f32, polygon: &[Vec2], color: Vec3) {
    if polygon.len() < 3 {
        return;
    }
    let normal = pose.direction(Vec3::Z);
    let p0 = pose.point(Vec3::new(polygon[0].x, polygon[0].y, z));
    for i in 1..polygon.len() - 1 {
        let b = pose.point(Vec3::new(polygon[i].x, polygon[i].y, z));
        let c = pose.point(Vec3::new(polygon[i + 1].x, polygon[i + 1].y, z));
        let area2 = (b - p0).cross(c - p0).dot(normal);
        if area2.abs() <= 1e-12 {
            continue;
        }
        if area2 > 0.0 {
            push_vertex(out, p0, normal, color);
            push_vertex(out, b, normal, color);
            push_vertex(out, c, normal, color);
        } else {
            push_vertex(out, p0, normal, color);
            push_vertex(out, c, normal, color);
            push_vertex(out, b, normal, color);
        }
    }
}

/// Counter-clockwise circle polygon in the XY plane.
pub fn circle_polygon(radius: f32, segments: usize) -> Vec<Vec2> {
    assert!(radius > 0.0 && segments >= 3, "invalid circle");
    (0..segments)
        .map(|i| {
            let angle = TAU * i as f32 / segments as f32;
            Vec2::new(angle.cos() * radius, angle.sin() * radius)
        })
        .collect()
}

/// Clips a convex polygon to the half-plane `normal.dot(p) >= offset`.
pub fn clip_polygon_halfplane(polygon: &[Vec2], normal: Vec2, offset: f32) -> Vec<Vec2> {
    let mut out = Vec::with_capacity(polygon.len() + 1);
    if polygon.is_empty() {
        return out;
    }
    let mut prev = polygon[polygon.len() - 1];
    let mut prev_inside = normal.dot(prev) >= offset;
    for &cur in polygon {
        let cur_inside = normal.dot(cur) >= offset;
        if cur_inside != prev_inside {
            let denom = normal.dot(cur - prev);
            assert!(denom.abs() > 1e-12, "half-plane clip denominator collapsed");
            let t = (offset - normal.dot(prev)) / denom;
            let intersection = prev + (cur - prev) * t;
            if (intersection - prev).length_squared() > 1e-12
                && (intersection - cur).length_squared() > 1e-12
            {
                out.push(intersection);
            }
        }
        if cur_inside {
            out.push(cur);
        }
        prev = cur;
        prev_inside = cur_inside;
    }
    out
}

/// Subtle high-frequency needle jitter driven by engine RPM.
pub fn needle_vibration(time_s: f32, rpm: f32, phase: f32) -> f32 {
    let vibration = (rpm / 2700.0).clamp(0.0, 1.3);
    let firing_hz = (rpm / 30.0).max(8.0);
    let t = time_s * TAU * firing_hz;
    0.0045 * vibration * (t + phase).sin() + 0.0022 * vibration * (t * 1.73 + phase * 1.9).sin()
}

// ---------------------------------------------------------------------------
// Instrument gauges
// ---------------------------------------------------------------------------

/// Builds a gauge bezel, dial face, and rim at `center` (world panel front).
/// Returns the gauge's local pose for adding ticks and needles.
pub fn build_gauge_base(out: &mut Vec<Vertex>, center: Vec3) -> Pose {
    let pose = Pose::at(center);
    push_cylinder(
        out,
        &pose,
        Vec3::new(0.0, 0.0, -0.004),
        Vec3::new(0.0, 0.0, 0.024),
        BEZEL_OUTER_RADIUS,
        32,
        C_BEZEL,
    );
    push_disc_z(out, &pose, Vec3::new(0.0, 0.0, GAUGE_DIAL_Z), GAUGE_RADIUS + 0.002, 40, C_DIAL);
    push_ring_z(
        out,
        &pose,
        Vec3::new(0.0, 0.0, GAUGE_DIAL_Z + 0.001),
        GAUGE_RADIUS - 0.001,
        BEZEL_OUTER_RADIUS,
        40,
        C_RIM,
    );
    pose
}

/// Airspeed indicator: 0..200 kt over 270 degrees with standard color arcs.
pub fn build_airspeed_gauge(out: &mut Vec<Vertex>, center: Vec3, needle_angle: f32) {
    let pose = build_gauge_base(out, center);
    for i in 0..=20 {
        let fraction = i as f32 / 20.0;
        let angle = crate::instruments::gauge_angle(fraction);
        let major = i % 2 == 0;
        let (inner, width) = if major { (0.0305, 0.0010) } else { (0.0340, 0.0006) };
        push_radial_tick(out, pose, angle, inner, 0.038, width, GAUGE_TICK_Z, C_WHITE);
    }
    let arc_z = GAUGE_TICK_Z - 0.0006;
    let arc = |kts: f32| crate::instruments::gauge_angle(kts / 200.0);
    push_arc_z(out, &pose, arc_z, 0.0240, 0.0262, arc(40.0), arc(85.0), 14, C_WHITE);
    push_arc_z(out, &pose, arc_z, 0.0266, 0.0290, arc(45.0), arc(129.0), 20, C_GREEN);
    push_arc_z(out, &pose, arc_z, 0.0266, 0.0290, arc(129.0), arc(163.0), 8, C_YELLOW);
    push_arc_z(out, &pose, arc_z, 0.0242, 0.0302, arc(163.0), arc(166.0), 2, C_RED);
    push_needle(out, &pose, GAUGE_NEEDLE_Z, needle_angle, 0.034, 0.011, 0.0036, 0.0008, C_WHITE);
    push_cylinder(out, &pose, Vec3::new(0.0, 0.0, 0.030), Vec3::new(0.0, 0.0, 0.037), 0.0065, 16, C_RIM);
}

/// What the model cockpit (assets/cessna-172) can't move itself: its parts
/// turn every needle, but the attitude indicator is painted on the shell.
/// The moving face is laid just in front of that paint, at the same place
/// on the panel as the greybox gauge.
pub fn build_model_cockpit_overlay(instruments: &Instruments, time_s: f32, rpm: f32, out: &mut Vec<Vertex>) {
    // The painted face is about at the needles' pivots (z -0.5625); the
    // card goes 1.5 mm in front of it.
    const FACE_Z: f32 = -0.561;
    let readouts = GaugeReadouts::from_instruments(instruments, rpm);
    let shake = needle_vibration(time_s, rpm, 1.1) * 0.35;
    let pose = Pose::at(Vec3::new(GAUGE_COLUMN_CENTER, GAUGE_ROW_TOP, FACE_Z - (GAUGE_DIAL_Z + 0.002)));
    build_attitude_face(out, pose, readouts.attitude_roll + shake, readouts.attitude_horizon_shift);
}

/// Attitude indicator: clipped sky/ground horizon card plus fixed aircraft symbol.
pub fn build_attitude_gauge(out: &mut Vec<Vertex>, center: Vec3, roll: f32, horizon_shift: f32) {
    let pose = build_gauge_base(out, center);
    build_attitude_face(out, pose, roll, horizon_shift);
}

/// The attitude indicator's face alone, without bezel or dial: the horizon
/// card, bank ticks and index, and the miniature aircraft. The model cockpit
/// paints a still face, so this is drawn over it.
pub fn build_attitude_face(out: &mut Vec<Vertex>, pose: Pose, roll: f32, horizon_shift: f32) {
    let card_radius = 0.0362;
    let card_z = GAUGE_DIAL_Z + 0.002;
    let shift = horizon_shift.clamp(-card_radius, card_radius);
    let sky_normal = Vec2::new(-roll.sin(), roll.cos());
    let horizon_dir = Vec2::new(roll.cos(), roll.sin());
    let circle = circle_polygon(card_radius, 40);
    let sky = clip_polygon_halfplane(&circle, sky_normal, shift);
    let ground = clip_polygon_halfplane(&circle, -sky_normal, -shift);
    push_polygon_z(out, pose, card_z, &sky, C_SKY);
    push_polygon_z(out, pose, card_z, &ground, C_HORIZON_GROUND);

    let chord_half = (card_radius * card_radius - shift * shift).max(0.0).sqrt();
    if chord_half > 1e-4 {
        let center_line = sky_normal * shift;
        let half_width = 0.0016;
        let z = card_z + 0.0006;
        let a = Vec3::new(center_line.x - horizon_dir.x * chord_half - sky_normal.x * half_width, center_line.y - horizon_dir.y * chord_half - sky_normal.y * half_width, z);
        let b = Vec3::new(center_line.x + horizon_dir.x * chord_half - sky_normal.x * half_width, center_line.y + horizon_dir.y * chord_half - sky_normal.y * half_width, z);
        let c = Vec3::new(center_line.x + horizon_dir.x * chord_half + sky_normal.x * half_width, center_line.y + horizon_dir.y * chord_half + sky_normal.y * half_width, z);
        let d = Vec3::new(center_line.x - horizon_dir.x * chord_half + sky_normal.x * half_width, center_line.y - horizon_dir.y * chord_half + sky_normal.y * half_width, z);
        push_quad(out, pose, a, b, c, d, C_WHITE);
    }

    // Fixed bank-angle ticks around the upper rim.
    for &deg in &[-60.0f32, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 60.0] {
        let angle = deg * DEG;
        let major = deg == 0.0 || deg.abs() == 30.0 || deg.abs() == 60.0;
        let inner = if major { 0.0328 } else { 0.0348 };
        let width = if major { 0.0011 } else { 0.0007 };
        push_radial_tick(out, pose, angle, inner, 0.0382, width, GAUGE_TICK_Z, C_WHITE);
    }
    // Fixed orange bank index at the top.
    let index_z = GAUGE_TICK_Z + 0.001;
    push_polygon_z(
        out,
        pose,
        index_z,
        &[
            Vec2::new(-0.0045, 0.0300),
            Vec2::new(0.0045, 0.0300),
            Vec2::new(0.0, 0.0400),
        ],
        C_ORANGE,
    );

    // Fixed miniature aircraft symbol (wings and center pip).
    let symbol_z = GAUGE_NEEDLE_Z - 0.001;
    let wing_y0 = -0.0005;
    let wing_y1 = 0.0024;
    push_quad(out, pose, Vec3::new(-0.0225, wing_y0, symbol_z), Vec3::new(-0.0045, wing_y0, symbol_z), Vec3::new(-0.0045, wing_y1, symbol_z), Vec3::new(-0.0225, wing_y1, symbol_z), C_ORANGE);
    push_quad(out, pose, Vec3::new(0.0045, wing_y0, symbol_z), Vec3::new(0.0225, wing_y0, symbol_z), Vec3::new(0.0225, wing_y1, symbol_z), Vec3::new(0.0045, wing_y1, symbol_z), C_ORANGE);
    push_box(out, pose, Vec3::new(0.0, 0.0008, symbol_z), Vec3::new(0.0028, 0.0028, 0.0012), C_ORANGE);
}

/// Altimeter: 10-unit drum dial with fast hundreds and slow thousands needles.
pub fn build_altimeter_gauge(out: &mut Vec<Vertex>, center: Vec3, hundreds_angle: f32, thousands_angle: f32) {
    let pose = build_gauge_base(out, center);
    for i in 0..50 {
        let angle = TAU * i as f32 / 50.0;
        let major = i % 5 == 0;
        let (inner, width) = if major { (0.0300, 0.0012) } else { (0.0342, 0.0006) };
        push_radial_tick(out, pose, angle, inner, 0.038, width, GAUGE_TICK_Z, C_WHITE);
    }
    push_needle(out, &pose, GAUGE_NEEDLE_Z - 0.0015, thousands_angle, 0.020, 0.010, 0.0052, 0.0022, C_DIM_WHITE);
    push_cylinder(out, &pose, Vec3::new(0.0, 0.0, 0.029), Vec3::new(0.0, 0.0, 0.0345), 0.0060, 16, C_RIM);
    push_needle(out, &pose, GAUGE_NEEDLE_Z + 0.0015, hundreds_angle, 0.034, 0.012, 0.0034, 0.0008, C_WHITE);
    push_cylinder(out, &pose, Vec3::new(0.0, 0.0, 0.032), Vec3::new(0.0, 0.0, 0.039), 0.0052, 16, C_RIM);
}

/// Turn coordinator: banking miniature aircraft plus slip/skid ball inclinometer.
pub fn build_turn_gauge(out: &mut Vec<Vertex>, center: Vec3, bank_angle: f32, slip_ball: f32) {
    let pose = build_gauge_base(out, center);
    for i in -6..=6 {
        let angle = i as f32 * 10.0 * DEG;
        let major = i % 3 == 0;
        let (inner, width) = if major { (0.0310, 0.0010) } else { (0.0345, 0.0006) };
        push_radial_tick(out, pose, angle, inner, 0.038, width, GAUGE_TICK_Z, C_WHITE);
    }

    // Miniature aircraft rotating with bank angle.
    let plane_pose = pose.then(&Pose::new(
        Vec3::new(0.0, 0.0, GAUGE_NEEDLE_Z),
        Quat::from_rotation_z(-bank_angle),
    ));
    push_box(out, plane_pose, Vec3::new(0.0, 0.0050, 0.0), Vec3::new(0.0190, 0.0016, 0.0012), C_WHITE);
    push_box(out, plane_pose, Vec3::new(0.0, -0.0090, 0.0), Vec3::new(0.0075, 0.0013, 0.0012), C_WHITE);
    push_box(out, plane_pose, Vec3::new(0.0, -0.0020, 0.0), Vec3::new(0.0016, 0.0130, 0.0012), C_WHITE);
    push_box(out, plane_pose, Vec3::new(-0.0190, 0.0050, 0.0), Vec3::new(0.0014, 0.0030, 0.0012), C_WHITE);
    push_box(out, plane_pose, Vec3::new(0.0190, 0.0050, 0.0), Vec3::new(0.0014, 0.0030, 0.0012), C_WHITE);
    push_box(out, plane_pose, Vec3::new(0.0, 0.0098, 0.0), Vec3::new(0.0030, 0.0022, 0.0012), C_ORANGE);

    // Inclinometer tube along the bottom of the dial.
    let bottom = PI;
    let half_span = 0.55;
    let housing_z = GAUGE_TICK_Z - 0.0008;
    let tube_z = GAUGE_TICK_Z;
    let ball_z = GAUGE_NEEDLE_Z;
    push_arc_z(out, &pose, housing_z, 0.016, 0.028, bottom - half_span, bottom + half_span, 16, C_DARK);
    push_arc_z(out, &pose, tube_z, 0.0195, 0.0250, bottom - half_span + 0.04, bottom + half_span - 0.04, 16, C_RIM);
    let wire_z = tube_z + 0.001;
    for &side in &[-0.085f32, 0.085] {
        push_radial_tick(out, pose, bottom + side, 0.0195, 0.0250, 0.0008, wire_z, C_WHITE);
    }
    let ball_angle = bottom - slip_ball.clamp(-1.0, 1.0) * 0.42;
    let ball_center = Vec3::new(ball_angle.sin() * 0.02225, ball_angle.cos() * 0.02225, ball_z);
    push_disc_z(out, &pose, ball_center, 0.0040, 16, C_PLASTIC);
    push_disc_z(out, &pose, ball_center + Vec3::new(-0.0012, 0.0012, 0.0006), 0.0011, 8, C_DIM_WHITE);
}

/// Heading indicator: rotating compass card with fixed lubber line.
pub fn build_heading_gauge(out: &mut Vec<Vertex>, center: Vec3, card_angle: f32) {
    let pose = build_gauge_base(out, center);
    let card_pose = pose.then(&Pose::new(
        Vec3::new(0.0, 0.0, GAUGE_TICK_Z - 0.0005),
        Quat::from_rotation_z(card_angle),
    ));
    // Minor 15-degree ticks, medium 30-degree ticks, long cardinal marks.
    for i in 0..24 {
        let angle = i as f32 * 15.0 * DEG;
        if i % 6 == 0 {
            let color = if i == 0 { C_ORANGE } else { C_WHITE };
            push_radial_tick(out, card_pose, angle, 0.0245, 0.0378, 0.0018, 0.0004, color);
        } else if i % 2 == 0 {
            push_radial_tick(out, card_pose, angle, 0.0300, 0.0378, 0.0010, 0.0004, C_WHITE);
        } else {
            push_radial_tick(out, card_pose, angle, 0.0338, 0.0378, 0.0006, 0.0004, C_DIM_WHITE);
        }
    }
    push_ring_z(
        out,
        &card_pose,
        Vec3::new(0.0, 0.0, 0.0002),
        0.0378,
        0.0392,
        40,
        C_RIM,
    );

    // Fixed lubber line and miniature aircraft reference at the top/center.
    let top_z = GAUGE_NEEDLE_Z;
    push_polygon_z(
        out,
        pose,
        top_z,
        &[
            Vec2::new(-0.0045, 0.0300),
            Vec2::new(0.0045, 0.0300),
            Vec2::new(0.0, 0.0395),
        ],
        C_ORANGE,
    );
    push_quad(out, pose, Vec3::new(-0.0165, -0.0008, top_z), Vec3::new(-0.0040, -0.0008, top_z), Vec3::new(-0.0040, 0.0018, top_z), Vec3::new(-0.0165, 0.0018, top_z), C_DIM_WHITE);
    push_quad(out, pose, Vec3::new(0.0040, -0.0008, top_z), Vec3::new(0.0165, -0.0008, top_z), Vec3::new(0.0165, 0.0018, top_z), Vec3::new(0.0040, 0.0018, top_z), C_DIM_WHITE);
    push_box(out, pose, Vec3::new(0.0, 0.0005, top_z), Vec3::new(0.0022, 0.0022, 0.0010), C_DIM_WHITE);
}

/// Vertical speed indicator: ±2000 fpm, 0 at 9 o'clock.
pub fn build_vsi_gauge(out: &mut Vec<Vertex>, center: Vec3, needle_angle: f32) {
    let pose = build_gauge_base(out, center);
    for i in 0..16 {
        let fraction = i as f32 / 8.0 - 1.0;
        let angle = -0.5 * PI + fraction * PI;
        let major = i % 2 == 0;
        let (inner, width) = if major { (0.0308, 0.0011) } else { (0.0345, 0.0006) };
        push_radial_tick(out, pose, angle, inner, 0.038, width, GAUGE_TICK_Z, C_WHITE);
    }
    push_needle(out, &pose, GAUGE_NEEDLE_Z, needle_angle, 0.034, 0.012, 0.0034, 0.0008, C_WHITE);
    push_cylinder(out, &pose, Vec3::new(0.0, 0.0, 0.030), Vec3::new(0.0, 0.0, 0.037), 0.0062, 16, C_RIM);
}

/// Tachometer: 0..3000 RPM over 270 degrees with green arc and red line.
pub fn build_tachometer_gauge(out: &mut Vec<Vertex>, center: Vec3, needle_angle: f32) {
    let pose = build_gauge_base(out, center);
    for i in 0..=30 {
        let fraction = i as f32 / 30.0;
        let angle = crate::instruments::gauge_angle(fraction);
        let major = i % 5 == 0;
        let (inner, width) = if major { (0.0302, 0.0011) } else { (0.0345, 0.0006) };
        push_radial_tick(out, pose, angle, inner, 0.038, width, GAUGE_TICK_Z, C_WHITE);
    }
    let arc_z = GAUGE_TICK_Z - 0.0006;
    let arc = |rpm: f32| crate::instruments::gauge_angle(rpm / 3000.0);
    push_arc_z(out, &pose, arc_z, 0.0255, 0.0288, arc(2100.0), arc(2700.0), 16, C_GREEN);
    push_arc_z(out, &pose, arc_z, 0.0242, 0.0300, arc(2700.0), arc(2850.0), 4, C_RED);
    push_needle(out, &pose, GAUGE_NEEDLE_Z, needle_angle, 0.034, 0.012, 0.0034, 0.0008, C_WHITE);
    push_cylinder(out, &pose, Vec3::new(0.0, 0.0, 0.030), Vec3::new(0.0, 0.0, 0.037), 0.0062, 16, C_RIM);
}

/// Builds all six-pack gauges and the tachometer with RPM needle vibration.
pub fn build_gauges(
    out: &mut Vec<Vertex>,
    readouts: &GaugeReadouts,
    time_s: f32,
    rpm: f32,
) {
    let z = PANEL_FRONT_Z;
    let asiv = needle_vibration(time_s, rpm, 0.0);
    let attv = needle_vibration(time_s, rpm, 1.1);
    let altv = needle_vibration(time_s, rpm, 2.3);
    let turnv = needle_vibration(time_s, rpm, 3.1);
    let hdgv = needle_vibration(time_s, rpm, 4.2);
    let vsiv = needle_vibration(time_s, rpm, 5.0);
    let tachv = needle_vibration(time_s, rpm, 0.5);

    build_airspeed_gauge(
        out,
        Vec3::new(GAUGE_COLUMN_LEFT, GAUGE_ROW_TOP, z),
        readouts.airspeed_angle + asiv,
    );
    build_attitude_gauge(
        out,
        Vec3::new(GAUGE_COLUMN_CENTER, GAUGE_ROW_TOP, z),
        readouts.attitude_roll + attv * 0.35,
        readouts.attitude_horizon_shift,
    );
    build_altimeter_gauge(
        out,
        Vec3::new(GAUGE_COLUMN_RIGHT, GAUGE_ROW_TOP, z),
        readouts.altimeter_hundreds_angle + altv,
        readouts.altimeter_thousands_angle + altv * 0.3,
    );
    build_turn_gauge(
        out,
        Vec3::new(GAUGE_COLUMN_LEFT, GAUGE_ROW_BOTTOM, z),
        readouts.turn_bank_angle + turnv * 0.5,
        readouts.slip_ball,
    );
    build_heading_gauge(
        out,
        Vec3::new(GAUGE_COLUMN_CENTER, GAUGE_ROW_BOTTOM, z),
        readouts.heading_card_angle + hdgv,
    );
    build_vsi_gauge(
        out,
        Vec3::new(GAUGE_COLUMN_RIGHT, GAUGE_ROW_BOTTOM, z),
        readouts.vsi_angle + vsiv,
    );
    build_tachometer_gauge(
        out,
        Vec3::new(TACHOMETER_POSITION[0], TACHOMETER_POSITION[1], z),
        readouts.tach_angle + tachv * 1.6,
    );

    // Simple copilot-side gauges above the right yoke.
    build_altimeter_gauge(
        out,
        Vec3::new(COPILOT_GAUGE_LEFT_X, COPILOT_GAUGE_ROW_Y, z),
        readouts.altimeter_hundreds_angle + altv,
        readouts.altimeter_thousands_angle + altv * 0.3,
    );
    build_vsi_gauge(
        out,
        Vec3::new(COPILOT_GAUGE_RIGHT_X, COPILOT_GAUGE_ROW_Y, z),
        readouts.vsi_angle + vsiv,
    );
}

// ---------------------------------------------------------------------------
// Cockpit shell and controls
// ---------------------------------------------------------------------------

/// Builds the fixed cabin shell: floor, side walls, window sills, pillars,
/// roof, rear bulkhead, center pedestal, and both seats.
pub fn build_cabin(out: &mut Vec<Vertex>) {
    let id = Pose::IDENTITY;

    // Floor.
    push_box(
        out,
        id,
        Vec3::new(CABIN_CENTER_X, FLOOR_Y - 0.02, 0.10),
        Vec3::new(CABIN_HALF_WIDTH, 0.02, 0.72),
        C_FLOOR,
    );

    // Center pedestal between the seats, with a recessed left bay for the
    // elevator trim wheel.
    push_box(out, id, PEDESTAL_CENTER, PEDESTAL_HALF_EXTENTS, C_PANEL);
    push_box(
        out,
        id,
        Vec3::new(0.19, -0.73, -0.48),
        Vec3::new(0.02, 0.05, 0.10),
        C_PANEL,
    );

    // Door/side panels, window sills, armrests, roof rails, and B-pillars.
    for &(wall_x, inward) in &[(SIDE_WALL_LEFT_X, 1.0f32), (SIDE_WALL_RIGHT_X, -1.0)] {
        push_box(
            out,
            id,
            Vec3::new(wall_x - inward * 0.02, -0.60, 0.11),
            Vec3::new(0.02, 0.26, 0.71),
            C_WALL,
        );
        // Window sill cap.
        push_box(
            out,
            id,
            Vec3::new(wall_x + inward * 0.03, -0.345, 0.11),
            Vec3::new(0.03, 0.018, 0.71),
            C_DARK,
        );
        // Armrest on the door.
        push_box(
            out,
            id,
            Vec3::new(wall_x + inward * 0.02, -0.46, 0.10),
            Vec3::new(0.03, 0.025, 0.28),
            C_SEAT_TRIM,
        );
        // Roof side rail.
        push_box(
            out,
            id,
            Vec3::new(wall_x, ROOF_Y, 0.11),
            Vec3::new(0.03, 0.02, 0.71),
            C_WALL,
        );
        // Rear side pillar (B-pillar) framing the rear edge of the side window.
        push_box(
            out,
            id,
            Vec3::new(wall_x, -0.03, 0.62),
            Vec3::new(0.025, 0.31, 0.04),
            C_WALL,
        );
    }

    // Roof/headliner.
    push_box(
        out,
        id,
        Vec3::new(CABIN_CENTER_X, ROOF_Y + 0.025, 0.30),
        Vec3::new(CABIN_HALF_WIDTH, 0.025, 0.52),
        C_HEADLINER,
    );
    // Rear bulkhead.
    push_box(
        out,
        id,
        Vec3::new(CABIN_CENTER_X, -0.29, 0.82),
        Vec3::new(CABIN_HALF_WIDTH, 0.57, 0.03),
        C_WALL,
    );
    // Sloped windshield A-pillars, leaving the forward view clear.
    for &x in &[SIDE_WALL_LEFT_X + 0.01, SIDE_WALL_RIGHT_X - 0.01] {
        let bottom = Vec3::new(x, PANEL_TOP_Y, -0.60);
        let top = Vec3::new(x, ROOF_Y, -0.22);
        push_beam(out, id, bottom, top, 0.04, 0.05, C_WALL);
    }
    // Windshield top frame.
    push_box(
        out,
        id,
        Vec3::new(CABIN_CENTER_X, ROOF_Y, -0.21),
        Vec3::new(CABIN_HALF_WIDTH, 0.02, 0.03),
        C_WALL,
    );

    // Pilot (left) and copilot (right) seats.
    for &seat_x in &[0.0, COPILOT_SEAT_X] {
        push_box(
            out,
            id,
            Vec3::new(seat_x, -0.72, 0.18),
            Vec3::new(0.14, 0.14, 0.16),
            C_SEAT_TRIM,
        );
        push_box(
            out,
            id,
            Vec3::new(seat_x, -0.58, 0.18),
            Vec3::new(0.18, 0.05, 0.20),
            C_SEAT,
        );
        let back_pose = Pose::new(
            Vec3::new(seat_x, -0.30, 0.38),
            Quat::from_rotation_x(0.12),
        );
        push_box(out, back_pose, Vec3::ZERO, Vec3::new(0.17, 0.28, 0.05), C_SEAT);
        push_box(
            out,
            back_pose,
            Vec3::new(0.0, 0.27, 0.04),
            Vec3::new(0.09, 0.07, 0.04),
            C_SEAT,
        );
    }
}

/// Builds the glare shield shelf, defrost vents, and magnetic compass.
pub fn build_glareshield(out: &mut Vec<Vertex>) {
    let id = Pose::IDENTITY;
    let shield_back_z = PANEL_FRONT_Z - PANEL_THICKNESS;
    let shield_front_z = PANEL_FRONT_Z + GLARE_SHIELD_OVERHANG;
    let shield_center_z = (shield_back_z + shield_front_z) * 0.5;
    let shield_half_depth = (shield_front_z - shield_back_z) * 0.5;
    let shield_center_y = PANEL_TOP_Y + GLARE_SHIELD_THICKNESS * 0.5;

    // Main cowl shelf sitting directly on the panel top.
    push_box(
        out,
        id,
        Vec3::new(PANEL_CENTER_X, shield_center_y, shield_center_z),
        Vec3::new(
            PANEL_HALF_WIDTH,
            GLARE_SHIELD_THICKNESS * 0.5,
            shield_half_depth,
        ),
        C_GLARE,
    );
    // Dark front lip at the panel-top edge.
    push_box(
        out,
        id,
        Vec3::new(PANEL_CENTER_X, PANEL_TOP_Y + 0.006, shield_front_z - 0.006),
        Vec3::new(PANEL_HALF_WIDTH, 0.006, 0.006),
        C_DARK,
    );
    // Defrost vents on the top surface, clear of the compass.
    for &x in &[0.11f32, 0.35] {
        push_box(
            out,
            id,
            Vec3::new(
                x,
                PANEL_TOP_Y + GLARE_SHIELD_THICKNESS + 0.001,
                -0.57,
            ),
            Vec3::new(0.045, 0.002, 0.014),
            C_DARK,
        );
    }

    // Magnetic compass housing on the cabin centerline.
    push_box(
        out,
        id,
        Vec3::new(CABIN_CENTER_X, -0.112, -0.55),
        Vec3::new(0.038, 0.006, 0.032),
        C_PLASTIC,
    );
    push_box(
        out,
        id,
        Vec3::new(CABIN_CENTER_X, -0.10, -0.55),
        Vec3::new(0.030, 0.020, 0.026),
        C_PLASTIC,
    );
    push_disc_z(
        out,
        &id,
        Vec3::new(CABIN_CENTER_X, -0.10, -0.5235),
        0.019,
        24,
        C_DIM_WHITE,
    );
    push_box(
        out,
        id,
        Vec3::new(CABIN_CENTER_X, -0.079, -0.5225),
        Vec3::new(0.0018, 0.007, 0.001),
        C_RED,
    );
}

/// Builds the instrument panel slab, radio stack, switch row, copilot
/// glovebox, and mounting screws.
pub fn build_panel(out: &mut Vec<Vertex>) {
    let id = Pose::IDENTITY;
    let center_y = (PANEL_TOP_Y + PANEL_BOTTOM_Y) * 0.5;
    let half_height = (PANEL_TOP_Y - PANEL_BOTTOM_Y) * 0.5;
    push_box(
        out,
        id,
        Vec3::new(
            PANEL_CENTER_X,
            center_y,
            PANEL_FRONT_Z - PANEL_THICKNESS * 0.5,
        ),
        Vec3::new(PANEL_HALF_WIDTH, half_height, PANEL_THICKNESS * 0.5),
        C_PANEL,
    );

    // Center radio / GPS / transponder stack.
    let stack_half_height = (RADIO_STACK_TOP_Y - RADIO_STACK_BOTTOM_Y) * 0.5;
    let stack_center_y = (RADIO_STACK_TOP_Y + RADIO_STACK_BOTTOM_Y) * 0.5;
    push_box(
        out,
        id,
        Vec3::new(RADIO_STACK_CENTER_X, stack_center_y, -0.575),
        Vec3::new(RADIO_STACK_HALF_WIDTH, stack_half_height, 0.018),
        C_DARK,
    );
    let unit_centers = [-0.194f32, -0.246, -0.298, -0.350];
    for (index, &unit_y) in unit_centers.iter().enumerate() {
        push_box(
            out,
            id,
            Vec3::new(RADIO_STACK_CENTER_X, unit_y, -0.556),
            Vec3::new(0.104, 0.022, 0.002),
            C_PLASTIC,
        );
        let display_half_width = if index == 0 { 0.068 } else { 0.056 };
        push_box(
            out,
            id,
            Vec3::new(RADIO_STACK_CENTER_X - 0.012, unit_y + 0.004, -0.553),
            Vec3::new(display_half_width, 0.012, 0.0015),
            C_DISPLAY,
        );
        for &knob_x in &[0.360f32, 0.382] {
            push_cylinder(
                out,
                &id,
                Vec3::new(knob_x, unit_y - 0.006, -0.556),
                Vec3::new(knob_x, unit_y - 0.006, -0.544),
                0.007,
                12,
                C_PLASTIC,
            );
            push_disc_z(
                out,
                &id,
                Vec3::new(knob_x, unit_y - 0.006, -0.5435),
                0.0045,
                10,
                C_RIM,
            );
        }
    }

    // Lower-left switch row: master, ignition key, and light rockers.
    let switch_y = -0.465;
    push_box(
        out,
        id,
        Vec3::new(-0.22, switch_y, -0.576),
        Vec3::new(0.022, 0.014, 0.006),
        C_DARK,
    );
    push_box(
        out,
        id,
        Vec3::new(-0.22, switch_y, -0.569),
        Vec3::new(0.018, 0.011, 0.004),
        C_RED,
    );
    push_cylinder(
        out,
        &id,
        Vec3::new(-0.15, switch_y, -0.578),
        Vec3::new(-0.15, switch_y, -0.562),
        0.012,
        16,
        C_STEEL,
    );
    push_box(
        out,
        id,
        Vec3::new(-0.15, switch_y, -0.560),
        Vec3::new(0.003, 0.008, 0.002),
        C_DARK,
    );
    for &x in &[-0.06f32, 0.02, 0.10] {
        push_box(
            out,
            id,
            Vec3::new(x, switch_y, -0.576),
            Vec3::new(0.017, 0.012, 0.006),
            C_DARK,
        );
        push_box(
            out,
            id,
            Vec3::new(x, switch_y, -0.569),
            Vec3::new(0.013, 0.009, 0.004),
            C_WHITE,
        );
    }

    // Copilot glovebox above the right yoke.
    push_box(
        out,
        id,
        Vec3::new(0.57, -0.21, -0.576),
        Vec3::new(0.10, 0.055, 0.01),
        C_DARK,
    );
    push_box(
        out,
        id,
        Vec3::new(0.57, -0.21, -0.565),
        Vec3::new(0.095, 0.05, 0.004),
        C_PANEL_LIGHT,
    );
    push_box(
        out,
        id,
        Vec3::new(0.57, -0.235, -0.559),
        Vec3::new(0.018, 0.007, 0.004),
        C_STEEL,
    );

    // Panel mounting screws.
    for &x in &[-0.255f32, 0.715] {
        for &y in &[-0.17f32, -0.47] {
            push_cylinder(
                out,
                &id,
                Vec3::new(x, y, -0.581),
                Vec3::new(x, y, -0.573),
                0.008,
                12,
                C_STEEL,
            );
        }
    }
}

/// Builds the animated pilot and copilot two-axis yokes with subtle RPM
/// vibration, both linked to the same pitch/roll controls.
///
/// `vibration_offset` and `vibration_roll`/`vibration_pitch` are tiny jitter
/// terms computed from engine RPM by the caller.
pub fn build_yoke(
    out: &mut Vec<Vertex>,
    controls: &ControlInput,
    vibration_offset: Vec3,
    vibration_roll: f32,
    vibration_pitch: f32,
) {
    let id = Pose::IDENTITY;
    let pitch = controls.pitch.clamp(-1.0, 1.0);
    let roll = controls.roll.clamp(-1.0, 1.0);

    for &shaft_x in &[PILOT_YOKE_SHAFT.x, COPILOT_YOKE_SHAFT.x] {
        let hub = Vec3::new(
            shaft_x + vibration_offset.x,
            PILOT_YOKE_SHAFT.y + vibration_offset.y,
            -0.36 + pitch * 0.055 + vibration_offset.z,
        );
        // Control column shaft from the panel face to the yoke hub.
        push_cylinder(
            out,
            &id,
            Vec3::new(shaft_x, PILOT_YOKE_SHAFT.y, PANEL_FRONT_Z),
            hub,
            0.015,
            16,
            C_STEEL,
        );
        let rotation = Quat::from_rotation_z(-roll * 1.15 + vibration_roll)
            * Quat::from_rotation_x(vibration_pitch);
        let pose = Pose::new(hub, rotation);

        // Hub block and emblem cap.
        push_box(out, pose, Vec3::ZERO, Vec3::new(0.052, 0.034, 0.028), C_PLASTIC);
        push_cylinder(
            out,
            &pose,
            Vec3::new(0.0, 0.0, 0.026),
            Vec3::new(0.0, 0.0, 0.038),
            0.023,
            20,
            C_STEEL,
        );
        push_disc_z(out, &pose, Vec3::new(0.0, 0.0, 0.0385), 0.013, 16, C_DARK);

        // Gently swept yoke arms.
        let left_arm = pose.then(&Pose::new(
            Vec3::new(-0.102, 0.014, 0.0),
            Quat::from_rotation_z(-0.16),
        ));
        push_box(out, left_arm, Vec3::ZERO, Vec3::new(0.066, 0.019, 0.017), C_PLASTIC);
        let right_arm = pose.then(&Pose::new(
            Vec3::new(0.102, 0.014, 0.0),
            Quat::from_rotation_z(0.16),
        ));
        push_box(out, right_arm, Vec3::ZERO, Vec3::new(0.066, 0.019, 0.017), C_PLASTIC);

        // Vertical hand grips and thumb buttons.
        for &side in &[-1.0f32, 1.0] {
            let x = side * 0.165;
            push_cylinder(
                out,
                &pose,
                Vec3::new(x, -0.040, 0.010),
                Vec3::new(x, 0.095, 0.032),
                0.0195,
                16,
                C_RUBBER,
            );
            let button_color = if side < 0.0 { C_RED } else { C_STEEL };
            push_cylinder(
                out,
                &pose,
                Vec3::new(x, 0.075, 0.032),
                Vec3::new(x, 0.075, 0.048),
                0.0075,
                12,
                button_color,
            );
        }
    }
}

/// Builds one push/pull plunger knob whose shaft travels outward from panel.
pub fn build_plunger(
    out: &mut Vec<Vertex>,
    x: f32,
    y: f32,
    extension: f32,
    travel: f32,
    knob_color: Vec3,
    cap_color: Vec3,
) {
    let id = Pose::IDENTITY;
    let extension = extension.clamp(0.0, 1.0);
    let knob_z = PANEL_FRONT_Z + 0.018 + extension * travel;
    let face_z = PANEL_FRONT_Z + 0.002;
    push_ring_z(out, &id, Vec3::new(x, y, face_z), 0.011, 0.024, 24, C_RIM);
    push_disc_z(out, &id, Vec3::new(x, y, face_z + 0.0002), 0.011, 20, C_DARK);
    push_cylinder(
        out,
        &id,
        Vec3::new(x, y, face_z + 0.0002),
        Vec3::new(x, y, knob_z - 0.012),
        0.0065,
        14,
        C_STEEL,
    );
    push_cylinder(
        out,
        &id,
        Vec3::new(x, y, knob_z - 0.014),
        Vec3::new(x, y, knob_z + 0.014),
        0.018,
        24,
        knob_color,
    );
    push_disc_z(out, &id, Vec3::new(x, y, knob_z + 0.0145), 0.010, 20, cap_color);
}

/// Builds the animated throttle and mixture plungers.
pub fn build_power_controls(out: &mut Vec<Vertex>, controls: &ControlInput) {
    let throttle = controls.throttle.clamp(0.0, 1.0);
    let mixture = controls.mixture.clamp(0.0, 1.0);
    build_plunger(
        out,
        THROTTLE_POSITION[0],
        THROTTLE_POSITION[1],
        throttle,
        PLUNGER_TRAVEL,
        C_PLASTIC,
        C_WHITE,
    );
    build_plunger(
        out,
        MIXTURE_POSITION[0],
        MIXTURE_POSITION[1],
        mixture,
        PLUNGER_TRAVEL,
        C_RED,
        C_WHITE,
    );
}

/// Builds the animated flap lever (0..=3 detents) and rotating trim wheel.
pub fn build_flap_and_trim(out: &mut Vec<Vertex>, controls: &ControlInput) {
    let id = Pose::IDENTITY;
    let flap_x = FLAP_LEVER_POSITION[0];
    let flap_y = FLAP_LEVER_POSITION[1];

    // Vertical flap lever slot on the lower panel.
    push_box(
        out,
        id,
        Vec3::new(flap_x, flap_y, PANEL_FRONT_Z + 0.004),
        Vec3::new(0.014, 0.043, 0.004),
        C_PLASTIC,
    );
    push_box(
        out,
        id,
        Vec3::new(flap_x, flap_y, PANEL_FRONT_Z + 0.008),
        Vec3::new(0.006, 0.038, 0.002),
        C_RUBBER,
    );
    for i in 0..4 {
        let notch_y = flap_y + 0.036 - i as f32 * 0.024;
        push_box(
            out,
            id,
            Vec3::new(flap_x, notch_y, PANEL_FRONT_Z + 0.010),
            Vec3::new(0.010, 0.0018, 0.0015),
            C_STEEL,
        );
    }

    // Lever: 0 = up/forward, 3 = down/aft.
    let flap_fraction = controls.flaps.min(3) as f32 / 3.0;
    let handle_y = flap_y + 0.030 - flap_fraction * 0.060;
    let pivot = Vec3::new(flap_x, flap_y, PANEL_FRONT_Z + 0.002);
    let handle = Vec3::new(flap_x, handle_y, PANEL_FRONT_Z + 0.082);
    push_cylinder(out, &id, pivot, handle, 0.006, 12, C_STEEL);
    let handle_pose = Pose::new(handle, Quat::from_rotation_x(-0.2));
    push_box(out, handle_pose, Vec3::ZERO, Vec3::new(0.022, 0.012, 0.014), C_PLASTIC);
    push_box(
        out,
        handle_pose,
        Vec3::new(0.0, 0.013, 0.0),
        Vec3::new(0.012, 0.002, 0.006),
        C_WHITE,
    );

    // Vertical elevator trim wheel on the left side of the pedestal, rotating
    // about the lateral X axis with a crank pin so motion is readable.
    let trim = controls.trim.clamp(-1.0, 1.0);
    let wheel_pose = Pose::new(TRIM_WHEEL_CENTER, Quat::from_rotation_x(trim * TAU * 2.0));
    push_cylinder(
        out,
        &wheel_pose,
        Vec3::new(-0.014, 0.0, 0.0),
        Vec3::new(0.014, 0.0, 0.0),
        0.052,
        28,
        C_PLASTIC,
    );
    push_cylinder(
        out,
        &wheel_pose,
        Vec3::new(-0.020, 0.036, 0.0),
        Vec3::new(0.020, 0.036, 0.0),
        0.007,
        12,
        C_STEEL,
    );
    push_box(
        out,
        wheel_pose,
        Vec3::new(0.0, 0.047, 0.0),
        Vec3::new(0.014, 0.006, 0.010),
        C_WHITE,
    );
    // Axle connecting the wheel to the pedestal body.
    push_cylinder(
        out,
        &id,
        Vec3::new(0.204, TRIM_WHEEL_CENTER.y, TRIM_WHEEL_CENTER.z),
        Vec3::new(0.21, TRIM_WHEEL_CENTER.y, TRIM_WHEEL_CENTER.z),
        0.010,
        12,
        C_STEEL,
    );
}

/// Builds the four rudder pedals, moving with yaw input.
pub fn build_rudder_pedals(out: &mut Vec<Vertex>, controls: &ControlInput) {
    let id = Pose::IDENTITY;
    let yaw = controls.yaw.clamp(-1.0, 1.0);
    let pairs = [(-0.09f32, 0.09f32), (0.43f32, 0.61f32)];
    for &(left_x, right_x) in &pairs {
        for &(x, direction) in &[(left_x, 1.0f32), (right_x, -1.0f32)] {
            let z = RUDDER_PEDAL_Z + direction * yaw * RUDDER_PEDAL_TRAVEL;
            let pedal_pose = Pose::new(
                Vec3::new(x, RUDDER_PEDAL_Y, z),
                Quat::from_rotation_x(-0.18),
            );
            push_box(
                out,
                pedal_pose,
                Vec3::ZERO,
                Vec3::new(0.040, 0.085, 0.012),
                C_RUBBER,
            );
            push_box(
                out,
                pedal_pose,
                Vec3::new(0.0, 0.0, -0.014),
                Vec3::new(0.043, 0.088, 0.004),
                C_STEEL,
            );
            let bottom = pedal_pose.point(Vec3::new(0.0, -0.085, 0.0));
            push_beam(
                out,
                id,
                bottom,
                Vec3::new(x, FLOOR_Y, z - 0.02),
                0.03,
                0.03,
                C_STEEL,
            );
            push_box(
                out,
                id,
                Vec3::new(x, FLOOR_Y + 0.02, z - 0.02),
                Vec3::new(0.03, 0.02, 0.03),
                C_DARK,
            );
        }
    }
}

/// Builds the 1:1 greybox exterior airframe around the pilot eye: nose
/// cowling, spinner and propeller, high wing with struts and moving control
/// surfaces, tailcone, empennage, and tricycle landing gear.
///
/// The airframe is authored in cockpit-local space (pilot eye at the origin,
/// -Z forward), so it frames the view through the windshield and side windows.
/// `controls` deflect the flaps, ailerons, elevator, and rudder; `time_s` and
/// `rpm` spin the propeller.
pub fn build_exterior_airframe(
    out: &mut Vec<Vertex>,
    controls: &ControlInput,
    time_s: f32,
    rpm: f32,
) {
    let id = Pose::IDENTITY;
    let cx = CABIN_CENTER_X;
    let dihedral = 1.73f32.to_radians();
    let wing_y = |x: f32| 0.34 + dihedral.tan() * (x - cx).abs();

    // Tapered box between two Z stations, each given as left/right/top/bottom.
    // `front_cap` is false where the forward end is buried in the cabin.
    let body = |out: &mut Vec<Vertex>,
                z0: f32,
                z1: f32,
                l0: f32,
                r0: f32,
                t0: f32,
                b0: f32,
                l1: f32,
                r1: f32,
                t1: f32,
                b1: f32,
                front_cap: bool,
                color: Vec3| {
        assert!(z1 > z0, "body stations must increase in Z");
        let f_tl = Vec3::new(l0, t0, z0);
        let f_tr = Vec3::new(r0, t0, z0);
        let f_br = Vec3::new(r0, b0, z0);
        let f_bl = Vec3::new(l0, b0, z0);
        let a_tl = Vec3::new(l1, t1, z1);
        let a_tr = Vec3::new(r1, t1, z1);
        let a_br = Vec3::new(r1, b1, z1);
        let a_bl = Vec3::new(l1, b1, z1);
        push_quad(out, id, f_tl, a_tl, a_tr, f_tr, color);
        push_quad(out, id, f_bl, f_br, a_br, a_bl, color);
        push_quad(out, id, f_br, f_tr, a_tr, a_br, color);
        push_quad(out, id, f_bl, a_bl, a_tl, f_tl, color);
        if front_cap {
            push_quad(out, id, f_bl, f_tl, f_tr, f_br, color);
        }
        push_quad(out, id, a_bl, a_br, a_tr, a_tl, color);
    };

    // Horizontal tapered slab spanning x_min..x_max, with leading/trailing
    // edges and top/bottom heights at each station.
    let slab = |out: &mut Vec<Vertex>,
                x_min: f32,
                x_max: f32,
                le: f32,
                te: f32,
                top_min: f32,
                bottom_min: f32,
                top_max: f32,
                bottom_max: f32,
                color: Vec3| {
        assert!(x_max > x_min, "slab span must increase");
        let a = Vec3::new(x_min, top_min, le);
        let b = Vec3::new(x_min, top_min, te);
        let c = Vec3::new(x_min, bottom_min, te);
        let d = Vec3::new(x_min, bottom_min, le);
        let e = Vec3::new(x_max, top_max, le);
        let f = Vec3::new(x_max, top_max, te);
        let g = Vec3::new(x_max, bottom_max, te);
        let h = Vec3::new(x_max, bottom_max, le);
        push_quad(out, id, a, b, f, e, color);
        push_quad(out, id, d, h, g, c, color);
        push_quad(out, id, a, e, h, d, color);
        push_quad(out, id, b, c, g, f, color);
        push_quad(out, id, a, d, c, b, color);
        push_quad(out, id, e, f, g, h, color);
    };

    // Wing panel at `inner..outer` meters from the centerline, following the
    // dihedral. `side` is -1 for the left wing and +1 for the right.
    let panel = |out: &mut Vec<Vertex>,
                 side: f32,
                 inner: f32,
                 outer: f32,
                 le: f32,
                 te: f32,
                 half_inner: f32,
                 half_outer: f32,
                 color: Vec3| {
        assert!(outer > inner, "panel span must increase");
        let x_inner = cx + side * inner;
        let x_outer = cx + side * outer;
        let y_inner = wing_y(x_inner);
        let y_outer = wing_y(x_outer);
        if side > 0.0 {
            slab(out, x_inner, x_outer, le, te, y_inner + half_inner, y_inner - half_inner, y_outer + half_outer, y_outer - half_outer, color);
        } else {
            slab(out, x_outer, x_inner, le, te, y_outer + half_outer, y_outer - half_outer, y_inner + half_inner, y_inner - half_inner, color);
        }
    };

    // Vertical tapered slab (fin) with swept leading and trailing edges.
    let fin = |out: &mut Vec<Vertex>,
               x_center: f32,
               y0: f32,
               y1: f32,
               le0: f32,
               te0: f32,
               le1: f32,
               te1: f32,
               t0: f32,
               t1: f32,
               color: Vec3| {
        assert!(y1 > y0 && te0 > le0 && te1 > le1, "invalid fin");
        let b_le_l = Vec3::new(x_center - t0, y0, le0);
        let b_le_r = Vec3::new(x_center + t0, y0, le0);
        let b_te_l = Vec3::new(x_center - t0, y0, te0);
        let b_te_r = Vec3::new(x_center + t0, y0, te0);
        let t_le_l = Vec3::new(x_center - t1, y1, le1);
        let t_le_r = Vec3::new(x_center + t1, y1, le1);
        let t_te_l = Vec3::new(x_center - t1, y1, te1);
        let t_te_r = Vec3::new(x_center + t1, y1, te1);
        push_quad(out, id, b_le_r, t_le_r, t_te_r, b_te_r, color);
        push_quad(out, id, b_te_l, t_te_l, t_le_l, b_le_l, color);
        push_quad(out, id, b_le_r, b_le_l, t_le_l, t_le_r, color);
        push_quad(out, id, b_te_l, b_te_r, t_te_r, t_te_l, color);
        push_quad(out, id, t_le_r, t_le_l, t_te_l, t_te_r, color);
        push_quad(out, id, b_le_l, b_le_r, b_te_r, b_te_l, color);
    };

    // --- Nose cowling -----------------------------------------------------
    // Firewall at z = -0.68, nose at z = -1.95. The top slopes down from
    // y = -0.16 to -0.26 so the runway stays in view over the nose.
    body(
        out,
        -1.95,
        -0.68,
        cx - 0.27,
        cx + 0.27,
        -0.26,
        -0.70,
        cx - 0.36,
        cx + 0.36,
        -0.16,
        -0.84,
        true,
        C_AIRFRAME,
    );

    // Accent stripe following the cowl taper on both sides.
    for &side in &[-1.0f32, 1.0] {
        let nose_x = cx + side * 0.274;
        let rear_x = cx + side * 0.364;
        let nose_low = Vec3::new(nose_x, -0.36, -1.95);
        let nose_high = Vec3::new(nose_x, -0.32, -1.95);
        let rear_low = Vec3::new(rear_x, -0.26, -0.68);
        let rear_high = Vec3::new(rear_x, -0.22, -0.68);
        if side > 0.0 {
            push_quad(out, id, nose_low, nose_high, rear_high, rear_low, C_ACCENT_BLUE);
        } else {
            push_quad(out, id, nose_low, rear_low, rear_high, nose_high, C_ACCENT_BLUE);
        }
    }

    // --- Spinner and propeller -------------------------------------------
    let spin = (time_s * (rpm / 60.0) * TAU).rem_euclid(TAU);
    let prop_pose = Pose::new(Vec3::new(cx, -0.32, -2.02), Quat::from_rotation_z(spin));
    let segments = 20usize;
    let spinner_radius = 0.135;
    let spinner_base_z = 0.07;
    let spinner_apex_z = -0.15;
    push_cylinder(
        out,
        &prop_pose,
        Vec3::new(0.0, 0.0, spinner_base_z),
        Vec3::new(0.0, 0.0, spinner_base_z + 0.05),
        spinner_radius,
        segments,
        C_STEEL,
    );
    push_disc_z(out, &prop_pose, Vec3::new(0.0, 0.0, spinner_base_z), spinner_radius, segments, C_AIRFRAME);
    for i in 0..segments {
        let a0 = TAU * i as f32 / segments as f32;
        let a1 = TAU * (i + 1) as f32 / segments as f32;
        let p0 = Vec3::new(a0.cos() * spinner_radius, a0.sin() * spinner_radius, spinner_base_z);
        let p1 = Vec3::new(a1.cos() * spinner_radius, a1.sin() * spinner_radius, spinner_base_z);
        push_tri(out, prop_pose, Vec3::new(0.0, 0.0, spinner_apex_z), p1, p0, C_AIRFRAME);
    }
    for &blade in &[-1.0f32, 1.0] {
        push_box(
            out,
            prop_pose,
            Vec3::new(0.0, blade * 0.465, 0.0),
            Vec3::new(0.042, 0.375, 0.012),
            C_PROP_BLADE,
        );
        push_box(
            out,
            prop_pose,
            Vec3::new(0.0, blade * 0.91, 0.0),
            Vec3::new(0.036, 0.07, 0.0125),
            C_YELLOW,
        );
    }

    // --- High wing, struts, flaps, and ailerons ---------------------------
    let flap_angle = controls.flaps.min(3) as f32 * 10.0f32.to_radians();
    let roll = controls.roll.clamp(-1.0, 1.0);
    for &side in &[-1.0f32, 1.0] {
        // Main wing box from the leading edge to the control-surface hinge.
        panel(out, side, 0.0, 5.5, -0.45, 0.70, 0.055, 0.028, C_AIRFRAME);
        // Fixed trailing-edge wedges outboard and inboard of the controls.
        panel(out, side, 0.0, 0.55, 0.70, 1.03, 0.014, 0.013, C_AIRFRAME);
        panel(out, side, 2.55, 3.05, 0.70, 1.03, 0.013, 0.013, C_AIRFRAME);
        panel(out, side, 5.30, 5.50, 0.70, 1.03, 0.013, 0.012, C_AIRFRAME);

        // Inboard flap, deflecting down with the flap lever detents.
        let flap_center = cx + side * 1.55;
        let flap_pose = Pose::new(
            Vec3::new(flap_center, wing_y(flap_center) - 0.025, 0.70),
            Quat::from_rotation_z(side * dihedral) * Quat::from_rotation_x(flap_angle),
        );
        push_box(out, flap_pose, Vec3::new(0.0, 0.0, 0.165), Vec3::new(1.0, 0.013, 0.165), C_AIRFRAME);

        // Outboard aileron: differential travel, more up than down.
        let aileron = -roll * side;
        let aileron_angle = if aileron >= 0.0 { aileron * 0.26 } else { aileron * 0.44 };
        let aileron_center = cx + side * 4.175;
        let aileron_pose = Pose::new(
            Vec3::new(aileron_center, wing_y(aileron_center) - 0.025, 0.70),
            Quat::from_rotation_z(side * dihedral) * Quat::from_rotation_x(aileron_angle),
        );
        push_box(out, aileron_pose, Vec3::new(0.0, 0.0, 0.165), Vec3::new(1.125, 0.013, 0.165), C_AIRFRAME);

        // Diagonal wing strut from the lower fuselage to the wing underside.
        let strut_root = Vec3::new(cx + side * 0.53, -0.78, -0.15);
        let strut_top = Vec3::new(cx + side * 2.7, 0.38, -0.05);
        push_beam(out, id, strut_root, strut_top, 0.06, 0.025, C_AIRFRAME);
    }

    // --- Rear fuselage and tailcone --------------------------------------
    // Starts behind the cabin at the rear-bulkhead cross-section, so the open
    // front end is hidden by the bulkhead and never intrudes into the cabin.
    body(out, 0.65, 2.80, cx - 0.51, cx + 0.51, 0.28, -0.86, cx - 0.30, cx + 0.30, 0.20, -0.58, false, C_AIRFRAME);
    body(out, 2.80, 5.10, cx - 0.30, cx + 0.30, 0.20, -0.58, cx - 0.09, cx + 0.09, 0.10, -0.02, false, C_AIRFRAME);

    // Horizontal stabilizer.
    let stab_half = 1.7f32;
    slab(out, cx, cx + stab_half, 4.20, 4.95, 0.135, 0.065, 0.12, 0.08, C_AIRFRAME);
    slab(out, cx - stab_half, cx, 4.20, 4.95, 0.12, 0.08, 0.135, 0.065, C_AIRFRAME);

    // Elevator, deflecting with pitch (trailing edge up for nose-up input).
    let elevator_pose = Pose::new(
        Vec3::new(cx, 0.10, 4.95),
        Quat::from_rotation_x(-controls.pitch.clamp(-1.0, 1.0) * 0.42),
    );
    for &side in &[-1.0f32, 1.0] {
        push_box(
            out,
            elevator_pose,
            Vec3::new(side * 0.825, 0.0, 0.15),
            Vec3::new(0.725, 0.014, 0.15),
            C_AIRFRAME,
        );
    }

    // Swept vertical stabilizer.
    fin(out, cx, 0.08, 1.48, 4.10, 4.95, 4.78, 5.02, 0.045, 0.03, C_AIRFRAME);

    // Rudder, deflecting with yaw.
    let rudder_pose = Pose::new(
        Vec3::new(cx, 0.78, 4.98),
        Quat::from_rotation_y(controls.yaw.clamp(-1.0, 1.0) * 0.42),
    );
    push_box(out, rudder_pose, Vec3::new(0.0, 0.0, 0.14), Vec3::new(0.024, 0.62, 0.14), C_AIRFRAME);

    // --- Tricycle landing gear -------------------------------------------
    for &side in &[-1.0f32, 1.0] {
        let wheel = Vec3::new(cx + side * 1.25, -1.20, 0.35);
        push_beam(out, id, Vec3::new(cx + side * 0.40, -0.88, 0.35), wheel, 0.055, 0.09, C_STEEL);
        push_cylinder(out, &id, wheel - Vec3::new(0.065, 0.0, 0.0), wheel + Vec3::new(0.065, 0.0, 0.0), 0.15, 20, C_RUBBER);
        let hub = Pose::new(wheel + Vec3::new(side * 0.067, 0.0, 0.0), Quat::from_rotation_y(side * PI * 0.5));
        push_disc_z(out, &hub, Vec3::ZERO, 0.065, 16, C_STEEL);
    }

    let nose_wheel = Vec3::new(cx, -1.20, -1.65);
    push_cylinder(out, &id, Vec3::new(cx, -0.74, -1.52), nose_wheel, 0.032, 12, C_STEEL);
    push_cylinder(out, &id, nose_wheel - Vec3::new(0.045, 0.0, 0.0), nose_wheel + Vec3::new(0.045, 0.0, 0.0), 0.14, 18, C_RUBBER);
    for &side in &[-1.0f32, 1.0] {
        let hub = Pose::new(nose_wheel + Vec3::new(side * 0.047, 0.0, 0.0), Quat::from_rotation_y(side * PI * 0.5));
        push_disc_z(out, &hub, Vec3::ZERO, 0.055, 14, C_STEEL);
    }
}

/// Builds the complete greybox cockpit mesh (appended to `out`).
///
/// `controls` and `instruments` drive the animated yoke, plungers, flap lever,
/// trim wheel, and gauge needles. `rpm` drives the tachometer, needle vibration,
/// and yoke vibration; `time_s` is the animation clock in seconds.
pub fn build_cockpit_mesh(
    controls: &ControlInput,
    instruments: &Instruments,
    time_s: f32,
    rpm: f32,
    out: &mut Vec<Vertex>,
) {
    let readouts = GaugeReadouts::from_instruments(instruments, rpm);
    let vibration = (rpm / 2700.0).clamp(0.0, 1.3);
    let firing_hz = (rpm / 30.0).max(8.0);
    let phase = time_s * TAU * firing_hz;
    let vibration_offset = Vec3::new(
        0.0007 * vibration * phase.sin(),
        0.0006 * vibration * (phase * 1.31 + 0.6).sin(),
        0.0005 * vibration * (phase * 0.83 + 1.7).sin(),
    );
    let vibration_roll = 0.0018 * vibration * (phase * 0.91 + 0.4).sin();
    let vibration_pitch = 0.0011 * vibration * (phase * 1.17 + 2.1).sin();

    build_cabin(out);
    build_glareshield(out);
    build_panel(out);
    build_gauges(out, &readouts, time_s, rpm);
    build_yoke(out, controls, vibration_offset, vibration_roll, vibration_pitch);
    build_power_controls(out, controls);
    build_flap_and_trim(out, controls);
    build_rudder_pedals(out, controls);
    build_exterior_airframe(out, controls, time_s, rpm);
}

// ---------------------------------------------------------------------------
// Floating-origin world
// ---------------------------------------------------------------------------

/// Appends a horizontal rectangle facing +Y at height `y`.
pub fn push_ground_rect(
    out: &mut Vec<Vertex>,
    pose: Pose,
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
    y: f32,
    color: Vec3,
) {
    assert!(max_x > min_x && max_z > min_z, "ground rect must have positive area");
    let a = Vec3::new(min_x, y, min_z);
    let b = Vec3::new(min_x, y, max_z);
    let c = Vec3::new(max_x, y, max_z);
    let d = Vec3::new(max_x, y, min_z);
    push_quad(out, pose, a, b, c, d, color);
}

/// Builds a simple box hangar with a gabled roof and front door.
pub fn push_hangar(
    out: &mut Vec<Vertex>,
    pose: Pose,
    center: Vec3,
    width: f32,
    depth: f32,
    wall_height: f32,
    roof_height: f32,
    wall_color: Vec3,
    roof_color: Vec3,
) {
    assert!(width > 0.0 && depth > 0.0 && wall_height > 0.0 && roof_height > 0.0, "invalid hangar dimensions");
    let hw = width * 0.5;
    let hd = depth * 0.5;
    let x = center.x;
    let z = center.z;
    let ground = center.y;
    push_box(
        out,
        pose,
        Vec3::new(x, ground + wall_height * 0.5, z),
        Vec3::new(hw, wall_height * 0.5, hd),
        wall_color,
    );
    let eave = ground + wall_height;
    let ridge = eave + roof_height;
    let fl = Vec3::new(x - hw, eave, z + hd);
    let fr = Vec3::new(x + hw, eave, z + hd);
    let bl = Vec3::new(x - hw, eave, z - hd);
    let br = Vec3::new(x + hw, eave, z - hd);
    let rf = Vec3::new(x, ridge, z + hd);
    let rb = Vec3::new(x, ridge, z - hd);
    // Roof slopes.
    push_quad(out, pose, fl, rf, rb, bl, roof_color);
    push_quad(out, pose, rf, fr, br, rb, roof_color);
    // Gable end triangles.
    push_tri(out, pose, fl, fr, rf, wall_color);
    push_tri(out, pose, br, bl, rb, wall_color);
    // Large hangar door on the local +Z face.
    push_box(
        out,
        pose,
        Vec3::new(x, ground + wall_height * 0.42, z + hd + 0.04),
        Vec3::new(hw * 0.72, wall_height * 0.38, 0.05),
        C_HANGAR_DOOR,
    );
}

/// Builds the grass ground plane, mowed strip, and parallel taxiway.
pub fn build_world_ground(out: &mut Vec<Vertex>, pose: Pose) {
    // 24 km x 24 km grass plane, subdivided so large-world depth stays stable.
    let cells = 8usize;
    let min_x = -12000.0;
    let max_x = 12000.0;
    let min_z = -12600.0;
    let max_z = 11400.0;
    let step_x = (max_x - min_x) / cells as f32;
    let step_z = (max_z - min_z) / cells as f32;
    for iz in 0..cells {
        for ix in 0..cells {
            let x0 = min_x + ix as f32 * step_x;
            let x1 = x0 + step_x;
            let z0 = min_z + iz as f32 * step_z;
            let z1 = z0 + step_z;
            let shade = 0.96 + 0.04 * (((ix + iz) % 2) as f32);
            push_ground_rect(out, pose, x0, x1, z0, z1, -1.2, C_GRASS * shade);
        }
    }
    // Mowed airport turf around the runway.
    push_ground_rect(
        out,
        pose,
        -42.0,
        42.0,
        RUNWAY_FAR_Z - 80.0,
        RUNWAY_NEAR_Z + 80.0,
        -0.06,
        C_GRASS_STRIP,
    );
    // Parallel taxiway on the east side of the runway.
    push_ground_rect(
        out,
        pose,
        26.0,
        32.0,
        RUNWAY_FAR_Z + 15.0,
        RUNWAY_NEAR_Z - 15.0,
        0.018,
        C_TAXIWAY,
    );
    // Taxiway centerline.
    push_ground_rect(
        out,
        pose,
        28.8,
        29.2,
        RUNWAY_FAR_Z + 25.0,
        RUNWAY_NEAR_Z - 25.0,
        0.02,
        C_YELLOW,
    );
}

/// Builds the 1500 m x 30 m asphalt runway slab.
pub fn build_world_runway(out: &mut Vec<Vertex>, pose: Pose) {
    push_box(
        out,
        pose,
        Vec3::new(0.0, RUNWAY_TOP_Y * 0.5, (RUNWAY_NEAR_Z + RUNWAY_FAR_Z) * 0.5),
        Vec3::new(RUNWAY_HALF_WIDTH, RUNWAY_TOP_Y * 0.5, RUNWAY_LENGTH * 0.5),
        C_ASPHALT,
    );
}

/// Builds runway edge lines, centerline dashes, threshold piano keys, and
/// aiming point blocks.
pub fn build_world_markings(out: &mut Vec<Vertex>, pose: Pose) {
    let y = RUNWAY_TOP_Y + 0.02;
    let inset = 5.0;

    // Continuous runway edge lines.
    for &x in &[-14.1f32, 14.1] {
        push_ground_rect(
            out,
            pose,
            x - 0.3,
            x + 0.3,
            RUNWAY_FAR_Z + inset,
            RUNWAY_NEAR_Z - inset,
            y,
            C_MARKING,
        );
    }

    // Centerline dashes: 30 m dashes every 50 m, starting 40 m in.
    let dash_count = 29usize;
    for i in 0..dash_count {
        let z_near = RUNWAY_NEAR_Z - 40.0 - i as f32 * 50.0;
        let z_far = z_near - 30.0;
        push_ground_rect(out, pose, -0.45, 0.45, z_far, z_near, y, C_MARKING);
    }

    // Threshold piano-key markings at both ends: 4 bars per side.
    let threshold_length = 30.0;
    for &x_center in &[4.2f32, 6.9, 9.6, 12.3] {
        for &side in &[-1.0f32, 1.0] {
            let xc = side * x_center;
            let x0 = xc - 0.9;
            let x1 = xc + 0.9;
            // Near (+Z) threshold.
            push_ground_rect(
                out,
                pose,
                x0,
                x1,
                RUNWAY_NEAR_Z - 6.0 - threshold_length,
                RUNWAY_NEAR_Z - 6.0,
                y,
                C_MARKING,
            );
            // Far (-Z) threshold.
            push_ground_rect(
                out,
                pose,
                x0,
                x1,
                RUNWAY_FAR_Z + 6.0,
                RUNWAY_FAR_Z + 6.0 + threshold_length,
                y,
                C_MARKING,
            );
        }
    }

    // Aiming point blocks 300 m in from each threshold.
    for &side in &[-1.0f32, 1.0] {
        let x_inner = if side < 0.0 { -8.0 } else { 4.5 };
        let x_outer = if side < 0.0 { -4.5 } else { 8.0 };
        push_ground_rect(
            out,
            pose,
            x_inner,
            x_outer,
            RUNWAY_NEAR_Z - 345.0,
            RUNWAY_NEAR_Z - 300.0,
            y,
            C_MARKING,
        );
        push_ground_rect(
            out,
            pose,
            x_inner,
            x_outer,
            RUNWAY_FAR_Z + 300.0,
            RUNWAY_FAR_Z + 345.0,
            y,
            C_MARKING,
        );
    }
}

/// Builds distance marker boards beside the runway and hangars beyond them.
pub fn build_world_side_objects(out: &mut Vec<Vertex>, pose: Pose) {
    // Distance markers every 150 m on both sides of the runway.
    for i in 0..10usize {
        let z = 120.0 - i as f32 * 150.0;
        let major = i % 5 == 0;
        for &side in &[-1.0f32, 1.0] {
            let x = side * 19.5;
            push_box(
                out,
                pose,
                Vec3::new(x, 0.14, z),
                Vec3::new(0.24, 0.14, 0.24),
                C_CONCRETE,
            );
            push_box(
                out,
                pose,
                Vec3::new(x, 0.70, z),
                Vec3::new(0.07, 0.56, 0.07),
                C_CONCRETE,
            );
            let (board_half, board_y, board_color) = if major {
                (Vec3::new(0.55, 0.32, 0.05), 1.30, C_ORANGE)
            } else {
                (Vec3::new(0.36, 0.22, 0.045), 1.12, C_MARKING)
            };
            push_box(
                out,
                pose,
                Vec3::new(x, board_y, z),
                board_half,
                board_color,
            );
        }
    }

    // Hangars arranged in two rows on either side of the runway.
    // (x, z, width, depth, wall_height, roof_height, yaw, wall_color, roof_color)
    let hangars: [(f32, f32, f32, f32, f32, f32, f32, Vec3, Vec3); 10] = [
        (86.0, 30.0, 26.0, 34.0, 8.0, 3.2, -PI * 0.5, Vec3::new(0.55, 0.56, 0.55), Vec3::new(0.25, 0.27, 0.30)),
        (92.0, -210.0, 32.0, 40.0, 9.5, 3.5, -PI * 0.5, Vec3::new(0.61, 0.57, 0.49), Vec3::new(0.40, 0.21, 0.15)),
        (84.0, -520.0, 24.0, 30.0, 7.5, 3.0, -PI * 0.5, Vec3::new(0.48, 0.52, 0.55), Vec3::new(0.22, 0.30, 0.24)),
        (96.0, -900.0, 36.0, 44.0, 10.5, 4.0, -PI * 0.5, Vec3::new(0.50, 0.51, 0.53), Vec3::new(0.25, 0.27, 0.30)),
        (88.0, -1230.0, 26.0, 32.0, 8.0, 3.0, -PI * 0.5, Vec3::new(0.57, 0.55, 0.51), Vec3::new(0.38, 0.20, 0.15)),
        (-92.0, -80.0, 30.0, 38.0, 9.0, 3.4, PI * 0.5, Vec3::new(0.60, 0.57, 0.50), Vec3::new(0.27, 0.29, 0.31)),
        (-86.0, -380.0, 24.0, 30.0, 7.5, 3.0, PI * 0.5, Vec3::new(0.53, 0.54, 0.54), Vec3::new(0.22, 0.30, 0.24)),
        (-96.0, -720.0, 34.0, 42.0, 10.0, 3.8, PI * 0.5, Vec3::new(0.48, 0.52, 0.55), Vec3::new(0.25, 0.27, 0.30)),
        (-88.0, -1080.0, 28.0, 34.0, 8.5, 3.2, PI * 0.5, Vec3::new(0.60, 0.56, 0.48), Vec3::new(0.40, 0.21, 0.15)),
        (-90.0, -1320.0, 22.0, 28.0, 7.0, 2.8, PI * 0.5, Vec3::new(0.55, 0.56, 0.55), Vec3::new(0.25, 0.27, 0.30)),
    ];
    for (x, z, width, depth, wall_height, roof_height, yaw, wall_color, roof_color) in hangars {
        let local = pose.then(&Pose::new(Vec3::new(x, 0.0, z), Quat::from_rotation_y(yaw)));
        push_hangar(
            out,
            local,
            Vec3::ZERO,
            width,
            depth,
            wall_height,
            roof_height,
            wall_color,
            roof_color,
        );
    }
}

/// Deterministic muted patchwork color for farmland tile `(ix, iz)`.
pub fn field_tile_color(ix: i32, iz: i32) -> Vec3 {
    let h = (ix * 37 + iz * 57 + ix * iz * 13 + (ix ^ iz) * 7).rem_euclid(19);
    let base = match h {
        0..=4 => C_FIELD_MEADOW,
        5..=8 => C_FIELD_OLIVE,
        9..=12 => C_FIELD_WHEAT,
        13..=15 => C_FIELD_SOIL,
        _ => C_FIELD_PASTURE,
    };
    let shade = 0.94 + 0.06 * ((ix * 11 + iz * 17).rem_euclid(5) as f32 / 4.0);
    base * shade
}

/// Builds the patchwork VFR farmland grid around the airport, leaving the
/// runway/apron footprint and the lake clear.
pub fn build_world_farmland(out: &mut Vec<Vertex>, pose: Pose) {
    let y = -0.4;
    let x_origin = -200.0;
    let z_origin = -1550.0;
    for ix in -15..=15 {
        let raw_x0 = x_origin + ix as f32 * 400.0;
        let raw_x1 = raw_x0 + 400.0;
        let x0 = raw_x0.max(FIELD_MIN);
        let x1 = raw_x1.min(FIELD_MAX);
        if x1 <= x0 {
            continue;
        }
        for iz in -8..=12 {
            let raw_z0 = z_origin + iz as f32 * 600.0;
            let raw_z1 = raw_z0 + 600.0;
            let z0 = raw_z0.max(FIELD_MIN);
            let z1 = raw_z1.min(FIELD_MAX);
            if z1 <= z0 {
                continue;
            }
            let airport_overlap =
                raw_x1 > -200.0 && raw_x0 < 200.0 && raw_z1 > -1550.0 && raw_z0 < 250.0;
            if airport_overlap {
                continue;
            }
            let lake_overlap = raw_x1 > LAKE_CENTER_X - LAKE_RADIUS_X - 50.0
                && raw_x0 < LAKE_CENTER_X + LAKE_RADIUS_X + 50.0
                && raw_z1 > LAKE_CENTER_Z - LAKE_RADIUS_Z - 50.0
                && raw_z0 < LAKE_CENTER_Z + LAKE_RADIUS_Z + 50.0;
            if lake_overlap {
                continue;
            }
            push_ground_rect(
                out,
                pose,
                x0,
                x1,
                z0,
                z1,
                y,
                field_tile_color(ix, iz),
            );
        }
    }
}

/// Appends a horizontal ellipse facing +Y at height `y`.
pub fn push_ground_ellipse(
    out: &mut Vec<Vertex>,
    pose: Pose,
    center_x: f32,
    center_z: f32,
    radius_x: f32,
    radius_z: f32,
    y: f32,
    sides: usize,
    color: Vec3,
) {
    assert!(radius_x > 0.0 && radius_z > 0.0 && sides >= 3, "invalid ground ellipse");
    let center = Vec3::new(center_x, y, center_z);
    for i in 0..sides {
        let a0 = TAU * i as f32 / sides as f32;
        let a1 = TAU * (i + 1) as f32 / sides as f32;
        let p0 = Vec3::new(
            center_x + a0.cos() * radius_x,
            y,
            center_z + a0.sin() * radius_z,
        );
        let p1 = Vec3::new(
            center_x + a1.cos() * radius_x,
            y,
            center_z + a1.sin() * radius_z,
        );
        push_tri(out, pose, center, p1, p0, color);
    }
}

/// Builds the VFR highway, crossroad, and lake.
pub fn build_world_roads_and_lake(out: &mut Vec<Vertex>, pose: Pose) {
    let y = -0.08;
    let highway_x = 450.0;
    let highway_half = 7.0;
    push_ground_rect(
        out,
        pose,
        highway_x - highway_half,
        highway_x + highway_half,
        -6500.0,
        6500.0,
        y,
        C_ROAD,
    );
    let crossroad_z = RUNWAY_NEAR_Z + 600.0;
    let crossroad_half = 6.0;
    push_ground_rect(
        out,
        pose,
        -6500.0,
        highway_x - highway_half,
        crossroad_z - crossroad_half,
        crossroad_z + crossroad_half,
        y,
        C_ROAD,
    );
    push_ground_rect(
        out,
        pose,
        highway_x + highway_half,
        6500.0,
        crossroad_z - crossroad_half,
        crossroad_z + crossroad_half,
        y,
        C_ROAD,
    );
    push_ground_ellipse(
        out,
        pose,
        LAKE_CENTER_X,
        LAKE_CENTER_Z,
        LAKE_RADIUS_X,
        LAKE_RADIUS_Z,
        -0.15,
        20,
        C_LAKE,
    );
}

/// Builds the concrete apron beside the east hangars and the control tower.
pub fn build_world_airport_landmarks(out: &mut Vec<Vertex>, pose: Pose) {
    push_ground_rect(out, pose, 115.0, 180.0, -480.0, 80.0, 0.022, C_CONCRETE * 0.88);
    push_ground_rect(out, pose, 32.0, 115.0, -368.0, -352.0, 0.022, C_TAXIWAY);

    let tx = 135.0;
    let tz = -300.0;
    let base = 0.022;
    push_box(
        out,
        pose,
        Vec3::new(tx, base + 0.35, tz),
        Vec3::new(4.2, 0.35, 4.2),
        C_CONCRETE * 0.8,
    );
    let shaft_bottom = base + 0.7;
    let shaft_top = 34.0;
    push_box(
        out,
        pose,
        Vec3::new(tx, (shaft_bottom + shaft_top) * 0.5, tz),
        Vec3::new(2.2, (shaft_top - shaft_bottom) * 0.5, 2.2),
        C_TOWER_SHAFT,
    );
    let cab_bottom = shaft_top;
    let cab_top = 39.5;
    push_box(
        out,
        pose,
        Vec3::new(tx, (cab_bottom + cab_top) * 0.5, tz),
        Vec3::new(4.4, (cab_top - cab_bottom) * 0.5, 4.4),
        C_TOWER_GLASS,
    );
    let roof_bottom = cab_top;
    let roof_top = 40.5;
    push_box(
        out,
        pose,
        Vec3::new(tx, (roof_bottom + roof_top) * 0.5, tz),
        Vec3::new(5.2, (roof_top - roof_bottom) * 0.5, 5.2),
        C_TOWER_ROOF,
    );
    push_box(
        out,
        pose,
        Vec3::new(tx, roof_top + 0.8, tz),
        Vec3::new(0.4, 0.8, 0.4),
        C_RED,
    );
}

/// Appends a low-poly pyramid/peak rising from a rotated elliptical base.
pub fn push_pyramid(
    out: &mut Vec<Vertex>,
    pose: Pose,
    center: Vec3,
    half_length: f32,
    half_depth: f32,
    height: f32,
    rotation: f32,
    sides: usize,
    color: Vec3,
) {
    assert!(
        half_length > 0.0 && half_depth > 0.0 && height > 0.0,
        "invalid pyramid dimensions"
    );
    assert!(sides >= 3, "pyramid needs at least 3 sides");
    let apex = Vec3::new(center.x, center.y + height, center.z);
    let (sin_r, cos_r) = rotation.sin_cos();
    let ring_point = |angle: f32| {
        let lx = angle.cos() * half_length;
        let lz = angle.sin() * half_depth;
        Vec3::new(
            center.x + cos_r * lx - sin_r * lz,
            center.y,
            center.z + sin_r * lx + cos_r * lz,
        )
    };
    for i in 0..sides {
        let a0 = TAU * i as f32 / sides as f32;
        let a1 = TAU * (i + 1) as f32 / sides as f32;
        push_tri(out, pose, ring_point(a0), apex, ring_point(a1), color);
    }
}

/// Builds the asymmetric distant hill/ridge ring around the perimeter.
pub fn build_world_hills(out: &mut Vec<Vertex>, pose: Pose) {
    // (bearing_deg, distance, half_length, half_depth, height, color)
    let hills: [(f32, f32, f32, f32, f32, Vec3); 14] = [
        (285.0, 4300.0, 1500.0, 1100.0, 300.0, C_HILL_BLUE),
        (308.0, 5800.0, 2100.0, 1500.0, 365.0, C_HILL_BLUE),
        (332.0, 4500.0, 1400.0, 1000.0, 260.0, C_HILL_GREEN),
        (354.0, 6100.0, 2300.0, 1500.0, 380.0, C_HILL_BLUE),
        (18.0, 4100.0, 1300.0, 950.0, 235.0, C_HILL_GREEN),
        (44.0, 5300.0, 1400.0, 1000.0, 190.0, C_HILL_BLUE),
        (72.0, 3700.0, 1000.0, 800.0, 145.0, C_HILL_GREEN),
        (102.0, 4900.0, 1200.0, 850.0, 160.0, C_HILL_GREEN),
        (132.0, 4000.0, 1050.0, 800.0, 130.0, C_HILL_BLUE),
        (162.0, 5700.0, 1500.0, 1000.0, 180.0, C_HILL_GREEN),
        (192.0, 4400.0, 1150.0, 850.0, 125.0, C_HILL_GREEN),
        (222.0, 5400.0, 1300.0, 950.0, 150.0, C_HILL_BLUE),
        (246.0, 4200.0, 1350.0, 950.0, 205.0, C_HILL_GREEN),
        (270.0, 5700.0, 1800.0, 1250.0, 285.0, C_HILL_BLUE),
    ];
    for (bearing, distance, half_length, half_depth, height, color) in hills {
        let angle = bearing.to_radians();
        let (sin_b, cos_b) = angle.sin_cos();
        push_pyramid(
            out,
            pose,
            Vec3::new(sin_b * distance, 0.0, -cos_b * distance),
            half_length,
            half_depth,
            height,
            angle,
            5,
            color,
        );
    }
}

/// Appends a low-poly two-piece tree: box trunk plus pyramid canopy.
pub fn push_tree(
    out: &mut Vec<Vertex>,
    pose: Pose,
    base: Vec3,
    height: f32,
    canopy_radius: f32,
    rotation: f32,
    canopy_color: Vec3,
) {
    assert!(height > 0.0 && canopy_radius > 0.0, "invalid tree dimensions");
    let trunk_height = height * 0.32;
    let trunk_half_width = (canopy_radius * 0.10).clamp(0.28, 0.45);
    push_box(
        out,
        pose,
        Vec3::new(base.x, base.y + trunk_height * 0.5, base.z),
        Vec3::new(trunk_half_width, trunk_height * 0.5, trunk_half_width),
        C_TRUNK,
    );
    push_pyramid(
        out,
        pose,
        Vec3::new(base.x, base.y + trunk_height, base.z),
        canopy_radius,
        canopy_radius,
        height - trunk_height,
        rotation,
        4,
        canopy_color,
    );
}

/// Builds low-poly tree clusters near the airport perimeter and roads.
pub fn build_world_trees(out: &mut Vec<Vertex>, pose: Pose) {
    let clusters: [(f32, f32); 32] = [
        (-260.0, -1400.0),
        (-320.0, -1130.0),
        (-250.0, -860.0),
        (-300.0, -590.0),
        (-255.0, -320.0),
        (-315.0, -50.0),
        (-260.0, 220.0),
        (-330.0, 470.0),
        (285.0, -1450.0),
        (340.0, -1180.0),
        (280.0, -900.0),
        (330.0, -630.0),
        (300.0, -360.0),
        (330.0, -120.0),
        (285.0, 130.0),
        (360.0, 360.0),
        (-140.0, -1650.0),
        (30.0, -1720.0),
        (160.0, -1610.0),
        (-40.0, -1850.0),
        (-160.0, 470.0),
        (-30.0, 520.0),
        (120.0, 460.0),
        (250.0, 560.0),
        (410.0, -780.0),
        (495.0, -420.0),
        (408.0, 140.0),
        (492.0, 1120.0),
        (-720.0, 715.0),
        (-280.0, 790.0),
        (620.0, 710.0),
        (1020.0, 790.0),
    ];
    for (cluster_index, &(cx, cz)) in clusters.iter().enumerate() {
        for j in 0..3usize {
            let seed = cluster_index as f32 * 1.73 + j as f32 * 2.41;
            let angle = seed * 2.0 + TAU * j as f32 / 3.0;
            let spread = 6.0 + 4.0 * ((cluster_index + j) % 2) as f32;
            let bx = cx + angle.cos() * spread;
            let bz = cz + angle.sin() * spread;
            let height = 9.0 + 4.0 * ((cluster_index * 5 + j * 3) % 5) as f32 / 4.0;
            let canopy_radius = 3.2 + 1.6 * ((cluster_index * 3 + j * 7) % 4) as f32 / 3.0;
            let color = if (cluster_index + j) % 2 == 0 {
                C_TREE_DARK
            } else {
                C_TREE_LIGHT
            };
            push_tree(
                out,
                pose,
                Vec3::new(bx, 0.0, bz),
                height,
                canopy_radius,
                angle,
                color,
            );
        }
    }
}

/// Builds floating-origin world geometry (appended to `out`).
///
/// Geometry is authored in absolute world coordinates (ground at Y = 0,
/// runway centered on X = 0 along -Z) and shifted by `-aircraft_pos` so the
/// rendered world stays near the origin. The world remains world-aligned, so
/// `aircraft_rot` does not rotate the ground; only the floating-origin
/// translation is applied.
pub fn build_world_mesh(
    aircraft_pos: Vec3,
    _aircraft_rot: Quat,
    out: &mut Vec<Vertex>,
) {
    let origin_pose = Pose::new(-aircraft_pos, Quat::IDENTITY);
    build_world_ground(out, origin_pose);
    build_world_farmland(out, origin_pose);
    build_world_roads_and_lake(out, origin_pose);
    build_world_runway(out, origin_pose);
    build_world_markings(out, origin_pose);
    build_world_side_objects(out, origin_pose);
    build_world_airport_landmarks(out, origin_pose);
    build_world_hills(out, origin_pose);
    build_world_trees(out, origin_pose);
}
