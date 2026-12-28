//! Cockpit interaction primitives, instrument readouts, and greybox geometry.
//!
//! The crate is split into layers:
//! - [`assets`]: optional real `.cheetmesh` parts loaded from `assets/cessna-172`.
//! - [`imagery`]: a real place's aerial imagery, downloaded once.
//! - [`people`]: the pilots, in their seats and on foot.
//! - [`trample`]: what presses the grass.
//! - [`interactions`]: controller- and desktop-drivable physical controls
//!   (yoke, throttle/mixture slides, trim wheel, flap detents, toggle switches).
//! - [`instruments`]: pure mappings from [`flight_core::Instruments`] to gauge
//!   needle angles, horizon motion, and slip-ball position.
//! - [`geometry`]: 1:1 greybox Cessna 172 cockpit mesh and the runway's
//!   paint, built from [`cheet_renderer::Vertex`] with `material: 0.0`.

pub mod assets;
mod builders;
mod buildings;
pub mod geometry;
mod detail;
mod facades;
mod ground;
pub mod imagery;
pub mod instruments;
pub mod interactions;
mod junctions;
mod land;
pub mod paint;
pub mod people;
mod relief;
mod streets;
mod surfaces;
mod tiles;
pub mod trample;
pub mod world;

pub use assets::{AircraftManifest, AircraftModelSet, PartSpec, Propeller};
pub use geometry::{
    build_cockpit_mesh, Pose, GAUGE_RADIUS, MATERIAL_MATTE, PANEL_FRONT_Z,
    PILOT_EYE, RUNWAY_FAR_Z, RUNWAY_HALF_WIDTH, RUNWAY_LENGTH, RUNWAY_NEAR_Z, RUNWAY_TOP_Y,
};
pub use instruments::{
    airspeed_needle_angle, altimeter_needle_angles, attitude_horizon_shift, gauge_angle,
    heading_card_angle, tach_needle_angle, turn_bank_angle, vsi_needle_angle, EngineReadouts, GaugeReadouts,
};
pub use tiles::{Tile, ENOUGH};
pub use interactions::{
    spring_step, DetentControl, Grab2Axis, Rotate1D, Slide1D, ToggleSwitch,
};
