//! Cockpit controls worked by the headset's controllers: squeeze a grip
//! near the yoke, throttle, mixture or flap lever to take it, and the hand
//! drives it through `flight-cockpit`'s interaction primitives until it
//! lets go.
//!
//! Hand poses come in the cockpit frame: metres from the pilot's eye, +x
//! right, +y up, +z aft (toward the pilot), as `flight_cockpit::geometry`
//! places the controls.
use flight_cockpit::geometry::{
    FLAP_LEVER_POSITION, MIXTURE_POSITION, PANEL_FRONT_Z, PILOT_YOKE_SHAFT, PLUNGER_TRAVEL,
    THROTTLE_POSITION,
};
use flight_cockpit::{DetentControl, Grab2Axis, Slide1D};
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// Yoke column travel (m) and wheel turn (rad) at full deflection, as the
/// greybox yoke is built.
const YOKE_PITCH_TRAVEL: f32 = 0.055;
const YOKE_ROLL_ANGLE: f32 = 1.15;
/// Hub of the pilot's yoke at neutral pitch, and its grips either side.
const YOKE_HUB_Z: f32 = -0.36;
const YOKE_GRIP: Vec3 = Vec3::new(0.165, 0.03, 0.02);
/// Flap handle: off the panel, and its drop from flaps up to full.
const FLAP_HANDLE_Z: f32 = PANEL_FRONT_Z + 0.082;
const FLAP_HANDLE_DROP: f32 = 0.060;
/// How far from a control's handle a squeeze still takes it, in metres.
const YOKE_REACH: f32 = 0.10;
const KNOB_REACH: f32 = 0.06;
/// Squeeze takes hold above `GRAB` and lets go below `RELEASE`.
const GRAB: f32 = 0.7;
const RELEASE: f32 = 0.4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Handle {
    Yoke,
    Throttle,
    Mixture,
    Flaps,
}

/// The controls hands can take this frame.
pub struct Controls<'a> {
    pub yoke: &'a mut Grab2Axis,
    pub throttle: &'a mut Slide1D,
    /// Mixture has no spring of its own: the hand sets it directly.
    pub mixture: &'a mut f32,
    pub flaps: &'a mut DetentControl,
}

#[derive(Default)]
pub struct CockpitHands {
    held: [Option<Handle>; 2],
    squeezing: [bool; 2],
    /// Mixture and the hand's z when it was taken.
    mixture_grab: (f32, f32),
    /// The hand's angle around the yoke hub when the yoke was taken.
    yoke_grab: f32,
}

impl CockpitHands {
    /// Takes, drags and lets go of controls for this frame's `hands` and grip
    /// `squeeze`. Returns whether the flap lever moved into another detent.
    pub fn update(&mut self, hands: [Option<Mat4>; 2], squeeze: [f32; 2], mut controls: Controls) -> bool {
        let flaps_before = controls.flaps.value();
        for hand in 0..2 {
            let threshold = if self.squeezing[hand] { RELEASE } else { GRAB };
            let squeezing = squeeze[hand] > threshold;
            let pressed = squeezing && !self.squeezing[hand];
            self.squeezing[hand] = squeezing;
            match (hands[hand], squeezing) {
                (Some(pose), true) => {
                    if pressed && self.held[hand].is_none() {
                        let other = self.held[1 - hand];
                        if let Some(handle) = nearest(pose, &controls).filter(|h| Some(*h) != other) {
                            self.held[hand] = Some(handle);
                            self.grab(handle, pose, &mut controls);
                        }
                    }
                    if let Some(handle) = self.held[hand] {
                        self.drag(handle, pose, &mut controls);
                    }
                }
                // Let go, or the hand lost tracking.
                _ => self.release(hand, &mut controls),
            }
        }
        controls.flaps.value() != flaps_before
    }

    /// Lets go of everything (leaving the cockpit, losing the session).
    pub fn release_all(&mut self, mut controls: Controls) {
        for hand in 0..2 {
            self.release(hand, &mut controls);
        }
        self.squeezing = [false; 2];
    }

    fn release(&mut self, hand: usize, controls: &mut Controls) {
        match self.held[hand].take() {
            Some(Handle::Yoke) => controls.yoke.release(),
            Some(Handle::Throttle) => controls.throttle.release(),
            Some(Handle::Flaps) => controls.flaps.release(),
            Some(Handle::Mixture) | None => {}
        }
    }

    fn grab(&mut self, handle: Handle, pose: Mat4, controls: &mut Controls) {
        match handle {
            Handle::Yoke => {
                self.yoke_grab = hub_angle(pose);
                controls.yoke.grab(self.yoke_pose(pose));
            }
            Handle::Throttle => controls.throttle.grab(pose.w_axis.z),
            Handle::Mixture => self.mixture_grab = (*controls.mixture, pose.w_axis.z),
            Handle::Flaps => controls.flaps.grab(-pose.w_axis.y),
        }
    }

    fn drag(&mut self, handle: Handle, pose: Mat4, controls: &mut Controls) {
        match handle {
            Handle::Yoke => controls.yoke.drag(self.yoke_pose(pose)),
            Handle::Throttle => controls.throttle.drag(pose.w_axis.z),
            Handle::Mixture => {
                let (anchor, origin) = self.mixture_grab;
                *controls.mixture = (anchor + (pose.w_axis.z - origin) / PLUNGER_TRAVEL).clamp(0.0, 1.0);
            }
            Handle::Flaps => controls.flaps.drag(-pose.w_axis.y),
        }
    }

    /// The hand as `Grab2Axis` takes it: metres scaled so its radius is a
    /// full deflection. Pulling aft is pitch up. Roll is how far the hand
    /// has swung around the hub since the grab, as a wheel turns with the
    /// hand on its rim: clockwise as the pilot sees it is roll right.
    fn yoke_pose(&self, pose: Mat4) -> [f32; 2] {
        let turned = wrap(hub_angle(pose) - self.yoke_grab);
        let radius = crate::YOKE_RADIUS;
        [-turned / YOKE_ROLL_ANGLE * radius, pose.w_axis.z / YOKE_PITCH_TRAVEL * radius]
    }
}

/// The hand's angle around the yoke's column, seen from the pilot's seat.
fn hub_angle(pose: Mat4) -> f32 {
    (pose.w_axis.y - PILOT_YOKE_SHAFT.y).atan2(pose.w_axis.x - PILOT_YOKE_SHAFT.x)
}

/// An angle in -π..π.
fn wrap(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}

/// The control whose handle is nearest the hand, within reach.
fn nearest(pose: Mat4, controls: &Controls) -> Option<Handle> {
    let hand = pose.w_axis.truncate();
    let [roll, pitch] = controls.yoke.value();
    let hub = Vec3::new(PILOT_YOKE_SHAFT.x, PILOT_YOKE_SHAFT.y, YOKE_HUB_Z + pitch * YOKE_PITCH_TRAVEL);
    let turn = Quat::from_rotation_z(-roll * YOKE_ROLL_ANGLE);
    let yoke = [turn * YOKE_GRIP, turn * (YOKE_GRIP * Vec3::new(-1.0, 1.0, 1.0))]
        .map(|grip| (hub + grip).distance(hand))
        .into_iter()
        .fold(f32::INFINITY, f32::min);
    let knob = |[x, y]: [f32; 2], value: f32| {
        Vec3::new(x, y, PANEL_FRONT_Z + 0.018 + value * PLUNGER_TRAVEL).distance(hand)
    };
    let flaps = controls.flaps.position / (controls.flaps.detents - 1) as f32;
    let [flap_x, flap_y] = FLAP_LEVER_POSITION;
    let flap_handle = Vec3::new(flap_x, flap_y + 0.030 - flaps * FLAP_HANDLE_DROP, FLAP_HANDLE_Z);
    [
        (Handle::Yoke, yoke - YOKE_REACH),
        (Handle::Throttle, knob(THROTTLE_POSITION, controls.throttle.value()) - KNOB_REACH),
        (Handle::Mixture, knob(MIXTURE_POSITION, *controls.mixture) - KNOB_REACH),
        (Handle::Flaps, flap_handle.distance(hand) - KNOB_REACH),
    ]
    .into_iter()
    .filter(|(_, margin)| *margin <= 0.0)
    .min_by(|a, b| a.1.total_cmp(&b.1))
    .map(|(handle, _)| handle)
}

/// The flap lever's travel, so the hand moves it as far as it is drawn to.
pub fn flap_lever() -> DetentControl {
    let mut flaps = DetentControl::new(4);
    flaps.travel = FLAP_HANDLE_DROP;
    flaps
}
