//! Cockpit controls worked by the headset's controllers: squeeze a grip
//! near the yoke, throttle, mixture, flap lever, trim wheel or ignition key
//! to take it, and the hand drives it through `flight-cockpit`'s interaction
//! primitives until it lets go. Squeezing at the master switch flips it.
//! The key turns with the wrist, Off, R, L, Both, and on to Start, which it
//! springs back from to Both when let go.
//!
//! Hand poses come in the cockpit frame: metres from the pilot's eye, +x
//! right, +y up, +z aft (toward the pilot), as `flight_cockpit::geometry`
//! places the controls.
//!
//! On a screen the mouse works them instead (see `mouse`), by what
//! [`pointed`] finds under the dot in the middle of the view.
use cheet_renderer::Vertex;
use flight_cockpit::geometry::{push_box, push_ring_z, Pose};
use flight_cockpit::geometry::{
    FLAP_LEVER_POSITION, MIXTURE_POSITION, PANEL_FRONT_Z, PILOT_YOKE_SHAFT, PLUNGER_TRAVEL,
    THROTTLE_POSITION, TRIM_WHEEL_CENTER,
};
use flight_cockpit::{DetentControl, Grab2Axis, Slide1D};
use flight_core::MagnetoSwitch;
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
/// The trim wheel is taken anywhere on its rim, this far from its hub.
const TRIM_REACH: f32 = 0.09;
/// Trim travel per radian the wheel turns: two turns stop to stop, as the
/// model's wheel is drawn turning.
const TRIM_PER_RADIAN: f32 = 1.0 / (2.0 * TAU);
/// The master switch (red rocker) and ignition key in the panel's lower-left
/// switch row.
const MASTER_SWITCH: Vec3 = Vec3::new(-0.22, -0.465, -0.569);
const IGNITION_KEY: Vec3 = Vec3::new(-0.15, -0.465, -0.560);
/// The key's turn between positions.
const KEY_STEP: f32 = 0.52;
/// Squeeze takes hold above `GRAB` and lets go below `RELEASE`.
const GRAB: f32 = 0.7;
const RELEASE: f32 = 0.4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Handle {
    Yoke,
    Throttle,
    Mixture,
    Flaps,
    Trim,
    Master,
    Key,
}

/// What the hands did this frame that should be heard.
#[derive(Default)]
pub struct Feedback {
    /// The flap lever moved into another detent.
    pub detent: bool,
    /// A switch or the key clicked into another position.
    pub click: bool,
    /// Each hand took a control this frame: a short buzz.
    pub took: [bool; 2],
    /// The control in each hand clicked or snapped: a sharper tick.
    pub ticked: [bool; 2],
}

/// The controls hands can take this frame.
pub struct Controls<'a> {
    pub yoke: &'a mut Grab2Axis,
    pub throttle: &'a mut Slide1D,
    /// Mixture has no spring of its own: the hand sets it directly.
    pub mixture: &'a mut f32,
    pub flaps: &'a mut DetentControl,
    /// Elevator trim, -1 (nose down) to 1.
    pub trim: &'a mut f32,
    pub master: &'a mut bool,
    pub magnetos: &'a mut MagnetoSwitch,
}

#[derive(Default)]
pub struct CockpitHands {
    held: [Option<Handle>; 2],
    squeezing: [bool; 2],
    /// Mixture and the hand's z when it was taken.
    mixture_grab: (f32, f32),
    /// The hand's angle around the yoke hub when the yoke was taken.
    yoke_grab: f32,
    /// Trim and the hand's angle around the wheel's axle when it was taken.
    trim_grab: (f32, f32),
    /// The key's position (0 Off .. 4 Start) and the wrist's twist when it
    /// was taken.
    key_grab: (usize, f32),
    /// What each hand could take now, and where: lit up so you can see it.
    reach: [Option<(Handle, Vec3)>; 2],
}

impl CockpitHands {
    /// Takes, drags and lets go of controls for this frame's `hands` and grip
    /// `squeeze`, and says what clicked.
    pub fn update(
        &mut self,
        hands: [Option<Mat4>; 2],
        squeeze: [f32; 2],
        mut controls: Controls,
    ) -> Feedback {
        let flaps_before = controls.flaps.value();
        let switches_before = (*controls.master, *controls.magnetos);
        let mut feedback = Feedback::default();
        for hand in 0..2 {
            let threshold = if self.squeezing[hand] { RELEASE } else { GRAB };
            let squeezing = squeeze[hand] > threshold;
            let pressed = squeezing && !self.squeezing[hand];
            self.squeezing[hand] = squeezing;
            let other = self.held[1 - hand];
            self.reach[hand] = hands[hand]
                .and_then(|pose| nearest(pose, &controls))
                .filter(|(h, _)| Some(*h) != other);
            match (hands[hand], squeezing) {
                (Some(pose), true) => {
                    if pressed && self.held[hand].is_none() {
                        if let Some((handle, _)) = self.reach[hand] {
                            self.held[hand] = Some(handle);
                            self.grab(handle, pose, &mut controls);
                            feedback.took[hand] = true;
                        }
                    }
                    if let Some(handle) = self.held[hand] {
                        self.drag(handle, pose, &mut controls);
                        // Held, the ring follows the control.
                        let hand_at = pose.w_axis.truncate();
                        self.reach[hand] = handles(&controls)
                            .into_iter()
                            .filter(|(h, _, _)| *h == handle)
                            .min_by(|a, b| a.1.distance(hand_at).total_cmp(&b.1.distance(hand_at)))
                            .map(|(h, at, _)| (h, at));
                    }
                }
                // Let go, or the hand lost tracking.
                _ => self.release(hand, &mut controls),
            }
        }
        feedback.detent = controls.flaps.value() != flaps_before;
        feedback.click = (*controls.master, *controls.magnetos) != switches_before;
        for hand in 0..2 {
            feedback.ticked[hand] = match self.held[hand] {
                Some(Handle::Flaps) => feedback.detent,
                Some(Handle::Master | Handle::Key) => feedback.click,
                _ => false,
            };
        }
        feedback
    }

    /// The switches, and a ring around what each hand can take. In the
    /// cockpit frame.
    pub fn draw(&self, master: bool, magnetos: MagnetoSwitch, out: &mut Vec<Vertex>) {
        draw_switches(master, magnetos, out);
        for hand in 0..2 {
            let Some((handle, at)) = self.reach[hand] else {
                continue;
            };
            let held = self.held[hand] == Some(handle);
            if self.held[hand].is_some() && !held {
                continue;
            }
            draw_ring(handle, at, held, out);
        }
    }

    /// Lets go of everything (leaving the cockpit, losing the session).
    pub fn release_all(&mut self, mut controls: Controls) {
        for hand in 0..2 {
            self.release(hand, &mut controls);
        }
        self.squeezing = [false; 2];
        self.reach = [None; 2];
    }

    fn release(&mut self, hand: usize, controls: &mut Controls) {
        match self.held[hand].take() {
            Some(Handle::Yoke) => controls.yoke.release(),
            Some(Handle::Throttle) => controls.throttle.release(),
            Some(Handle::Flaps) => controls.flaps.release(),
            // The key springs back from Start.
            Some(Handle::Key) if *controls.magnetos == MagnetoSwitch::Start => {
                *controls.magnetos = MagnetoSwitch::Both;
            }
            Some(Handle::Mixture | Handle::Trim | Handle::Master | Handle::Key) | None => {}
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
            Handle::Trim => self.trim_grab = (*controls.trim, axle_angle(pose)),
            Handle::Master => *controls.master = !*controls.master,
            Handle::Key => self.key_grab = (key_index(*controls.magnetos), twist(pose)),
        }
    }

    fn drag(&mut self, handle: Handle, pose: Mat4, controls: &mut Controls) {
        match handle {
            Handle::Yoke => controls.yoke.drag(self.yoke_pose(pose)),
            Handle::Throttle => controls.throttle.drag(pose.w_axis.z),
            Handle::Mixture => {
                let (anchor, origin) = self.mixture_grab;
                *controls.mixture =
                    (anchor + (pose.w_axis.z - origin) / PLUNGER_TRAVEL).clamp(0.0, 1.0);
            }
            Handle::Flaps => controls.flaps.drag(-pose.w_axis.y),
            // The wheel turns with the hand on its rim: rolling its top
            // forward is nose down.
            Handle::Trim => {
                let (anchor, origin) = self.trim_grab;
                let turned = wrap(axle_angle(pose) - origin);
                *controls.trim = (anchor + turned * TRIM_PER_RADIAN).clamp(-1.0, 1.0);
                // Past a half turn the angle wraps: carry on from here.
                if turned.abs() > PI / 2.0 {
                    self.trim_grab = (*controls.trim, axle_angle(pose));
                }
            }
            Handle::Master => {}
            // Clockwise, as the pilot sees it, turns the key on toward Start.
            Handle::Key => {
                let (anchor, origin) = self.key_grab;
                let steps = (-wrap(twist(pose) - origin) / KEY_STEP).round() as isize;
                *controls.magnetos = KEY[(anchor as isize + steps).clamp(0, 4) as usize];
            }
        }
    }

    /// The hand as `Grab2Axis` takes it: metres scaled so its radius is a
    /// full deflection. Pulling aft is pitch up. Roll is how far the hand
    /// has swung around the hub since the grab, as a wheel turns with the
    /// hand on its rim: clockwise as the pilot sees it is roll right.
    fn yoke_pose(&self, pose: Mat4) -> [f32; 2] {
        let turned = wrap(hub_angle(pose) - self.yoke_grab);
        let radius = crate::YOKE_RADIUS;
        [
            -turned / YOKE_ROLL_ANGLE * radius,
            pose.w_axis.z / YOKE_PITCH_TRAVEL * radius,
        ]
    }
}

/// The controls the cockpit model has no moving parts for: the master rocker
/// and the key. In the cockpit frame.
pub fn draw_switches(master: bool, magnetos: MagnetoSwitch, out: &mut Vec<Vertex>) {
    // The rocker's top pressed in for on.
    let tilt = if master { -0.35 } else { 0.35 };
    let rocker = Pose::new(MASTER_SWITCH + Vec3::Z * 0.004, Quat::from_rotation_x(tilt));
    push_box(
        out,
        rocker,
        Vec3::ZERO,
        Vec3::new(0.017, 0.011, 0.004),
        Vec3::new(0.75, 0.06, 0.05),
    );
    push_box(
        out,
        rocker,
        Vec3::new(0.0, 0.007, 0.0045),
        Vec3::new(0.012, 0.0015, 0.0005),
        Vec3::ONE,
    );
    // The key's bow, upright at Both and a step either way per position.
    let turn = -(key_index(magnetos) as f32 - 3.0) * KEY_STEP;
    let key = Pose::new(IGNITION_KEY + Vec3::Z * 0.008, Quat::from_rotation_z(turn));
    push_box(
        out,
        key,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0035, 0.004, 0.008),
        Vec3::splat(0.55),
    );
    push_box(
        out,
        key,
        Vec3::new(0.0, 0.0, 0.016),
        Vec3::new(0.004, 0.014, 0.0025),
        Vec3::new(0.15, 0.15, 0.17),
    );
}

/// A ring around a control's handle: pale within reach, bright while held.
pub fn draw_ring(handle: Handle, at: Vec3, held: bool, out: &mut Vec<Vertex>) {
    let radius = ring_radius(handle);
    let color = if held {
        Vec3::new(1.0, 0.8, 0.15)
    } else {
        Vec3::new(0.2, 0.85, 1.0)
    };
    push_ring_z(
        out,
        &Pose::at(at + Vec3::Z * 0.012),
        Vec3::ZERO,
        radius,
        radius + if held { 0.005 } else { 0.0025 },
        32,
        color,
    );
}

fn ring_radius(handle: Handle) -> f32 {
    match handle {
        Handle::Yoke => 0.045,
        Handle::Trim => 0.075,
        _ => 0.026,
    }
}

/// The hand's angle around the yoke's column, seen from the pilot's seat.
fn hub_angle(pose: Mat4) -> f32 {
    (pose.w_axis.y - PILOT_YOKE_SHAFT.y).atan2(pose.w_axis.x - PILOT_YOKE_SHAFT.x)
}

/// The hand's angle around the trim wheel's axle (along x): from below the
/// hub toward aft.
fn axle_angle(pose: Mat4) -> f32 {
    (pose.w_axis.z - TRIM_WHEEL_CENTER.z).atan2(pose.w_axis.y - TRIM_WHEEL_CENTER.y)
}

/// How far the wrist has rolled about the panel's normal: the hand's right
/// side seen from the seat, counter-clockwise positive.
fn twist(pose: Mat4) -> f32 {
    pose.x_axis.y.atan2(pose.x_axis.x)
}

/// The key's positions, counter-clockwise to clockwise.
pub const KEY: [MagnetoSwitch; 5] = [
    MagnetoSwitch::Off,
    MagnetoSwitch::Right,
    MagnetoSwitch::Left,
    MagnetoSwitch::Both,
    MagnetoSwitch::Start,
];

pub fn key_index(magnetos: MagnetoSwitch) -> usize {
    KEY.iter().position(|&m| m == magnetos).unwrap_or(0)
}

/// An angle in -π..π.
fn wrap(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}

/// The control whose handle is nearest the hand, within reach, and where
/// its handle is.
fn nearest(pose: Mat4, controls: &Controls) -> Option<(Handle, Vec3)> {
    let hand = pose.w_axis.truncate();
    handles(controls)
        .into_iter()
        .map(|(handle, at, reach)| (handle, at, at.distance(hand) - reach))
        .filter(|(_, _, margin)| *margin <= 0.0)
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(handle, at, _)| (handle, at))
}

/// The control under the way the pilot looks (`look`, a unit vector from the
/// eye), and where its handle is: the one whose ring the look passes through,
/// or `held` wherever it has gone.
pub fn pointed(look: Vec3, held: Option<Handle>, controls: &Controls) -> Option<(Handle, Vec3)> {
    handles(controls)
        .into_iter()
        .map(|(handle, at, _)| {
            let ahead = at.dot(look);
            (handle, at, ahead, at.distance(look * ahead) - ring_radius(handle))
        })
        .filter(|&(handle, _, ahead, margin)| {
            held.map_or(ahead > 0.0 && margin <= 0.0, |held| held == handle)
        })
        .min_by(|a, b| a.3.total_cmp(&b.3))
        .map(|(handle, at, _, _)| (handle, at))
}

/// Every control's handle as it stands, the yoke's by both its grips, and how
/// far from it a squeeze still takes it.
fn handles(controls: &Controls) -> [(Handle, Vec3, f32); 8] {
    let [roll, pitch] = controls.yoke.value();
    let hub = Vec3::new(
        PILOT_YOKE_SHAFT.x,
        PILOT_YOKE_SHAFT.y,
        YOKE_HUB_Z + pitch * YOKE_PITCH_TRAVEL,
    );
    let turn = Quat::from_rotation_z(-roll * YOKE_ROLL_ANGLE);
    let grip = |side: f32| hub + turn * (YOKE_GRIP * Vec3::new(side, 1.0, 1.0));
    let knob = |[x, y]: [f32; 2], value: f32| {
        Vec3::new(x, y, PANEL_FRONT_Z + 0.018 + value * PLUNGER_TRAVEL)
    };
    let flaps = controls.flaps.position / (controls.flaps.detents - 1) as f32;
    let [flap_x, flap_y] = FLAP_LEVER_POSITION;
    let flap_handle = Vec3::new(
        flap_x,
        flap_y + 0.030 - flaps * FLAP_HANDLE_DROP,
        FLAP_HANDLE_Z,
    );
    [
        (Handle::Yoke, grip(1.0), YOKE_REACH),
        (Handle::Yoke, grip(-1.0), YOKE_REACH),
        (
            Handle::Throttle,
            knob(THROTTLE_POSITION, controls.throttle.value()),
            KNOB_REACH,
        ),
        (
            Handle::Mixture,
            knob(MIXTURE_POSITION, *controls.mixture),
            KNOB_REACH,
        ),
        (Handle::Flaps, flap_handle, KNOB_REACH),
        (Handle::Trim, TRIM_WHEEL_CENTER, TRIM_REACH),
        (Handle::Master, MASTER_SWITCH, KNOB_REACH),
        (Handle::Key, IGNITION_KEY, KNOB_REACH),
    ]
}

/// The flap lever's travel, so the hand moves it as far as it is drawn to.
pub fn flap_lever() -> DetentControl {
    let mut flaps = DetentControl::new(4);
    flaps.travel = FLAP_HANDLE_DROP;
    flaps
}

#[cfg(test)]
mod tests {
    use super::*;
    use flight_cockpit::Grab2Axis;

    struct State {
        yoke: Grab2Axis,
        throttle: Slide1D,
        mixture: f32,
        flaps: DetentControl,
        trim: f32,
        master: bool,
        magnetos: MagnetoSwitch,
    }

    impl State {
        fn new() -> Self {
            Self {
                yoke: Grab2Axis::new(crate::YOKE_RADIUS),
                throttle: Slide1D::new(PLUNGER_TRAVEL),
                mixture: 1.0,
                flaps: flap_lever(),
                trim: 0.0,
                master: false,
                magnetos: MagnetoSwitch::Off,
            }
        }
        fn step(&mut self, hands: &mut CockpitHands, pose: Mat4, squeeze: f32) -> Feedback {
            let controls = Controls {
                yoke: &mut self.yoke,
                throttle: &mut self.throttle,
                mixture: &mut self.mixture,
                flaps: &mut self.flaps,
                trim: &mut self.trim,
                master: &mut self.master,
                magnetos: &mut self.magnetos,
            };
            hands.update([Some(pose), None], [squeeze, 0.0], controls)
        }
    }

    #[test]
    fn squeezing_the_master_switch_flips_it_once() {
        let (mut s, mut hands) = (State::new(), CockpitHands::default());
        let at = Mat4::from_translation(MASTER_SWITCH);
        assert!(s.step(&mut hands, at, 1.0).click);
        assert!(s.master);
        assert!(
            !s.step(&mut hands, at, 1.0).click,
            "holding does not flip it again"
        );
        s.step(&mut hands, at, 0.0);
        s.step(&mut hands, at, 1.0);
        assert!(!s.master);
    }

    #[test]
    fn the_key_turns_clockwise_to_start_and_springs_back_to_both() {
        let (mut s, mut hands) = (State::new(), CockpitHands::default());
        let at = |turn: f32| Mat4::from_translation(IGNITION_KEY) * Mat4::from_rotation_z(-turn);
        s.step(&mut hands, at(0.0), 1.0);
        s.step(&mut hands, at(KEY_STEP * 3.0), 1.0);
        assert_eq!(s.magnetos, MagnetoSwitch::Both);
        s.step(&mut hands, at(KEY_STEP * 4.0), 1.0);
        assert_eq!(s.magnetos, MagnetoSwitch::Start);
        s.step(&mut hands, at(KEY_STEP * 4.0), 0.0);
        assert_eq!(s.magnetos, MagnetoSwitch::Both);
    }

    #[test]
    fn rolling_the_trim_wheel_top_forward_is_nose_down() {
        let (mut s, mut hands) = (State::new(), CockpitHands::default());
        // On the rim above the hub (+y), then rolled forward (-z).
        let rim = |angle: f32| {
            Mat4::from_translation(
                TRIM_WHEEL_CENTER + Vec3::new(0.0, angle.cos(), angle.sin()) * 0.06,
            )
        };
        let top = 0.0;
        s.step(&mut hands, rim(top), 1.0);
        s.step(&mut hands, rim(top - 0.5), 1.0);
        assert!(s.trim < 0.0, "trim {}", s.trim);
    }
}
