//! Cockpit controls worked by the mouse: with it captured, the dot in the
//! middle of the view points at a control, and holding the left button takes
//! it. The head keeps still meanwhile and the mouse moves the control, as a
//! hand would: back pulls the yoke, throttle and mixture out, lowers the flap
//! lever and winds the trim nose up; right rolls the yoke right and turns the
//! key on toward Start, which it springs back from. A click flips the master.
use super::hands::{self, Handle};
use super::App;
use flight_core::MagnetoSwitch;
use glam::{Quat, Vec3};

/// Travel per mouse count: of the yoke from centre to a stop, and of a
/// plunger from stop to stop.
const LEVER: f32 = 1.0 / 400.0;
/// The trim wheel's, geared down as the wheel is.
const TRIM: f32 = 1.0 / 2000.0;
/// Flap detents and key positions per mouse count.
const STEP: f32 = 1.0 / 100.0;

/// What the mouse holds.
#[derive(Clone, Copy)]
pub struct Grip {
    pub handle: Handle,
    /// Where the hand has the flap lever or the key, between positions too.
    pub step: f32,
}

impl App {
    /// Whether the mouse can take controls: from the pilot's seat, on a screen.
    pub(super) fn pointing(&self) -> bool {
        self.captured && !self.xr && self.in_cockpit() && self.sim.flying()
    }

    /// The control the mouse holds or could take, and where it is in the
    /// cockpit frame.
    pub(super) fn pointed_control(&mut self) -> Option<(Handle, Vec3)> {
        if !self.pointing() {
            return None;
        }
        let look = Quat::from_rotation_y(self.head_yaw) * Quat::from_rotation_x(self.head_pitch) * Vec3::NEG_Z;
        let held = self.grip.map(|grip| grip.handle);
        let controls = hands::Controls {
            yoke: &mut self.yoke,
            throttle: &mut self.throttle,
            mixture: &mut self.mixture,
            flaps: &mut self.flaps,
            trim: &mut self.trim,
            master: &mut self.sim.controls.master_switch,
            magnetos: &mut self.sim.controls.magnetos,
        };
        hands::pointed(look, held, &controls)
    }

    /// The button went down: takes what the dot is on.
    pub(super) fn take(&mut self) {
        let Some((handle, _)) = self.pointed_control() else {
            return;
        };
        let step = match handle {
            Handle::Flaps => f32::from(self.flaps.value()),
            Handle::Key => hands::key_index(self.sim.controls.magnetos) as f32,
            _ => 0.0,
        };
        if handle == Handle::Master {
            self.flip_master();
        }
        self.grip = Some(Grip { handle, step });
    }

    /// The mouse moved this many counts right and back with a control held.
    pub(super) fn drag(&mut self, grip: Grip, [right, back]: [f32; 2]) {
        let stepped = |by: f32, last: usize| (grip.step + by * STEP).clamp(0.0, last as f32);
        match grip.handle {
            Handle::Yoke => {
                self.yoke_roll = (self.yoke_roll + right * LEVER).clamp(-1.0, 1.0);
                self.yoke_pitch = (self.yoke_pitch + back * LEVER).clamp(-1.0, 1.0);
            }
            Handle::Throttle => self.throttle.nudge(back * LEVER),
            Handle::Mixture => self.mixture = (self.mixture + back * LEVER).clamp(0.0, 1.0),
            Handle::Trim => self.trim = (self.trim + back * TRIM).clamp(-1.0, 1.0),
            Handle::Flaps => {
                let step = stepped(back, usize::from(self.flaps.detents) - 1);
                self.grip = Some(Grip { step, ..grip });
                let detent = step.round() as u8;
                if detent != self.flaps.value() {
                    self.flaps.set(detent);
                    self.audio.trigger_flap_detent();
                }
            }
            Handle::Key => {
                let step = stepped(right, hands::KEY.len() - 1);
                self.grip = Some(Grip { step, ..grip });
                let magnetos = hands::KEY[step.round() as usize];
                if magnetos != self.sim.controls.magnetos {
                    self.turn_key(magnetos);
                }
            }
            Handle::Master => {}
        }
    }

    /// Lets go of what the mouse holds, if anything.
    pub(super) fn let_go(&mut self) {
        let held = self.grip.take().map(|grip| grip.handle);
        // The key springs back from Start.
        if held == Some(Handle::Key) && self.sim.controls.magnetos == MagnetoSwitch::Start {
            self.turn_key(MagnetoSwitch::Both);
        }
    }

    /// Adds the switches the cockpit model has no moving parts for, and the
    /// ring round what the mouse holds or could take.
    pub(super) fn draw_mouse_controls(&mut self) {
        let mut local = Vec::new();
        let controls = &self.sim.controls;
        hands::draw_switches(controls.master_switch, controls.magnetos, &mut local);
        if let Some((handle, at)) = self.pointed_control() {
            hands::draw_ring(handle, at, self.grip.is_some(), &mut local);
        }
        self.add_to_cockpit(local);
    }
}
