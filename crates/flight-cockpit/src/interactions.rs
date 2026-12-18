//! Reusable cockpit interaction primitives.
//!
//! Every primitive exposes the same three-step contract so that OpenXR
//! controller poses and desktop inputs can drive it interchangeably:
//!
//! 1. A pose-driven gesture: `grab(pose)` -> `drag(pose)` -> `release()`.
//! 2. A desktop setter: `set_desktop(..)` / `step(..)` / `toggle()`.
//! 3. `update(dt)` to advance springs and `value()` to read the physical state.
//!
//! All positions handed to `grab`/`drag` are in meters (or radians for
//! `Rotate1D`) in the control's own local interaction frame, so the caller can
//! project an OpenXR grip pose onto the control's axis or plane before calling.

/// Critically damped spring constants used by default.
pub const DEFAULT_STIFFNESS: f32 = 900.0;
/// Damping matched to [`DEFAULT_STIFFNESS`] for critical damping.
pub const DEFAULT_DAMPING: f32 = 60.0;

/// Integrates a scalar spring-damper toward `target`.
///
/// Uses bounded substeps so large frame times stay stable and deterministic.
pub fn spring_step(
    value: f32,
    velocity: f32,
    target: f32,
    stiffness: f32,
    damping: f32,
    dt: f32,
) -> (f32, f32) {
    assert!(dt.is_finite() && dt >= 0.0, "dt must be finite and non-negative");
    assert!(stiffness > 0.0, "stiffness must be positive");
    assert!(damping > 0.0, "damping must be positive");
    if dt == 0.0 {
        return (value, velocity);
    }
    let total = dt.min(0.25);
    let steps = ((total * 240.0).ceil() as usize).clamp(1, 60);
    let h = total / steps as f32;
    let mut v = value;
    let mut vel = velocity;
    for _ in 0..steps {
        let accel = stiffness * (target - v) - damping * vel;
        vel += accel * h;
        v += vel * h;
    }
    (v, vel)
}

/// Two-axis grab control with spring centering, used for the yoke.
///
/// Value axes are `[x, y]` in `-1..=1`; for the yoke `x` is roll and `y` is
/// pitch (positive pitch = yoke pulled aft, toward the pilot).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grab2Axis {
    pub value: [f32; 2],
    pub velocity: [f32; 2],
    pub target: [f32; 2],
    pub grabbed: bool,
    pub grab_origin: [f32; 2],
    pub grab_anchor: [f32; 2],
    /// Controller distance from the center to full deflection, in meters.
    pub radius: f32,
    pub stiffness: f32,
    pub damping: f32,
}

impl Grab2Axis {
    pub fn new(radius: f32) -> Self {
        assert!(radius > 0.0, "grab radius must be positive");
        Self {
            value: [0.0; 2],
            velocity: [0.0; 2],
            target: [0.0; 2],
            grabbed: false,
            grab_origin: [0.0; 2],
            grab_anchor: [0.0; 2],
            radius,
            stiffness: DEFAULT_STIFFNESS,
            damping: DEFAULT_DAMPING,
        }
    }

    /// Starts a controller grab at `pose` (`[x, y]` in meters).
    pub fn grab(&mut self, pose: [f32; 2]) {
        assert!(!self.grabbed, "Grab2Axis::grab called while already grabbed");
        self.grabbed = true;
        self.grab_origin = pose;
        self.grab_anchor = self.value;
    }

    /// Updates the target from a controller pose relative to the grab origin.
    pub fn drag(&mut self, pose: [f32; 2]) {
        assert!(self.grabbed, "Grab2Axis::drag called without an active grab");
        let dx = (pose[0] - self.grab_origin[0]) / self.radius;
        let dy = (pose[1] - self.grab_origin[1]) / self.radius;
        self.target = [
            (self.grab_anchor[0] + dx).clamp(-1.0, 1.0),
            (self.grab_anchor[1] + dy).clamp(-1.0, 1.0),
        ];
    }

    /// Releases the grab; the spring centers the control.
    pub fn release(&mut self) {
        assert!(self.grabbed, "Grab2Axis::release called without an active grab");
        self.grabbed = false;
        self.target = [0.0, 0.0];
    }

    /// Sets the target directly from desktop axes. Pass zeros to center.
    pub fn set_desktop(&mut self, x: f32, y: f32) {
        assert!(!self.grabbed, "Grab2Axis::set_desktop called while grabbed");
        self.target = [x.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0)];
    }

    /// Advances the spring.
    pub fn update(&mut self, dt: f32) {
        let (x, vx) = spring_step(
            self.value[0],
            self.velocity[0],
            self.target[0],
            self.stiffness,
            self.damping,
            dt,
        );
        let (y, vy) = spring_step(
            self.value[1],
            self.velocity[1],
            self.target[1],
            self.stiffness,
            self.damping,
            dt,
        );
        self.value = [x.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0)];
        self.velocity = [vx, vy];
    }

    /// Current axes in `-1..=1`.
    pub fn value(&self) -> [f32; 2] {
        self.value
    }

    pub fn is_grabbed(&self) -> bool {
        self.grabbed
    }
}

/// Linear push/pull slide with physical travel limits, used for throttle and
/// mixture plungers. Value is normalized to `0..=1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slide1D {
    pub value: f32,
    pub velocity: f32,
    pub target: f32,
    pub grabbed: bool,
    pub grab_origin: f32,
    pub grab_anchor: f32,
    /// Physical travel between 0 and 1 in meters.
    pub travel: f32,
    pub stiffness: f32,
    pub damping: f32,
}

impl Slide1D {
    pub fn new(travel: f32) -> Self {
        assert!(travel > 0.0, "slide travel must be positive");
        Self {
            value: 0.0,
            velocity: 0.0,
            target: 0.0,
            grabbed: false,
            grab_origin: 0.0,
            grab_anchor: 0.0,
            travel,
            stiffness: 600.0,
            damping: 48.0,
        }
    }

    /// Starts a controller grab at `pose` (meters along the slide axis).
    pub fn grab(&mut self, pose: f32) {
        assert!(!self.grabbed, "Slide1D::grab called while already grabbed");
        self.grabbed = true;
        self.grab_origin = pose;
        self.grab_anchor = self.value;
    }

    /// Updates the target from a controller pose along the slide axis.
    pub fn drag(&mut self, pose: f32) {
        assert!(self.grabbed, "Slide1D::drag called without an active grab");
        let delta = (pose - self.grab_origin) / self.travel;
        self.target = (self.grab_anchor + delta).clamp(0.0, 1.0);
    }

    /// Releases the grab; the slide holds where it was left.
    pub fn release(&mut self) {
        assert!(self.grabbed, "Slide1D::release called without an active grab");
        self.grabbed = false;
        self.target = self.target.clamp(0.0, 1.0);
    }

    /// Sets the target from a desktop input in `0..=1`.
    pub fn set_desktop(&mut self, value: f32) {
        assert!(!self.grabbed, "Slide1D::set_desktop called while grabbed");
        self.target = value.clamp(0.0, 1.0);
    }

    /// Nudges the target by `delta` (useful for desktop key increments).
    pub fn nudge(&mut self, delta: f32) {
        self.target = (self.target + delta).clamp(0.0, 1.0);
    }

    pub fn update(&mut self, dt: f32) {
        let (v, vel) = spring_step(
            self.value,
            self.velocity,
            self.target,
            self.stiffness,
            self.damping,
            dt,
        );
        self.value = v.clamp(0.0, 1.0);
        self.velocity = vel;
    }

    pub fn value(&self) -> f32 {
        self.value
    }

    pub fn is_grabbed(&self) -> bool {
        self.grabbed
    }
}

/// Single-axis rotary control with angular limits, used for the trim wheel and
/// rotary knobs. Value is in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotate1D {
    pub value: f32,
    pub velocity: f32,
    pub target: f32,
    /// Lower angular limit in radians.
    pub min: f32,
    /// Upper angular limit in radians.
    pub max: f32,
    /// Output radians per input radian of controller rotation.
    pub sensitivity: f32,
    pub grabbed: bool,
    pub grab_origin: f32,
    pub grab_anchor: f32,
    pub stiffness: f32,
    pub damping: f32,
}

impl Rotate1D {
    pub fn new(min: f32, max: f32) -> Self {
        assert!(min < max, "Rotate1D requires min < max");
        Self {
            value: 0.0,
            velocity: 0.0,
            target: 0.0,
            min,
            max,
            sensitivity: 1.0,
            grabbed: false,
            grab_origin: 0.0,
            grab_anchor: 0.0,
            stiffness: 500.0,
            damping: 44.0,
        }
    }

    /// Starts a controller grab at `pose` (radians around the control axis).
    pub fn grab(&mut self, pose: f32) {
        assert!(!self.grabbed, "Rotate1D::grab called while already grabbed");
        self.grabbed = true;
        self.grab_origin = pose;
        self.grab_anchor = self.value;
    }

    /// Updates the target from a controller pose around the axis.
    pub fn drag(&mut self, pose: f32) {
        assert!(self.grabbed, "Rotate1D::drag called without an active grab");
        let delta = (pose - self.grab_origin) * self.sensitivity;
        self.target = (self.grab_anchor + delta).clamp(self.min, self.max);
    }

    /// Releases the grab; the control holds its angle.
    pub fn release(&mut self) {
        assert!(self.grabbed, "Rotate1D::release called without an active grab");
        self.grabbed = false;
    }

    /// Sets an absolute target angle from desktop input.
    pub fn set_desktop(&mut self, angle_rad: f32) {
        assert!(!self.grabbed, "Rotate1D::set_desktop called while grabbed");
        self.target = angle_rad.clamp(self.min, self.max);
    }

    /// Nudges the target by `delta_rad` (useful for mouse-wheel or key steps).
    pub fn nudge(&mut self, delta_rad: f32) {
        self.target = (self.target + delta_rad).clamp(self.min, self.max);
    }

    pub fn update(&mut self, dt: f32) {
        let (v, vel) = spring_step(
            self.value,
            self.velocity,
            self.target,
            self.stiffness,
            self.damping,
            dt,
        );
        self.value = v.clamp(self.min, self.max);
        self.velocity = vel;
    }

    pub fn value(&self) -> f32 {
        self.value
    }

    pub fn is_grabbed(&self) -> bool {
        self.grabbed
    }
}

/// Discrete multi-position control with smooth snap between detents, used for
/// the flap lever (`DetentControl::new(4)` gives positions 0..=3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetentControl {
    /// Number of detents, e.g. 4 for flaps 0..=3.
    pub detents: u8,
    /// Selected detent index in `0..detents`.
    pub index: u8,
    /// Continuous animated position in detent units.
    pub position: f32,
    pub velocity: f32,
    /// Smoothly approached continuous position in detent units.
    pub target: f32,
    /// Total physical travel across all detents in meters.
    pub travel: f32,
    pub grabbed: bool,
    pub grab_origin: f32,
    pub grab_anchor: f32,
    pub stiffness: f32,
    pub damping: f32,
}

impl DetentControl {
    pub fn new(detents: u8) -> Self {
        assert!(detents >= 2, "DetentControl needs at least two detents");
        Self {
            detents,
            index: 0,
            position: 0.0,
            velocity: 0.0,
            target: 0.0,
            travel: 0.08,
            grabbed: false,
            grab_origin: 0.0,
            grab_anchor: 0.0,
            stiffness: 600.0,
            damping: 44.0,
        }
    }

    /// Selects a detent directly (e.g. from desktop flap keys).
    pub fn set(&mut self, index: u8) {
        assert!(index < self.detents, "detent index out of range");
        self.index = index;
        self.target = index as f32;
    }

    /// Moves by `delta` detents, clamped to the available range.
    pub fn step(&mut self, delta: i8) {
        let max = self.detents as i16 - 1;
        let next = (self.index as i16 + delta as i16).clamp(0, max) as u8;
        self.set(next);
    }

    /// Starts a controller grab at `pose` (meters along the lever travel).
    pub fn grab(&mut self, pose: f32) {
        assert!(!self.grabbed, "DetentControl::grab called while already grabbed");
        self.grabbed = true;
        self.grab_origin = pose;
        self.grab_anchor = self.position;
    }

    /// Updates the target from a controller pose; snapping happens on release.
    pub fn drag(&mut self, pose: f32) {
        assert!(self.grabbed, "DetentControl::drag called without an active grab");
        let spacing = self.travel / (self.detents - 1) as f32;
        let max = (self.detents - 1) as f32;
        let desired = (self.grab_anchor + (pose - self.grab_origin) / spacing).clamp(0.0, max);
        self.target = desired;
        self.index = desired.round().clamp(0.0, max) as u8;
    }

    /// Releases the grab, snapping to the nearest detent.
    pub fn release(&mut self) {
        assert!(self.grabbed, "DetentControl::release called without an active grab");
        self.grabbed = false;
        self.target = self.index as f32;
    }

    pub fn update(&mut self, dt: f32) {
        let (p, vel) = spring_step(
            self.position,
            self.velocity,
            self.target,
            self.stiffness,
            self.damping,
            dt,
        );
        let max = (self.detents - 1) as f32;
        self.position = p.clamp(0.0, max);
        self.velocity = vel;
    }

    pub fn value(&self) -> u8 {
        self.index
    }

    pub fn is_grabbed(&self) -> bool {
        self.grabbed
    }
}

/// Two-position toggle switch, used for ignition and panel switches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToggleSwitch {
    pub on: bool,
    /// Animated throw in `0..=1` (0 = off, 1 = on).
    pub position: f32,
    pub velocity: f32,
    pub target: f32,
    /// Physical throw distance in meters.
    pub travel: f32,
    pub grabbed: bool,
    pub grab_origin: f32,
    pub grab_anchor: f32,
    pub stiffness: f32,
    pub damping: f32,
}

impl Default for ToggleSwitch {
    fn default() -> Self {
        Self::new()
    }
}

impl ToggleSwitch {
    pub fn new() -> Self {
        Self {
            on: false,
            position: 0.0,
            velocity: 0.0,
            target: 0.0,
            travel: 0.022,
            grabbed: false,
            grab_origin: 0.0,
            grab_anchor: 0.0,
            stiffness: 700.0,
            damping: 46.0,
        }
    }

    pub fn set(&mut self, on: bool) {
        assert!(!self.grabbed, "ToggleSwitch::set called while grabbed");
        self.on = on;
        self.target = if on { 1.0 } else { 0.0 };
    }

    /// Flips the switch (desktop click or controller trigger without drag).
    pub fn toggle(&mut self) {
        assert!(!self.grabbed, "ToggleSwitch::toggle called while grabbed");
        self.set(!self.on);
    }

    /// Starts a controller grab at `pose` (meters along the throw).
    pub fn grab(&mut self, pose: f32) {
        assert!(!self.grabbed, "ToggleSwitch::grab called while already grabbed");
        self.grabbed = true;
        self.grab_origin = pose;
        self.grab_anchor = self.position;
    }

    /// Follows the controller while the switch is held.
    pub fn drag(&mut self, pose: f32) {
        assert!(self.grabbed, "ToggleSwitch::drag called without an active grab");
        let desired = (self.grab_anchor + (pose - self.grab_origin) / self.travel).clamp(0.0, 1.0);
        self.target = desired;
        self.on = desired >= 0.5;
    }

    /// Releases the grab, snapping to the nearest throw position.
    pub fn release(&mut self) {
        assert!(self.grabbed, "ToggleSwitch::release called without an active grab");
        self.grabbed = false;
        self.target = if self.on { 1.0 } else { 0.0 };
    }

    pub fn update(&mut self, dt: f32) {
        let (p, vel) = spring_step(
            self.position,
            self.velocity,
            self.target,
            self.stiffness,
            self.damping,
            dt,
        );
        self.position = p.clamp(0.0, 1.0);
        self.velocity = vel;
    }

    pub fn value(&self) -> bool {
        self.on
    }

    pub fn is_grabbed(&self) -> bool {
        self.grabbed
    }
}
