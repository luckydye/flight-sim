//! Real-time procedural audio for the Cessna 172S cockpit.
//!
//! The flight model writes its state into plain atomics with
//! [`FlightAudio::update`] and fires one-shot sounds with the `trigger_*`
//! methods. The synthesiser runs on the audio device's thread, only ever
//! reading those atomics, so the callback never locks, allocates or waits.
//!
//! Without an output device the engine still exists and every method is a
//! silent no-op, which keeps the simulator usable on headless machines.

use std::f32::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// Master output gain, low enough that the mix never turns harsh.
const MASTER_GAIN: f32 = 0.25;
/// Below this the engine is stopped and fades to silence.
const MIN_RUNNING_RPM: f32 = 50.0;
/// One-pole time constant for parameter changes, in seconds.
const SLEW_TIME: f32 = 0.04;

/// A panel switch: a short, crisp mechanical click.
const CLICK_SECONDS: f32 = 0.015;
/// A flap lever moving between detents: a heavier metallic clunk.
const FLAP_SECONDS: f32 = 0.040;
/// A main wheel touching down: a low-frequency tire thump.
const TOUCHDOWN_SECONDS: f32 = 0.120;

/// The flight model's side of the audio: atomics polled by the device thread.
#[derive(Default)]
struct Controls {
    rpm: AtomicU32,
    throttle: AtomicU32,
    airspeed_kts: AtomicU32,
    on_ground: AtomicBool,
    ignition: AtomicBool,
    starter: AtomicBool,
    flap_motor: AtomicBool,
    switch_clicks: AtomicU32,
    flap_detents: AtomicU32,
    touchdowns: AtomicU32,
}

impl Controls {
    /// A snapshot of the flight model, clamped to the range the synthesiser
    /// understands so a stray NaN can never reach the output.
    fn state(&self) -> EngineState {
        EngineState {
            rpm: sanitised(&self.rpm, 4000.0),
            throttle: sanitised(&self.throttle, 1.0),
            airspeed_kts: sanitised(&self.airspeed_kts, 400.0),
            on_ground: self.on_ground.load(Ordering::Relaxed),
            ignition: self.ignition.load(Ordering::Relaxed),
            starter: self.starter.load(Ordering::Relaxed),
            flap_motor: self.flap_motor.load(Ordering::Relaxed),
        }
    }

    /// Whether `counter` has been bumped since the last poll.
    fn take(counter: &AtomicU32, consumed: &mut u32) -> bool {
        let latest = counter.load(Ordering::Relaxed);
        if latest == *consumed {
            return false;
        }
        *consumed = latest;
        true
    }
}

fn sanitised(slot: &AtomicU32, max: f32) -> f32 {
    let value = f32::from_bits(slot.load(Ordering::Relaxed));
    if value.is_finite() {
        value.clamp(0.0, max)
    } else {
        0.0
    }
}

/// Everything the synthesiser needs to know about the current frame.
#[derive(Clone, Copy, Default)]
struct EngineState {
    rpm: f32,
    throttle: f32,
    airspeed_kts: f32,
    on_ground: bool,
    ignition: bool,
    starter: bool,
    flap_motor: bool,
}

/// A one-pole parameter follower, so a step never becomes a click.
struct Smooth {
    value: f32,
    coefficient: f32,
}

impl Smooth {
    fn new(rate: f32, time_constant: f32) -> Self {
        Self { value: 0.0, coefficient: 1.0 - (-1.0 / (rate * time_constant)).exp() }
    }

    fn process(&mut self, target: f32) -> f32 {
        self.value += self.coefficient * (target - self.value);
        self.value
    }
}

/// A gentle one-pole low-pass, used to take the fizz off noise.
struct Lowpass {
    value: f32,
    coefficient: f32,
}

impl Lowpass {
    fn new(rate: f32, cutoff_hz: f32) -> Self {
        Self { value: 0.0, coefficient: 1.0 - (-TAU * cutoff_hz / rate).exp() }
    }

    fn process(&mut self, input: f32) -> f32 {
        self.value += self.coefficient * (input - self.value);
        self.value
    }
}

/// White noise from a xorshift generator: cheap, deterministic, allocation-free.
struct Noise(u32);

/// Follows a system on/off flag, snapping fully silent once the fade is inaudible.
fn fade(follower: &mut Smooth, active: bool) -> f32 {
    let gain = follower.process(if active { 1.0 } else { 0.0 });
    if !active && gain < 1e-4 {
        follower.value = 0.0;
        0.0
    } else {
        gain
    }
}

impl Noise {
    fn new(seed: u32) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 * (1.0 / 8_388_607.5) - 1.0
    }
}

/// The synthesiser itself, owned by the device's callback.
struct Synth {
    dt: f32,
    noise: Noise,
    // Engine.
    phase: f32,
    prop_phase: f32,
    frequency: Smooth,
    level: Smooth,
    exhaust: Lowpass,
    ground: Smooth,
    ground_rumble: Lowpass,
    // Wind.
    wind_gain: Smooth,
    wind: Lowpass,
    // Starter motor.
    starter_gain: Smooth,
    starter_phase: f32,
    starter_chug_phase: f32,
    starter_thump_phase: f32,
    // Flap motor.
    flap_motor_gain: Smooth,
    flap_motor_phase: f32,
    // One-shots.
    switch_time: f32,
    switch_highpass: Lowpass,
    flap_time: f32,
    flap_body: Lowpass,
    touchdown_time: f32,
    touchdown_phase: f32,
    touchdown_body: Lowpass,
    // Triggers already consumed.
    consumed_switch: u32,
    consumed_flap: u32,
    consumed_touchdown: u32,
}

impl Synth {
    fn new(rate: f32) -> Self {
        Self {
            dt: 1.0 / rate,
            noise: Noise::new(0x9e37_79b9),
            phase: 0.0,
            prop_phase: 0.0,
            frequency: Smooth::new(rate, SLEW_TIME),
            level: Smooth::new(rate, SLEW_TIME),
            exhaust: Lowpass::new(rate, 180.0),
            ground: Smooth::new(rate, SLEW_TIME),
            ground_rumble: Lowpass::new(rate, 90.0),
            wind_gain: Smooth::new(rate, 0.15),
            wind: Lowpass::new(rate, 1200.0),
            starter_gain: Smooth::new(rate, SLEW_TIME),
            starter_phase: 0.0,
            starter_chug_phase: 0.0,
            starter_thump_phase: 0.0,
            flap_motor_gain: Smooth::new(rate, SLEW_TIME),
            flap_motor_phase: 0.0,
            switch_time: CLICK_SECONDS,
            switch_highpass: Lowpass::new(rate, 700.0),
            flap_time: FLAP_SECONDS,
            flap_body: Lowpass::new(rate, 1000.0),
            touchdown_time: TOUCHDOWN_SECONDS,
            touchdown_phase: 0.0,
            touchdown_body: Lowpass::new(rate, 120.0),
            consumed_switch: 0,
            consumed_flap: 0,
            consumed_touchdown: 0,
        }
    }

    fn render(&mut self, controls: &Controls, out: &mut [f32], channels: usize) {
        let state = controls.state();
        self.poll(controls);
        for frame in out.chunks_mut(channels) {
            frame.fill(self.sample(state));
        }
    }

    /// Starts a voice for every trigger the flight model has fired since the
    /// last callback. A voice retriggers from the start rather than stacking.
    fn poll(&mut self, controls: &Controls) {
        if Controls::take(&controls.switch_clicks, &mut self.consumed_switch) {
            self.switch_time = 0.0;
        }
        if Controls::take(&controls.flap_detents, &mut self.consumed_flap) {
            self.flap_time = 0.0;
        }
        if Controls::take(&controls.touchdowns, &mut self.consumed_touchdown) {
            self.touchdown_time = 0.0;
            self.touchdown_phase = 0.0;
        }
    }

    fn sample(&mut self, state: EngineState) -> f32 {
        let mix = self.engine(state)
            + self.wind(state)
            + self.starter(state)
            + self.flap_motor(state)
            + self.one_shots();
        mix.tanh() * MASTER_GAIN
    }

    /// A Lycoming IO-360: two firing pulses per revolution, with the exhaust
    /// note and prop wash that go with it.
    fn engine(&mut self, state: EngineState) -> f32 {
        let running = state.ignition && state.rpm >= MIN_RUNNING_RPM;
        let frequency = self.frequency.process(if running { state.rpm / 30.0 } else { 0.0 });
        let level = self.level.process(if running { 0.55 + 0.45 * state.throttle } else { 0.0 });
        let ground = self.ground.process(if state.on_ground { 1.0 } else { 0.0 });

        self.phase = (self.phase + frequency * self.dt).fract();
        self.prop_phase = (self.prop_phase + state.rpm / 60.0 * self.dt).fract();

        let angle = self.phase * TAU;
        let wave = angle.sin()
            + 0.45 * (2.0 * angle).sin()
            + 0.22 * (3.0 * angle).sin()
            + 0.12 * (4.0 * angle).sin();
        // Two blades passing the firewall twice per revolution, softly.
        let blade = 1.0 + 0.07 * (self.prop_phase * TAU).sin();

        let noise = self.noise.next();
        let exhaust = self.exhaust.process(noise);
        let rumble = self.ground_rumble.process(noise);

        (wave * 0.5 + exhaust * 0.35 + rumble * 0.18 * ground) * level * blade
    }

    /// Wind rush: filtered noise that grows with the square of airspeed.
    fn wind(&mut self, state: EngineState) -> f32 {
        let speed = state.airspeed_kts / 100.0;
        let gain = self.wind_gain.process(speed * speed * 0.5);
        let noise = self.noise.next();
        self.wind.process(noise) * gain
    }

    /// Electric starter motor and four-cylinder compression chug.
    fn starter(&mut self, state: EngineState) -> f32 {
        let gain = fade(&mut self.starter_gain, state.starter);
        if gain == 0.0 {
            return 0.0;
        }

        self.starter_chug_phase = (self.starter_chug_phase + 4.0 * self.dt).fract();
        let chug = (self.starter_chug_phase * TAU).sin();
        let frequency = 270.0 + 48.0 * chug;
        self.starter_phase = (self.starter_phase + frequency * self.dt).fract();
        let angle = self.starter_phase * TAU;
        let whine = (angle.sin() + 0.35 * (2.0 * angle).sin() + 0.15 * (3.0 * angle).sin())
            * (0.72 + 0.28 * chug);

        let cycle = self.starter_chug_phase;
        let pulse = (-cycle * 9.0).exp() * (cycle / 0.02).min(1.0);
        self.starter_thump_phase =
            (self.starter_thump_phase + (56.0 + 6.0 * chug) * self.dt).fract();
        let thump = (self.starter_thump_phase * TAU).sin() * pulse;
        (whine * 0.5 + thump * 0.5) * gain
    }

    /// Electric flap actuator: a subtle whir at 160 Hz with its 320 Hz harmonic.
    fn flap_motor(&mut self, state: EngineState) -> f32 {
        let gain = fade(&mut self.flap_motor_gain, state.flap_motor);
        if gain == 0.0 {
            return 0.0;
        }

        self.flap_motor_phase = (self.flap_motor_phase + 160.0 * self.dt).fract();
        let angle = self.flap_motor_phase * TAU;
        let hum = angle.sin() * 0.6 + (2.0 * angle).sin() * 0.35 + (3.0 * angle).sin() * 0.08;
        hum * gain * 0.35
    }

    fn one_shots(&mut self) -> f32 {
        let mut mix = 0.0;

        if self.switch_time < CLICK_SECONDS {
            let t = self.switch_time;
            self.switch_time += self.dt;
            let attack = (t / 0.0015).min(1.0);
            let envelope = (-t / 0.0045).exp() * attack;
            let noise = self.noise.next();
            let bright = noise - self.switch_highpass.process(noise);
            let body = (TAU * 2300.0 * t).sin();
            mix += (bright * 0.7 + body * 0.3) * envelope * 0.5;
        }

        if self.flap_time < FLAP_SECONDS {
            let t = self.flap_time;
            self.flap_time += self.dt;
            let attack = (t / 0.002).min(1.0);
            let envelope = (-t / 0.012).exp() * attack;
            let body = (TAU * 380.0 * t).sin() * 0.5 + (TAU * 617.0 * t).sin() * 0.3;
            let noise = self.flap_body.process(self.noise.next());
            mix += (body + noise * 0.5) * envelope * 0.55;
        }

        if self.touchdown_time < TOUCHDOWN_SECONDS {
            let t = self.touchdown_time;
            self.touchdown_time += self.dt;
            let attack = (t / 0.002).min(1.0);
            let envelope = (-t / 0.04).exp() * attack;
            let frequency = 72.0 - 34.0 * (t / TOUCHDOWN_SECONDS).min(1.0);
            self.touchdown_phase = (self.touchdown_phase + frequency * self.dt).fract();
            let body = (self.touchdown_phase * TAU).sin();
            let noise = self.touchdown_body.process(self.noise.next());
            mix += (body * 0.8 + noise * 0.35) * envelope * 0.85;
        }

        mix
    }
}

/// Procedural cockpit and engine audio.
///
/// Dropping this stops the device. If no output device could be opened the
/// stream is `None` and every method quietly does nothing.
pub struct FlightAudio {
    controls: Arc<Controls>,
    stream: Option<cpal::Stream>,
}

impl FlightAudio {
    /// Opens the default output device. Never panics: without a usable device
    /// the returned engine is silent.
    pub fn start() -> Self {
        let controls = Arc::new(Controls::default());
        let stream = open_stream(Arc::clone(&controls));
        Self { controls, stream }
    }

    /// Whether a device is open and playing.
    pub fn is_active(&self) -> bool {
        self.stream.is_some()
    }

    /// Goes on playing: a browser holds all sound back until the page is clicked.
    pub fn resume(&self) -> Result<(), String> {
        self.stream.as_ref().map_or(Ok(()), |stream| stream.play().map_err(|e| e.to_string()))
    }

    /// Publishes the current flight state. Called from the simulation thread.
    pub fn update(&self, rpm: f32, throttle: f32, airspeed_kts: f32, on_ground: bool, ignition: bool) {
        self.controls.rpm.store(rpm.to_bits(), Ordering::Relaxed);
        self.controls.throttle.store(throttle.to_bits(), Ordering::Relaxed);
        self.controls.airspeed_kts.store(airspeed_kts.to_bits(), Ordering::Relaxed);
        self.controls.on_ground.store(on_ground, Ordering::Relaxed);
        self.controls.ignition.store(ignition, Ordering::Relaxed);
    }

    /// Whether the starter motor is cranking.
    pub fn set_starter(&self, active: bool) {
        self.controls.starter.store(active, Ordering::Relaxed);
    }

    /// Whether the electric flap motor is running.
    pub fn set_flap_motor(&self, active: bool) {
        self.controls.flap_motor.store(active, Ordering::Relaxed);
    }

    /// A panel switch clicking over.
    pub fn trigger_switch_click(&self) {
        self.controls.switch_clicks.fetch_add(1, Ordering::Relaxed);
    }

    /// A flap lever landing in its next detent.
    pub fn trigger_flap_detent(&self) {
        self.controls.flap_detents.fetch_add(1, Ordering::Relaxed);
    }

    /// A main wheel touching down.
    pub fn trigger_touchdown(&self) {
        self.controls.touchdowns.fetch_add(1, Ordering::Relaxed);
    }
}

/// Builds and starts the output stream, or returns `None` if the machine has
/// no device that accepts 32-bit floats.
fn open_stream(controls: Arc<Controls>) -> Option<cpal::Stream> {
    let device = cpal::default_host().default_output_device()?;
    let supported = device.default_output_config().ok()?;
    if supported.sample_format() != cpal::SampleFormat::F32 {
        return None;
    }
    let config = supported.config();
    let channels = usize::from(config.channels);
    let mut synth = Synth::new(config.sample_rate as f32);
    let stream = device
        .build_output_stream(
            config,
            move |out: &mut [f32], _| synth.render(&controls, out, channels),
            |_error: cpal::Error| {},
            None,
        )
        .ok()?;
    stream.play().ok()?;
    Some(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f32 = 48_000.0;

    fn controls(rpm: f32, throttle: f32, airspeed_kts: f32, on_ground: bool) -> Controls {
        let controls = Controls::default();
        controls.rpm.store(rpm.to_bits(), Ordering::Relaxed);
        controls.throttle.store(throttle.to_bits(), Ordering::Relaxed);
        controls.airspeed_kts.store(airspeed_kts.to_bits(), Ordering::Relaxed);
        controls.on_ground.store(on_ground, Ordering::Relaxed);
        controls.ignition.store(rpm >= MIN_RUNNING_RPM, Ordering::Relaxed);
        controls
    }

    fn render(synth: &mut Synth, controls: &Controls, seconds: f32) -> Vec<f32> {
        let mut out = vec![0.0; (RATE * seconds) as usize];
        synth.render(controls, &mut out, 1);
        out
    }

    fn rms(samples: &[f32]) -> f32 {
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
    }

    fn assert_clean(samples: &[f32]) {
        assert!(samples.iter().all(|s| s.is_finite()), "the mix produced a non-finite sample");
        assert!(samples.iter().all(|s| s.abs() <= 1.0), "the mix left -1..=1");
    }

    #[test]
    fn idle_engine_is_clean_and_audible() {
        let mut synth = Synth::new(RATE);
        let samples = render(&mut synth, &controls(700.0, 0.05, 0.0, true), 0.5);
        assert_clean(&samples);
        assert!(rms(&samples) > 0.005, "idle should be audible");
    }

    #[test]
    fn full_throttle_is_clean_and_louder_than_idle() {
        let mut idle = Synth::new(RATE);
        let idle_rms = rms(&render(&mut idle, &controls(700.0, 0.05, 0.0, false), 0.5));
        let mut full = Synth::new(RATE);
        let samples = render(&mut full, &controls(2700.0, 1.0, 120.0, false), 0.5);
        assert_clean(&samples);
        assert!(rms(&samples) > idle_rms, "full throttle should be louder than idle");
    }

    #[test]
    fn engine_is_silent_below_the_running_rpm() {
        let mut synth = Synth::new(RATE);
        let samples = render(&mut synth, &controls(30.0, 0.0, 0.0, true), 0.2);
        assert!(samples.iter().all(|s| *s == 0.0));
    }

    #[test]
    fn rpm_changes_are_click_free() {
        let mut synth = Synth::new(RATE);
        let controls = controls(700.0, 0.1, 0.0, true);
        let mut samples = render(&mut synth, &controls, 0.25);
        controls.rpm.store(2700.0f32.to_bits(), Ordering::Relaxed);
        controls.throttle.store(1.0f32.to_bits(), Ordering::Relaxed);
        samples.extend(render(&mut synth, &controls, 0.25));
        assert_clean(&samples);
        let step = samples.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        assert!(step < 0.05, "the rpm change produced a discontinuity of {step}");
    }

    #[test]
    fn wind_grows_with_the_square_of_airspeed() {
        let mut slow = Synth::new(RATE);
        let slow = render(&mut slow, &controls(0.0, 0.0, 50.0, false), 0.5);
        let mut fast = Synth::new(RATE);
        let fast = render(&mut fast, &controls(0.0, 0.0, 100.0, false), 0.5);
        assert_clean(&slow);
        assert_clean(&fast);
        assert!(rms(&slow) > 0.001, "50 kt should still be audible");
        assert!(rms(&fast) > 2.0 * rms(&slow), "wind should scale with airspeed squared");
    }

    #[test]
    fn switch_click_is_a_short_clean_transient() {
        let mut synth = Synth::new(RATE);
        let controls = Controls::default();
        controls.switch_clicks.fetch_add(1, Ordering::Relaxed);
        let samples = render(&mut synth, &controls, 0.1);
        assert_clean(&samples);
        // One sample of slack for float rounding at the voice's end.
        let frames = (CLICK_SECONDS * RATE) as usize + 1;
        assert!(rms(&samples[..frames]) > 0.001, "the click should be audible");
        assert!(samples[frames..].iter().all(|s| *s == 0.0), "the click should stop after 15 ms");
    }

    #[test]
    fn flap_detent_is_a_short_clean_transient() {
        let mut synth = Synth::new(RATE);
        let controls = Controls::default();
        controls.flap_detents.fetch_add(1, Ordering::Relaxed);
        let samples = render(&mut synth, &controls, 0.2);
        assert_clean(&samples);
        let frames = (FLAP_SECONDS * RATE) as usize + 1;
        assert!(rms(&samples[..frames]) > 0.001, "the detent should be audible");
        assert!(samples[frames..].iter().all(|s| *s == 0.0), "the detent should stop after 40 ms");
    }

    #[test]
    fn touchdown_is_a_short_clean_transient() {
        let mut synth = Synth::new(RATE);
        let controls = Controls::default();
        controls.touchdowns.fetch_add(1, Ordering::Relaxed);
        let samples = render(&mut synth, &controls, 0.3);
        assert_clean(&samples);
        let frames = (TOUCHDOWN_SECONDS * RATE) as usize + 1;
        assert!(rms(&samples[..frames]) > 0.001, "the thump should be audible");
        assert!(samples[frames..].iter().all(|s| *s == 0.0), "the thump should stop after 120 ms");
    }

    #[test]
    fn starter_motor_is_audible_and_fades_to_silence() {
        let mut synth = Synth::new(RATE);
        let controls = Controls::default();
        controls.starter.store(true, Ordering::Relaxed);
        let mut samples = render(&mut synth, &controls, 0.5);
        assert_clean(&samples);
        assert!(rms(&samples) > 0.005, "the starter should be audible");

        controls.starter.store(false, Ordering::Relaxed);
        samples.extend(render(&mut synth, &controls, 0.5));
        assert_clean(&samples);
        let step = samples.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        assert!(step < 0.05, "the starter produced a discontinuity of {step}");
        let tail = &samples[samples.len() - (RATE * 0.05) as usize..];
        assert!(tail.iter().all(|s| *s == 0.0), "the starter should fade to silence");
    }

    #[test]
    fn flap_motor_is_audible_and_fades_to_silence() {
        let mut synth = Synth::new(RATE);
        let controls = Controls::default();
        controls.flap_motor.store(true, Ordering::Relaxed);
        let mut samples = render(&mut synth, &controls, 0.5);
        assert_clean(&samples);
        assert!(rms(&samples) > 0.003, "the flap motor should be audible");

        controls.flap_motor.store(false, Ordering::Relaxed);
        samples.extend(render(&mut synth, &controls, 0.5));
        assert_clean(&samples);
        let step = samples.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        assert!(step < 0.05, "the flap motor produced a discontinuity of {step}");
        let tail = &samples[samples.len() - (RATE * 0.05) as usize..];
        assert!(tail.iter().all(|s| *s == 0.0), "the flap motor should fade to silence");
    }

    #[test]
    fn system_state_setters_publish_to_the_device_thread() {
        let audio = FlightAudio { controls: Arc::new(Controls::default()), stream: None };
        audio.set_starter(true);
        audio.set_flap_motor(true);
        assert!(audio.controls.starter.load(Ordering::Relaxed));
        assert!(audio.controls.flap_motor.load(Ordering::Relaxed));
        audio.set_starter(false);
        audio.set_flap_motor(false);
        assert!(!audio.controls.starter.load(Ordering::Relaxed));
        assert!(!audio.controls.flap_motor.load(Ordering::Relaxed));
    }

    #[test]
    fn a_trigger_fires_exactly_once() {
        let mut synth = Synth::new(RATE);
        let controls = Controls::default();
        controls.switch_clicks.fetch_add(1, Ordering::Relaxed);
        assert!(render(&mut synth, &controls, 0.1).iter().any(|s| *s != 0.0));
        assert!(render(&mut synth, &controls, 0.1).iter().all(|s| *s == 0.0));
    }
}
