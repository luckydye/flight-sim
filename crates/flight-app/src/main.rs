//! Native desktop host for the greybox Cessna 172.
//!
//! A winit window and a cheet-renderer (wgpu) surface show the cockpit and the
//! floating-origin world around it. The flight model advances at a fixed
//! 120 Hz from an accumulator, and the camera rides at the pilot's eye, so the
//! view rolls and pitches with the aircraft. Click to take the mouse for head
//! look, Escape to give it back, C to recenter it.
//!
//! `--xr` shows the cockpit in a headset through OpenXR (SteamVR) instead.
//! The window stays open, small, for the keyboard controls and the
//! telemetry title. Your head is put at the pilot's eye on the first tracked
//! frame; press A/X on a controller (or C) to recenter the seat there again.
//! Squeeze a grip at the yoke, throttle, mixture or flap lever to take it;
//! the triggers are the rudder pedals (both together brake), and the right
//! stick's y winds the trim.
mod bench;
mod hands;
mod meter;
mod telemetry;

use cheet_renderer::{
    wgpu, Adaptation, AssetInstance, Camera, Composite, Fog, Frame, Grade, LensDistortion,
    LiftGammaGain, Light, Mist, Options, Renderer, SaturationBlend, Sky, Vertex, Vignette,
};
use flight_audio::FlightAudio;
use flight_cockpit::geometry::PLUNGER_TRAVEL;
use flight_cockpit::{
    build_cockpit_mesh, build_world_mesh, AircraftModelSet, DetentControl, Grab2Axis, Slide1D,
};
use flight_core::{FlightSim, MagnetoSwitch, Weather, FIXED_DT};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use telemetry::TelemetryRecorder;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

/// Vertical field of view across the window's height.
const FOV_Y: f32 = 60.0 * std::f32::consts::PI / 180.0;
/// The longest frame the simulation catches up on at once.
const MAX_FRAME_DT: f32 = 0.05;
/// Radians the head turns per mouse count.
const TURN: f32 = 0.0025;
/// Throttle travel per second while R or F is held.
const THROTTLE_RATE: f32 = 0.55;
/// Rudder travel per second while Q or E is held.
const RUDDER_RATE: f32 = 0.50;
/// Yoke pitch/roll travel per second while W/S/A/D or arrow keys are held.
const YOKE_RATE: f32 = 0.45;
/// Trim and mixture travel per second while T/G or M/N are held.
const TRIM_RATE: f32 = 0.65;
const MIXTURE_RATE: f32 = 0.55;
/// Seconds between window-title telemetry updates.
const TITLE_INTERVAL: f32 = 0.2;
/// Yoke deflection radius in metres for controller grabs.
const YOKE_RADIUS: f32 = 0.12;
/// Head yaw limit and pitch limit in radians (in-cockpit).
const HEAD_YAW_LIMIT: f32 = 2.7;
const HEAD_PITCH_LIMIT: f32 = 1.35;
/// Walk-around speed in metres per second (Shift for faster).
const WALK_SPEED: f32 = 3.5;
const WALK_FAST: f32 = 3.0;
/// Headset near and far planes: nearer than the desktop's, since hands and
/// the yoke come close to the eyes.
const XR_NEAR: f32 = 0.05;
const XR_FAR: f32 = 4000.0;
/// Controller stick travel ignored around centre.
const STICK_DEADZONE: f32 = 0.12;

/// Where frames go.
enum Display {
    Desktop { surface: wgpu::Surface<'static>, config: wgpu::SurfaceConfiguration },
    Headset { controllers: cheet_xr::Controllers, xr: cheet_xr::Session },
    /// `--bench-xr`: two offscreen eye layers.
    Bench { eyes: wgpu::Texture },
}

struct Opened {
    window: Arc<Window>,
    // Dropped before `display`, whose headset session owns the device's images.
    renderer: Renderer,
    models: AircraftModelSet,
    display: Display,
}

struct App {
    sim: FlightSim,
    /// Draw to a headset rather than the window.
    xr: bool,
    /// Benchmark the headset's frame offscreen, then exit.
    bench: bool,
    /// The play area's transform to the pilot's eye (heading levelled), set
    /// from the head pose when recentring. `None` recentres on the next frame.
    seat: Option<Mat4>,
    /// Whether a recentre button was down last frame.
    recenter_held: bool,
    /// Whether the headset had input focus last frame: gaining it (putting
    /// the headset on) recentres the seat.
    xr_focused: bool,
    /// Whether the last headset frame was foveated (eyes tracked).
    foveated: bool,
    meter: meter::Meter,
    /// Which controls the headset's hands hold.
    cockpit_hands: hands::CockpitHands,
    /// This frame's controller sticks, triggers and buttons.
    xr_input: cheet_xr::Input,
    /// Whether the triggers moved the rudder last frame, so letting them go
    /// centres the rudder without fighting Q/E.
    stick_rudder: bool,
    window: Option<Opened>,
    held: HashSet<KeyCode>,
    captured: bool,
    head_yaw: f32,
    head_pitch: f32,
    in_cockpit: bool,
    /// Walk-around eye position relative to the aircraft's floating origin.
    walk_offset: Vec3,
    walk_vel_y: f32,
    yoke: Grab2Axis,
    yoke_roll: f32,
    yoke_pitch: f32,
    throttle: Slide1D,
    brakes: Slide1D,
    flaps: DetentControl,
    rudder: f32,
    trim: f32,
    mixture: f32,
    was_on_ground: bool,
    weather_preset: usize,
    audio: FlightAudio,
    recorder: TelemetryRecorder,
    dynamic_verts: Vec<Vertex>,
    cockpit_verts: Vec<Vertex>,
    instances: Vec<AssetInstance>,
    options: Options,
    started: Instant,
    last: Instant,
    last_title: Instant,
    accumulator: f32,
    error: Option<String>,
}

impl App {
    fn new() -> Self {
        let now = Instant::now();
        let mut grade = Grade::default();
        grade.curves[0].factor = 0.0;
        grade.curves[1].factor = 0.0;
        grade.saturation = SaturationBlend { factor: 0.0, ..Default::default() };
        grade.lift_gamma_gain = LiftGammaGain { factor: 0.0, ..Default::default() };
        grade.grain = 0.0;

        let mut composite = Composite::default();
        composite.mist = Mist { start: 50.0, depth: 500.0, screen: 0.0 };
        composite.specular = 0.08;
        composite.light.factor = 0.0;
        composite.light_saturation = 0.0;

        let options = Options {
            time: 0.0,
            ambient: [1.0, 1.0, 1.0],
            background: [0.35, 0.58, 0.88],
            sky: Some(Sky::default()),
            fog: Fog { density: 0.0, ..Default::default() },
            composite,
            bloom: false,
            exposure: 0.4,
            adaptation: Adaptation { strength: 0.0, ..Default::default() },
            grade,
            vignette: Vignette { factor: 0.0, ..Default::default() },
            lens_distortion: LensDistortion { distortion: 0.0, dispersion: 0.0 },
            chromatic_aberration: 0.0,
            view_gamma: 1.0,
            shadow_bias: 0.004,
            shadow_normal_bias: 0.004,
            shadow_softness: 0.35,
            ..Default::default()
        };
        let cold = std::env::args().any(|a| a == "--cold");
        let sim = if cold { FlightSim::new_cold_and_dark() } else { FlightSim::new_on_runway() };
        let initial_mixture = sim.controls.mixture;
        Self {
            sim,
            xr: std::env::args().any(|a| a == "--xr"),
            bench: std::env::args().any(|a| a == "--bench-xr"),
            seat: None,
            recenter_held: false,
            xr_focused: false,
            foveated: false,
            meter: meter::Meter::default(),
            cockpit_hands: hands::CockpitHands::default(),
            xr_input: cheet_xr::Input::default(),
            stick_rudder: false,
            window: None,
            held: HashSet::new(),
            captured: false,
            head_yaw: 0.0,
            head_pitch: 0.0,
            in_cockpit: true,
            walk_offset: Vec3::ZERO,
            walk_vel_y: 0.0,
            yoke: Grab2Axis::new(YOKE_RADIUS),
            yoke_roll: 0.0,
            yoke_pitch: 0.0,
            throttle: Slide1D::new(PLUNGER_TRAVEL),
            brakes: Slide1D::new(1.0),
            flaps: hands::flap_lever(),
            rudder: 0.0,
            trim: 0.0,
            mixture: initial_mixture,
            was_on_ground: true,
            weather_preset: 0,
            audio: FlightAudio::start(),
            recorder: {
                let mut r = TelemetryRecorder::new(20.0);
                if std::env::args().any(|a| a == "--record") {
                    let _ = r.start();
                }
                r
            },
            dynamic_verts: Vec::new(),
            cockpit_verts: Vec::new(),
            instances: Vec::new(),
            options,
            started: now,
            last: now,
            last_title: now,
            accumulator: 0.0,
            error: None,
        }
    }

    fn open(&mut self, event_loop: &ActiveEventLoop) -> Result<Opened, String> {
        let size = if self.xr { LogicalSize::new(960, 120) } else { LogicalSize::new(1440, 810) };
        let attributes = Window::default_attributes()
            .with_title("Cessna 172 · flight-sim")
            .with_inner_size(size);
        let attributes = attributes.with_visible(!self.bench);
        let window = Arc::new(event_loop.create_window(attributes).map_err(|e| e.to_string())?);
        if self.bench {
            let (device, queue) = bench::device()?;
            let (eyes, format) = bench::targets(&device);
            let [width, height] = bench::SIZE;
            let mut renderer = Renderer::new(device, queue, format, width, height)?;
            let models = AircraftModelSet::load_from_dir(Path::new("assets/cessna-172"), &mut renderer)?;
            return Ok(Opened { window, renderer, models, display: Display::Bench { eyes } });
        }
        if self.xr {
            return Self::open_headset(window);
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            flags: wgpu::InstanceFlags::default() - wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL,
            ..wgpu::InstanceDescriptor::new_without_display_handle_from_env()
        });
        let surface = instance.create_surface(window.clone()).map_err(|e| e.to_string())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .map_err(|e| format!("No GPU adapter: {e}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: Renderer::limits(&adapter.limits()),
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        // The renderer encodes display light itself, so the surface must not.
        let format = surface
            .get_capabilities(&adapter)
            .formats
            .into_iter()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .ok_or("The window's surface has no non-sRGB 8-bit format")?;
        let size = window.inner_size().to_logical::<u32>(window.scale_factor());
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            color_space: wgpu::SurfaceColorSpace::Auto,
            desired_maximum_frame_latency: 1,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
        };
        let mut renderer = Renderer::new(device, queue, format, config.width, config.height)?;
        surface.configure(renderer.device(), &config);
        let models = AircraftModelSet::load_from_dir(Path::new("assets/cessna-172"), &mut renderer)?;
        Ok(Opened { window, renderer, models, display: Display::Desktop { surface, config } })
    }

    /// The headset session, and a renderer on the GPU OpenXR chose. The
    /// window is kept for keyboard input only.
    fn open_headset(window: Arc<Window>) -> Result<Opened, String> {
        let xr = cheet_xr::Session::new(cheet_xr::Gpu::new("flight-sim")?)?;
        let controllers = cheet_xr::Controllers::new(xr.instance(), &xr.session)?;
        let [width, height] = xr.size();
        let mut renderer =
            Renderer::new(xr.device().clone(), xr.queue().clone(), xr.format(), width, height)?;
        cheet_xr::gloves::upload(&mut renderer)?;
        // Depth first, so the shading runs once per pixel of the dense
        // cockpit: the world pass takes about half the time.
        renderer.set_depth_prepass(true);
        let models = AircraftModelSet::load_from_dir(Path::new("assets/cessna-172"), &mut renderer)?;
        Ok(Opened { window, renderer, models, display: Display::Headset { controllers, xr } })
    }

    fn capture(&mut self, captured: bool) -> Result<(), String> {
        let window = &self.window.as_ref().ok_or("No window to capture the mouse in")?.window;
        if captured {
            window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
                .map_err(|e| format!("The mouse cannot be captured: {e}"))?;
        } else {
            window.set_cursor_grab(CursorGrabMode::None).map_err(|e| e.to_string())?;
        }
        window.set_cursor_visible(!captured);
        self.captured = captured;
        self.held.clear();
        Ok(())
    }

    /// Springs the desktop controls toward the held keys and feeds the result
    /// to the flight model.
    fn update_controls(&mut self, dt: f32) {
        let keys = &self.held;
        let down = |codes: &[KeyCode]| codes.iter().any(|code| keys.contains(code));
        let axis = |negative: &[KeyCode], positive: &[KeyCode]| {
            f32::from(down(positive)) - f32::from(down(negative))
        };

        if !self.in_cockpit {
            let yaw_rot = Quat::from_rotation_y(self.head_yaw);
            let forward = yaw_rot * Vec3::NEG_Z;
            let right = yaw_rot * Vec3::X;
            let move_dir = forward
                * axis(
                    &[KeyCode::KeyS, KeyCode::ArrowDown],
                    &[KeyCode::KeyW, KeyCode::ArrowUp],
                )
                + right
                    * axis(
                        &[KeyCode::KeyA, KeyCode::ArrowLeft],
                        &[KeyCode::KeyD, KeyCode::ArrowRight],
                    );
            let speed = if down(&[KeyCode::ShiftLeft, KeyCode::ShiftRight]) {
                WALK_SPEED * WALK_FAST
            } else {
                WALK_SPEED
            };
            self.walk_offset += move_dir.normalize_or_zero() * speed * dt;
            // Grounded character controller with gravity and Space to jump.
            let ground_eye_y = 1.65 - self.sim.state.position.y;
            let grounded = self.walk_offset.y <= ground_eye_y + 0.01;
            if grounded && down(&[KeyCode::Space]) {
                self.walk_vel_y = 4.6;
            }
            self.walk_vel_y -= 9.81 * dt;
            self.walk_offset.y += self.walk_vel_y * dt;
            if self.walk_offset.y < ground_eye_y {
                self.walk_offset.y = ground_eye_y;
                self.walk_vel_y = 0.0;
            }
            return;
        }

        let pitch = axis(&[KeyCode::KeyW, KeyCode::ArrowUp], &[KeyCode::KeyS, KeyCode::ArrowDown]);
        let roll = axis(&[KeyCode::KeyA, KeyCode::ArrowLeft], &[KeyCode::KeyD, KeyCode::ArrowRight]);
        let yaw = axis(&[KeyCode::KeyQ], &[KeyCode::KeyE]);
        let throttle = axis(&[KeyCode::KeyF, KeyCode::Minus], &[KeyCode::KeyR, KeyCode::Equal]);
        let trim_input = axis(&[KeyCode::KeyT], &[KeyCode::KeyG]);
        let mixture_input = axis(&[KeyCode::KeyN], &[KeyCode::KeyM]);

        if roll != 0.0 {
            self.yoke_roll = (self.yoke_roll + roll * YOKE_RATE * dt).clamp(-1.0, 1.0);
        } else {
            // Roll commands roll rate, so centering when A/D is released holds the current bank angle.
            let decay = 1.6 * dt;
            if self.yoke_roll.abs() <= decay {
                self.yoke_roll = 0.0;
            } else {
                self.yoke_roll -= self.yoke_roll.signum() * decay;
            }
        }
        // Pitch stays where you leave it (relative) so you can hold a steady climb/glide on keyboard;
        // Space still centers pitch, roll, and rudder.
        if pitch != 0.0 {
            self.yoke_pitch = (self.yoke_pitch + pitch * YOKE_RATE * dt).clamp(-1.0, 1.0);
        }
        if !self.yoke.is_grabbed() {
            self.yoke.set_desktop(self.yoke_roll, self.yoke_pitch);
        }
        self.yoke.update(dt);
        if throttle != 0.0 {
            self.throttle.nudge(throttle * THROTTLE_RATE * dt);
        }
        self.throttle.update(dt);
        // The triggers are the pedals: each pushes its own side's rudder, and
        // pressing both together is the toe brakes. B brakes fully.
        let [left, right] = self.xr_input.trigger;
        let brake = if down(&[KeyCode::KeyB]) { 1.0 } else { left.min(right) };
        self.brakes.set_desktop(brake);
        self.brakes.update(dt);
        self.flaps.update(dt);

        if yaw != 0.0 {
            self.rudder = (self.rudder + yaw * RUDDER_RATE * dt).clamp(-1.0, 1.0);
        }
        // Releasing both triggers centres the rudder.
        let pedals = right - left;
        if pedals.abs() > STICK_DEADZONE {
            self.rudder = pedals.clamp(-1.0, 1.0);
            self.stick_rudder = true;
        } else if self.stick_rudder {
            self.rudder = 0.0;
            self.stick_rudder = false;
        }
        // The right stick's y winds the trim: forward is nose down, as T is.
        let wheel = self.xr_input.sticks[1][1];
        let trim_input = if wheel.abs() > STICK_DEADZONE { -wheel } else { trim_input };
        if trim_input != 0.0 {
            self.trim = (self.trim + trim_input * TRIM_RATE * dt).clamp(-1.0, 1.0);
        }
        if mixture_input != 0.0 {
            self.mixture = (self.mixture + mixture_input * MIXTURE_RATE * dt).clamp(0.0, 1.0);
        }

        let [roll, pitch] = self.yoke.value();
        self.sim.controls.roll = roll;
        self.sim.controls.pitch = pitch;
        self.sim.controls.yaw = self.rudder;
        self.sim.controls.trim = self.trim;
        self.sim.controls.mixture = self.mixture;
        self.sim.controls.throttle = self.throttle.value();
        self.sim.controls.brakes = self.brakes.value();
        self.sim.controls.flaps = self.flaps.value();
    }

    /// Advances the flight model in fixed 120 Hz steps from the accumulator.
    fn advance(&mut self, dt: f32) {
        self.accumulator += dt;
        while self.accumulator >= FIXED_DT {
            self.sim.step(FIXED_DT);
            self.accumulator -= FIXED_DT;
        }
    }

    /// Rebuilds the world and cockpit meshes for this frame. The world is
    /// authored in absolute coordinates and shifted by the aircraft position;
    /// the cockpit is local to the pilot eye and only rotated, since the eye
    /// is the floating origin.
    fn build_meshes(&mut self, elapsed: f32) {
        self.dynamic_verts.clear();
        self.cockpit_verts.clear();
        let state = self.sim.state;
        build_world_mesh(state.position, state.orientation, &mut self.dynamic_verts);
        build_cockpit_mesh(
            &self.sim.controls,
            &self.sim.instruments,
            elapsed,
            state.rpm,
            &mut self.cockpit_verts,
        );
        let rotation = state.orientation;
        self.dynamic_verts.extend(self.cockpit_verts.iter().map(|vertex| Vertex {
            position: (rotation * Vec3::from_array(vertex.position)).to_array(),
            normal: (rotation * Vec3::from_array(vertex.normal)).to_array(),
            color: vertex.color,
            material: vertex.material,
        }));
    }

    fn set_title(&self) {
        let Some(opened) = self.window.as_ref() else { return };
        let instruments = &self.sim.instruments;
        let controls = &self.sim.controls;
        let ground = if self.sim.state.on_ground { "GND" } else { "AIR" };
        let rec = if self.recorder.is_recording() { " · REC" } else { "" };
        let mag = match controls.magnetos {
            MagnetoSwitch::Off => "OFF",
            MagnetoSwitch::Right => "R",
            MagnetoSwitch::Left => "L",
            MagnetoSwitch::Both => "BOTH",
            MagnetoSwitch::Start => "START",
        };
        let mstr = if controls.master_switch { "ON" } else { "OFF" };
        let wx = match self.weather_preset {
            0 => "CALM",
            1 => "HDW 12kt",
            2 => "XWD 10kt",
            _ => "GUSTY",
        };
        opened.window.set_title(&format!(
            "C172S · IAS {:.0} kt · ALT {:.0} ft · VSI {:+.0} · {:.0} RPM · THR {:.0}% · MIX {:.0}% · FLAP {:.0}° · MSTR {} · MAG {} · {} · {}{}",
            instruments.airspeed_kts,
            instruments.altitude_ft,
            instruments.vsi_fpm,
            instruments.rpm,
            controls.throttle * 100.0,
            controls.mixture * 100.0,
            self.sim.state.flap_deg,
            mstr,
            mag,
            wx,
            ground,
            rec,
        ));
    }

    fn reset(&mut self) {
        self.sim.reset_on_runway();
        self.yoke = Grab2Axis::new(YOKE_RADIUS);
        self.yoke_roll = 0.0;
        self.yoke_pitch = 0.0;
        self.throttle = Slide1D::new(PLUNGER_TRAVEL);
        self.brakes = Slide1D::new(1.0);
        self.flaps = hands::flap_lever();
        // The new controls are held by no one.
        self.cockpit_hands = hands::CockpitHands::default();
        self.rudder = 0.0;
        self.trim = 0.0;
        self.mixture = 1.0;
        self.was_on_ground = true;
        self.accumulator = 0.0;
        self.head_yaw = 0.0;
        self.head_pitch = 0.0;
    }

    /// Advances controls, flight model and audio to now, and rebuilds this
    /// frame's meshes and instances: everything but the view.
    fn update(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().min(MAX_FRAME_DT);
        self.last = now;
        let elapsed = (now - self.started).as_secs_f32();

        self.update_controls(dt);
        self.advance(dt);
        self.recorder.record(
            dt,
            elapsed,
            &self.sim.state,
            &self.sim.controls,
            &self.sim.instruments,
        );
        if !self.was_on_ground && self.sim.state.on_ground {
            self.audio.trigger_touchdown();
        }
        self.was_on_ground = self.sim.state.on_ground;
        self.audio.update(
            self.sim.state.rpm,
            self.sim.controls.throttle,
            self.sim.instruments.airspeed_kts,
            self.sim.state.on_ground,
            self.sim.controls.ignition,
        );
        self.audio.set_starter(self.sim.state.starter_active);
        self.audio.set_flap_motor(self.sim.state.flap_motor_active);
        let use_greybox_cockpit = self
            .window
            .as_ref()
            .map_or(true, |opened| !opened.models.has_cockpit_shell());
        if use_greybox_cockpit {
            self.build_meshes(elapsed);
        } else {
            self.dynamic_verts.clear();
            build_world_mesh(
                self.sim.state.position,
                self.sim.state.orientation,
                &mut self.dynamic_verts,
            );
        }
        self.instances.clear();
        if let Some(opened) = self.window.as_ref() {
            opened.models.build_instances(
                self.sim.state.orientation,
                &self.sim.controls,
                &self.sim.instruments,
                elapsed,
                self.sim.state.rpm,
                &mut self.instances,
            );
        }

        self.options.time = elapsed;
        if (now - self.last_title).as_secs_f32() >= TITLE_INTERVAL {
            self.set_title();
            self.last_title = now;
        }
    }

    /// The cabin dome light, which turns with the aircraft.
    fn dome_light(&self) -> Light {
        Light {
            position: (self.sim.state.orientation * Vec3::new(0.0, 0.22, 0.15)).to_array(),
            color: [1.0, 0.98, 0.94],
            intensity: 2.2,
            radius: 3.0,
            source_radius: 0.2,
            shadow_clearance: 0.15,
            bounce: true,
        }
    }

    /// One frame to the headset: waits for the compositor, steps the sim to
    /// then, and draws both eyes from the seat the head was recentred in.
    fn draw_headset(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        let opened = self.window.as_mut().ok_or("No headset to draw in")?;
        let Display::Headset { xr, controllers } = &mut opened.display else { return Ok(()) };
        match xr.poll()? {
            cheet_xr::Status::Exit => {
                event_loop.exit();
                return Ok(());
            }
            cheet_xr::Status::Idle => return Ok(()),
            cheet_xr::Status::Running => {}
        }
        // A pose taken while the headset sat on the desk faces anywhere:
        // recentre once it is worn.
        let focused = xr.focused();
        if focused && !self.xr_focused {
            self.seat = None;
        }
        self.xr_focused = focused;
        let Some(time) = xr.wait()? else { return Ok(()) };
        // Host work only: the compositor's wait above is not CPU cost.
        let frame_start = Instant::now();
        let input = controllers.read(&xr.session)?;
        let head = xr.head(time)?;

        // Recentre on the first tracked frame after focus, and on A/X.
        let recenter = input.primary[0] || input.primary[1];
        if let Some(head) = head {
            if self.seat.is_none() || (recenter && !self.recenter_held) {
                self.seat = Some(seat(head));
            }
        }
        self.recenter_held = recenter;
        self.xr_input = input;

        // Hands work the controls in the cockpit frame (the seat's), before
        // the controls spring and feed the flight model this frame.
        let controls = hands::Controls {
            yoke: &mut self.yoke,
            throttle: &mut self.throttle,
            mixture: &mut self.mixture,
            flaps: &mut self.flaps,
        };
        match self.seat.filter(|_| self.in_cockpit) {
            Some(seat) => {
                let local = controllers.poses(&xr.session, &xr.stage, time, seat)?;
                if self.cockpit_hands.update(local, input.squeeze, controls) {
                    self.audio.trigger_flap_detent();
                }
            }
            None => self.cockpit_hands.release_all(controls),
        }

        self.update();
        let light = self.dome_light();
        let seat = self.seat.unwrap_or(Mat4::IDENTITY);
        // The floating origin is the pilot's eye: in the cockpit the seat
        // turns with the aircraft; walking around, it stands where you walk.
        let placement = if self.in_cockpit {
            Mat4::from_quat(self.sim.state.orientation) * seat
        } else {
            Mat4::from_translation(self.walk_offset) * Mat4::from_rotation_y(self.head_yaw) * seat
        };
        let opened = self.window.as_mut().ok_or("No headset to draw in")?;
        let Display::Headset { xr, controllers } = &mut opened.display else { return Ok(()) };
        let hands = controllers.poses(&xr.session, &xr.stage, time, placement)?;
        cheet_xr::gloves::append(&hands, &mut self.instances);
        let gaze = controllers.gaze(&xr.session, &xr.stage, time, placement)?;
        opened.renderer.set_local_lights(&[light])?;

        let views = xr.views(time)?;
        let targets = xr.acquire()?;
        let eyes: Vec<_> = targets
            .iter()
            .zip(&views)
            .map(|(target, view)| (target, cheet_xr::camera(placement, view, XR_NEAR, XR_FAR)))
            .collect();
        let mask_vertices = xr.masks(&views);
        let masks: Vec<_> = mask_vertices.iter().map(Vec::as_slice).collect();
        let frame = Frame {
            visibility_masks: &masks,
            instances: &self.instances,
            options: self.options,
            dynamic: &self.dynamic_verts,
            ..Default::default()
        };
        // Foveated only where the eyes are tracked, so the full-resolution
        // region is where you look; without gaze, all of it is full
        // resolution rather than a blurred periphery around the centre.
        let foveated = gaze.is_some();
        if self.foveated && !foveated {
            // Foveation leaves the renderer at the periphery's scale.
            opened.renderer.set_render_scale(1.0)?;
        }
        self.foveated = foveated;
        let stats = match gaze {
            Some(gaze) => opened.renderer.render_foveated_views(&eyes, Some(gaze.to_array()), &frame)?,
            None => opened.renderer.render_views(&eyes, &frame)?,
        };
        let cpu = frame_start.elapsed();
        xr.submit(time, &views)?;
        self.meter.frame(cpu, stats, &opened.renderer, foveated);
        Ok(())
    }

    /// `--bench-xr`: the headset's frame, offscreen, at full resolution and
    /// then foveated, every pass of every frame timed. Exits when done.
    fn run_bench(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        // Roughly a headset's eyes: a little wider outward than inward.
        let fov = |left: f32, right: f32| cheet_xr::xr::Fovf {
            angle_left: left,
            angle_right: right,
            angle_up: 0.96,
            angle_down: -0.96,
        };
        let eyes_fov = [fov(-0.96, 0.83), fov(-0.83, 0.96)];
        // Once: the loop below blocks, and `exit` only lands after it.
        self.bench = false;
        let runs = [
            ("full resolution", false, false),
            ("full resolution + depth prepass", false, true),
            ("foveated, centred", true, false),
            ("foveated, centred + depth prepass", true, true),
        ];
        for (name, foveated, prepass) in runs {
            let opened = self.window.as_mut().ok_or("No bench renderer")?;
            opened.renderer.set_depth_prepass(prepass);
            if !foveated {
                opened.renderer.set_render_scale(1.0)?;
            }
            let mut samples = bench::Samples::default();
            for frame in 0..bench::WARMUP + bench::FRAMES {
                let start = Instant::now();
                self.update();
                let light = self.dome_light();
                let aircraft = Mat4::from_quat(self.sim.state.orientation);
                let opened = self.window.as_mut().ok_or("No bench renderer")?;
                let Display::Bench { eyes } = &opened.display else { return Ok(()) };
                let targets: [wgpu::TextureView; 2] = std::array::from_fn(|layer| {
                    eyes.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer as u32,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                });
                let cameras: Vec<_> = targets
                    .iter()
                    .zip(eyes_fov)
                    .zip([-0.032, 0.032])
                    .map(|((target, fov), x)| {
                        let to_world = aircraft * Mat4::from_translation(Vec3::new(x, 0.0, 0.0));
                        (target, cheet_xr::eye_camera(to_world, fov, XR_NEAR, XR_FAR))
                    })
                    .collect();
                opened.renderer.set_local_lights(&[light])?;
                let frame_data = Frame {
                    instances: &self.instances,
                    options: self.options,
                    dynamic: &self.dynamic_verts,
                    ..Default::default()
                };
                if foveated {
                    opened.renderer.render_foveated_views(&cameras, None, &frame_data)?;
                } else {
                    opened.renderer.render_views(&cameras, &frame_data)?;
                }
                opened
                    .renderer
                    .device()
                    .poll(wgpu::PollType::wait_indefinitely())
                    .map_err(|e| e.to_string())?;
                if frame >= bench::WARMUP {
                    samples.record(&opened.renderer, start.elapsed().as_secs_f32() * 1000.0);
                }
            }
            samples.print(name);
        }
        event_loop.exit();
        Ok(())
    }

    fn draw_desktop(&mut self) -> Result<(), String> {
        self.update();
        let light = self.dome_light();
        let opened = self.window.as_mut().ok_or("No window to draw in")?;
        let Display::Desktop { surface, config } = &mut opened.display else { return Ok(()) };
        use wgpu::CurrentSurfaceTexture::*;
        let output = match surface.get_current_texture() {
            Success(output) | Suboptimal(output) => output,
            Occluded | Timeout => {
                opened.window.request_redraw();
                return Ok(());
            }
            Lost | Outdated => {
                surface.configure(opened.renderer.device(), config);
                opened.window.request_redraw();
                return Ok(());
            }
            status => return Err(format!("Surface acquisition failed: {status:?}")),
        };

        let aspect = config.width as f32 / config.height as f32;
        let (eye, forward, up) = if self.in_cockpit {
            let head_rotation =
                Quat::from_rotation_y(self.head_yaw) * Quat::from_rotation_x(self.head_pitch);
            let cam_rotation = self.sim.state.orientation * head_rotation;
            (Vec3::ZERO, cam_rotation * Vec3::NEG_Z, cam_rotation * Vec3::Y)
        } else {
            let head_rotation =
                Quat::from_rotation_y(self.head_yaw) * Quat::from_rotation_x(self.head_pitch);
            (self.walk_offset, head_rotation * Vec3::NEG_Z, Vec3::Y)
        };
        let camera = Camera {
            view_projection: (Mat4::perspective_rh(FOV_Y, aspect, 0.12, 4000.0)
                * Mat4::look_to_rh(eye, forward, up))
            .to_cols_array(),
            eye: eye.to_array(),
            model: Mat4::IDENTITY.to_cols_array(),
            to_world: Mat4::IDENTITY.to_cols_array(),
            forward: forward.to_array(),
            fov_y: FOV_Y,
            depth_of_field: 0.0,
        };

        opened.renderer.set_local_lights(&[light])?;

        let view = output.texture.create_view(&Default::default());
        opened.renderer.render(
            &view,
            &Frame {
                camera,
                instances: &self.instances,
                options: self.options,
                dynamic: &self.dynamic_verts,
                ..Default::default()
            },
        )?;
        opened.renderer.queue().present(output);
        opened.window.request_redraw();
        Ok(())
    }

    fn handle(&mut self, event_loop: &ActiveEventLoop, event: WindowEvent) -> Result<(), String> {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                let opened = self.window.as_mut().ok_or("No window to resize")?;
                let Display::Desktop { surface, config } = &mut opened.display else { return Ok(()) };
                let size = size.to_logical::<u32>(opened.window.scale_factor());
                config.width = size.width.max(1);
                config.height = size.height.max(1);
                surface.configure(opened.renderer.device(), config);
                opened.renderer.resize(config.width, config.height)?;
            }
            WindowEvent::RedrawRequested if !self.xr && !self.bench => self.draw_desktop()?,
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } if !self.captured => self.capture(true)?,
            WindowEvent::Focused(false) if self.captured => self.capture(false)?,
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else { return Ok(()) };
                match (event.state, code) {
                    (ElementState::Pressed, KeyCode::Escape) if self.captured => {
                        self.capture(false)?;
                    }
                    (ElementState::Pressed, KeyCode::KeyC) if !event.repeat => {
                        self.head_yaw = 0.0;
                        self.head_pitch = 0.0;
                        self.seat = None;
                    }
                    (ElementState::Pressed, KeyCode::KeyV) if !event.repeat => {
                        self.in_cockpit = !self.in_cockpit;
                        if !self.in_cockpit {
                            // Step out onto the ground beside the left door, facing the plane.
                            let left = self.sim.state.orientation * Vec3::new(-3.2, 0.0, -0.4);
                            self.walk_offset = Vec3::new(left.x, 1.65 - self.sim.state.position.y, left.z);
                            self.head_yaw = -std::f32::consts::FRAC_PI_2;
                            self.head_pitch = -0.05;
                        } else {
                            self.head_yaw = 0.0;
                            self.head_pitch = 0.0;
                        }
                    }
                    (ElementState::Pressed, KeyCode::Space) if !event.repeat && self.in_cockpit => {
                        self.yoke_roll = 0.0;
                        self.yoke_pitch = 0.0;
                        self.rudder = 0.0;
                    }
                    (ElementState::Pressed, KeyCode::KeyK) if !event.repeat => {
                        self.sim.controls.master_switch = !self.sim.controls.master_switch;
                        self.audio.trigger_switch_click();
                        self.set_title();
                    }
                    (ElementState::Pressed, KeyCode::KeyI) if !event.repeat => {
                        self.sim.controls.magnetos = match self.sim.controls.magnetos {
                            MagnetoSwitch::Off => MagnetoSwitch::Right,
                            MagnetoSwitch::Right => MagnetoSwitch::Left,
                            MagnetoSwitch::Left => MagnetoSwitch::Both,
                            MagnetoSwitch::Both | MagnetoSwitch::Start => MagnetoSwitch::Off,
                        };
                        self.sim.controls.ignition =
                            self.sim.controls.magnetos != MagnetoSwitch::Off;
                        self.audio.trigger_switch_click();
                        self.set_title();
                    }
                    (ElementState::Pressed, KeyCode::KeyH) if !event.repeat => {
                        self.sim.controls.magnetos = MagnetoSwitch::Start;
                        self.sim.controls.ignition = true;
                        self.audio.trigger_switch_click();
                        self.set_title();
                    }
                    (ElementState::Released, KeyCode::KeyH) => {
                        if self.sim.controls.magnetos == MagnetoSwitch::Start {
                            self.sim.controls.magnetos = MagnetoSwitch::Both;
                            self.set_title();
                        }
                    }
                    (ElementState::Pressed, KeyCode::F5) if !event.repeat => {
                        self.weather_preset = (self.weather_preset + 1) % 4;
                        self.sim.weather = match self.weather_preset {
                            0 => Weather::calm(),
                            1 => Weather::headwind(12.0),
                            2 => Weather::crosswind(10.0),
                            _ => Weather::gusty_crosswind(),
                        };
                        self.audio.trigger_switch_click();
                        self.set_title();
                    }
                    (ElementState::Pressed, KeyCode::F9) if !event.repeat => {
                        let _ = self.recorder.toggle();
                        self.set_title();
                    }
                    (ElementState::Pressed, KeyCode::Backspace) if !event.repeat => self.reset(),
                    (ElementState::Pressed, KeyCode::BracketLeft) if !event.repeat => {
                        let prev = self.flaps.value();
                        self.flaps.step(1);
                        if self.flaps.value() != prev {
                            self.audio.trigger_flap_detent();
                        }
                    }
                    (ElementState::Pressed, KeyCode::BracketRight) if !event.repeat => {
                        let prev = self.flaps.value();
                        self.flaps.step(-1);
                        if self.flaps.value() != prev {
                            self.audio.trigger_flap_detent();
                        }
                    }
                    (ElementState::Pressed, code) => {
                        self.held.insert(code);
                    }
                    (ElementState::Released, code) => {
                        self.held.remove(&code);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, result: Result<(), String>) {
        if let Err(error) = result {
            self.error = Some(error);
            event_loop.exit();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let opened = self.open(event_loop).map(|opened| {
            opened.window.request_redraw();
            self.window = Some(opened);
        });
        if self.xr {
            // The compositor paces the frames, from `about_to_wait`.
            event_loop.set_control_flow(ControlFlow::Poll);
        }
        self.fail(event_loop, opened);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.bench && self.window.is_some() {
            let ran = self.run_bench(event_loop);
            self.fail(event_loop, ran);
            return;
        }
        if self.xr && self.window.is_some() {
            let drawn = self.draw_headset(event_loop);
            self.fail(event_loop, drawn);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let handled = self.handle(event_loop, event);
        self.fail(event_loop, handled);
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let (DeviceEvent::MouseMotion { delta }, true) = (event, self.captured) {
            self.head_yaw -= delta.0 as f32 * TURN;
            if self.in_cockpit {
                self.head_yaw = self.head_yaw.clamp(-HEAD_YAW_LIMIT, HEAD_YAW_LIMIT);
            }
            self.head_pitch =
                (self.head_pitch - delta.1 as f32 * TURN).clamp(-HEAD_PITCH_LIMIT, HEAD_PITCH_LIMIT);
        }
    }
}

/// The play-area transform that puts `head` (a head pose in the play area)
/// at the pilot's eye, facing forward: only its heading is undone, so the
/// horizon stays level whichever way the head was tilted.
fn seat(head: Mat4) -> Mat4 {
    let forward = head.transform_vector3(Vec3::NEG_Z);
    let heading = f32::atan2(-forward.x, -forward.z);
    Mat4::from_rotation_y(-heading) * Mat4::from_translation(-head.w_axis.truncate())
}

fn main() -> Result<(), String> {
    let mut app = App::new();
    EventLoop::new().map_err(|e| e.to_string())?.run_app(&mut app).map_err(|e| e.to_string())?;
    app.error.map_or(Ok(()), Err)
}
