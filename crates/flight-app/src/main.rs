//! Native desktop host for the greybox Cessna 172.
//!
//! A winit window and a cheet-renderer (wgpu) surface show the cockpit and the
//! floating-origin world around it. The simulation advances at the engine's
//! fixed 60 Hz from an accumulator, drawn between ticks, and the camera rides at the pilot's eye, so the
//! view rolls and pitches with the aircraft. Click to take the mouse for head
//! look, Escape to give it back, C to recenter it. With the mouse taken, look
//! at a control so the dot is on it, and hold the left button to work it.
//!
//! Started with no arguments it opens on a menu, where the flight is set up;
//! with any, it goes where they say.
//!
//! `--join <host:port>` flies with others in a room of `flight-server`'s, or
//! `--join wss://<host>` of the Cloudflare worker's (wrangler.toml),
//! `--room <name>` in one of its others, `--name <name>` as someone. To ride
//! as someone's co-pilot, get out (V), walk to their aircraft and press E
//! at it: the pilot's seat is taken first, then the co-pilot's.
//!
//! `--xr` shows the cockpit in a headset through OpenXR (SteamVR) instead.
//! The window stays open, small, for the keyboard controls and the
//! telemetry title. Your head is put at the pilot's eye on the first tracked
//! frame; press A/X on a controller (or C) to recenter the seat there again.
//! Squeeze a grip at the yoke, throttle, mixture or flap lever to take it;
//! the triggers are the rudder pedals (both together brake), and the right
//! stick's y winds the trim.
// Without OpenXR, Display has only the desktop: its lets are irrefutable.
#![cfg_attr(not(xr), allow(irrefutable_let_patterns))]

#[cfg(xr)]
mod bench;
// Without OpenXR nothing takes the controls by a hand's pose.
#[cfg_attr(not(xr), allow(dead_code))]
mod hands;
#[cfg(xr)]
mod headset;
mod interface;
mod launch;
mod menu;
mod meter;
mod mouse;
mod online;
mod pace;
mod photo;
#[cfg_attr(target_arch = "wasm32", path = "socket_web.rs")]
mod socket;
mod telemetry;
#[cfg(target_arch = "wasm32")]
mod web;

use cheet_renderer::{
    wgpu, Sun, Adaptation, AssetInstance, LocalExposure, Camera, Composite, Fog, Frame, Grade, LensDistortion,
    LiftGammaGain, Light, Options, Overlay, Press, Renderer, RgbCurves, Sky, Spline, ToneMap, Vertex, Vignette,
};
use flight_audio::FlightAudio;
use flight_cockpit::geometry::{PLUNGER_TRAVEL, SEAT_EYES};
use flight_cockpit::people::{People, View};
use flight_cockpit::trample::Trample;
use flight_cockpit::{
    build_cockpit_mesh, AircraftModelSet, Propeller, DetentControl, Grab2Axis, Slide1D,
};
use flight_core::{terrain, weather, ControlInput, FlightSim, MagnetoSwitch, Person, Shown, Stride, Weather, FIXED_DT};
use glam::{Mat4, Quat, Vec3};
use launch::{argument, has_argument, Flight};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use web_time::Instant;
use telemetry::TelemetryRecorder;
use winit::application::ApplicationHandler;
#[cfg(not(target_arch = "wasm32"))]
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, CursorIcon, Window, WindowId};

/// A nav light's intensity: some forty candela, as a 172's position lights
/// shine, against the sunlight's hundred thousand lux.
const NAV_LIGHT_INTENSITY: f32 = 7.0e-4;

/// Horizontal field of view across the window's width.
const FOV_X: f32 = 100.0 * std::f32::consts::PI / 180.0;
/// The same over the menu, from further away.
const MENU_FOV_X: f32 = 55.0 * std::f32::consts::PI / 180.0;
/// The smallest window, which the menu still fits in.
#[cfg(not(target_arch = "wasm32"))]
const MIN_SIZE: LogicalSize<u32> = LogicalSize::new(900, 700);
/// The window as it opens, smaller in the same shape on a screen of which it
/// would take more than `ROOM` either way: its title and the system's bars
/// need some too.
#[cfg(not(target_arch = "wasm32"))]
const SIZE: LogicalSize<f64> = LogicalSize::new(1920.0, 1080.0);
#[cfg(not(target_arch = "wasm32"))]
const ROOM: f64 = 0.9;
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
/// The street lamps come on as the sun sinks to this height, a sine: three
/// degrees over the horizon.
const STREET_LIT: f32 = 0.05;
/// The panel's flood lights: tucked under the glare shield's lip, left and
/// right, a few centimetres in front of the instruments, in the cockpit frame
/// (eye at the origin). Their source is wide, so the panel is lit evenly
/// rather than hot under each. A lamp's: about a two-hundred-and-fiftieth of
/// the sunlight on the panel, which a day's sun drowns and a night's eye,
/// opened up, reads by.
const PANEL_FLOODS: [Vec3; 2] = [Vec3::new(-0.12, -0.125, -0.52), Vec3::new(0.14, -0.125, -0.52)];
const PANEL_FLOOD_INTENSITY: f32 = 2.0e-4;
/// The renderer's views F8 steps through, with their names on the HUD: the
/// lit image, the base colour, the diffuse light on a white surface, and the
/// probes' indirect light, and the light the GI's voxels hold.
const DEBUG_VIEWS: [(u32, &str); 6] = [(0, "LIT"), (1, "BASE COLOUR"), (7, "DIFFUSE LIGHT"), (8, "INDIRECT LIGHT"), (9, "REFLECTIONS"), (11, "GI VOXELS")];
/// Seconds between window-title telemetry updates.
const TITLE_INTERVAL: f32 = 0.2;
/// What `pace` keeps to unless --target-fps says otherwise.
const TARGET_FPS: f32 = 60.0;
const TITLE: &str = "Cessna 172 · flight-sim";
/// How long a frame goes on building the world while it loads. In a browser it
/// takes one step, as what the next one needs only comes between the frames.
const LOAD_BUDGET: std::time::Duration = std::time::Duration::from_millis(if cfg!(target_arch = "wasm32") { 0 } else { 50 });
/// How much the enlarged picture is sharpened unless --sharpness says
/// otherwise: more outlines every tree of a forest.
const SHARPNESS: f32 = 0.2;
/// Yoke deflection radius in metres for controller grabs.
const YOKE_RADIUS: f32 = 0.12;
/// Head yaw limit and pitch limit in radians (in-cockpit).
const HEAD_YAW_LIMIT: f32 = 2.7;
const HEAD_PITCH_LIMIT: f32 = 1.35;
/// Walk-around speed in metres per second (Shift for faster).
/// Headset near and far planes: nearer than the desktop's, since hands and
/// the yoke come close to the eyes.
#[cfg(xr)]
const XR_NEAR: f32 = 0.05;
#[cfg(xr)]
const XR_FAR: f32 = WORLD_FAR;
/// Far enough for the mountains on the horizon.
const WORLD_FAR: f32 = 20_000.0;
/// Controller stick travel ignored around centre.
const STICK_DEADZONE: f32 = 0.12;

/// Where frames go.
enum Display {
    Desktop {
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
    },
    #[cfg(xr)]
    Headset(headset::Headset),
    /// `--bench-xr`: two offscreen eye layers.
    #[cfg(xr)]
    Bench { eyes: wgpu::Texture },
}

/// What the program is at. Each is drawn once before it is worked on, so a
/// step that holds the window up says what it is.
enum Stage {
    Menu(menu::Menu),
    /// Fetches the place's imagery: how many tiles there are, of how many.
    Download { news: Receiver<News>, seen: [usize; 2] },
    /// Builds the world, a step a frame, while the window draws and answers.
    Build(flight_cockpit::world::WorldLoader),
    /// Puts the headset on.
    Headset,
    /// Asks the server for a seat, on a link once there is one.
    Join(Option<online::Link>),
    Fly,
}

/// How a download goes: how many tiles are there, of how many, and what it came to.
enum News {
    Progress([usize; 2]),
    Done(Result<(), String>),
}

/// What a window draws with: see [`fit_out`].
struct Screen {
    renderer: Renderer,
    models: AircraftModelSet,
    people: People,
    hud: cheet_hud::Hud,
    interface: interface::Interface,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
}

struct Opened {
    window: Arc<Window>,
    // Dropped before `display`, whose headset session owns the device's images.
    renderer: Renderer,
    models: AircraftModelSet,
    people: People,
    /// Terrain, scenery and the airfield.
    world: flight_cockpit::world::World,
    /// The readouts over the view on a screen; a headset has none.
    hud: Option<cheet_hud::Hud>,
    /// The menu's, on a screen.
    interface: Option<interface::Interface>,
    display: Display,
}

// Without OpenXR the headset's state is kept but never read.
#[cfg_attr(not(xr), allow(dead_code))]
struct App {
    stage: Stage,
    /// The flight chosen, or being chosen in the menu.
    flight: Flight,
    /// Whether the menu comes once the world is built, not the flight.
    ask: bool,
    /// Whether the world is built, which it stays for the run.
    built: bool,
    /// The menu's elements and what they do, and the pointer in logical pixels.
    page: menu::Page,
    pointer: [f64; 2],
    /// Whether Shift is down, and whether a key that makes shortcuts is.
    shift: bool,
    shortcut: bool,
    sim: FlightSim,
    /// The server flown with, when not alone.
    link: Option<online::Link>,
    /// Every other aircraft, as this frame draws it.
    others: Vec<Shown>,
    people: Vec<Person>,
    /// What presses the grass this frame, none too high up to see any.
    trample: Trample,
    presses: Option<Vec<Press>>,
    /// The propellers: its own aircraft's, then each of the others'.
    propellers: Vec<Propeller>,
    /// Where the pilot looks and walks, for the ticks to come.
    stride: Stride,
    /// Asked for since the last tick: to get in or out, and to start over.
    board: bool,
    start_over: bool,
    /// The seat the pilot was in last frame; `None` on foot.
    was_seat: Option<usize>,
    /// Draw to a headset rather than the window.
    xr: bool,
    /// Benchmark the headset's frame offscreen, then exit.
    bench: bool,
    /// `--shot <file>`: picture the aircraft from outside, then exit.
    shot: Option<String>,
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
    /// Whether --meter has it print.
    metered: bool,
    /// Picks the resolution in flight, where the GPU can be timed and
    /// --render-scale has not.
    pace: Option<pace::Pace>,
    /// How many timed frames it has seen.
    paced: u32,
    /// Which controls the headset's hands hold.
    cockpit_hands: hands::CockpitHands,
    /// F8: which of `DEBUG_VIEWS` the frame shows.
    debug_view: usize,
    /// The controllers' triggers (left, right), the rudder pedals, and the
    /// right stick's y past its deadzone, the trim wheel.
    pedals: [f32; 2],
    trim_wheel: f32,
    /// Whether the triggers moved the rudder last frame, so letting them go
    /// centres the rudder without fighting Q/E.
    stick_rudder: bool,
    /// The page's, until its window opens.
    #[cfg(target_arch = "wasm32")]
    screen: Option<Screen>,
    window: Option<Opened>,
    held: HashSet<KeyCode>,
    captured: bool,
    /// The control the mouse holds.
    grip: Option<mouse::Grip>,
    head_yaw: f32,
    head_pitch: f32,
    /// Photo mode's free camera, over whichever of those it was entered from.
    photo: Option<photo::Photo>,
    /// The time of day, exposure and gamma.
    world_settings: photo::World,
    /// The look as authored, which `world_settings` adjusts.
    base_options: Options,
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
    /// Frames since the title last changed, and the rate they made.
    title_frames: u32,
    fps: f32,
    accumulator: f32,
    error: Option<String>,
}

impl App {
    fn new(flight: Flight, ask: bool) -> Self {
        let now = Instant::now();
        // --look <yaw,pitch>: where the head turns to at the start, in degrees.
        let look: [f32; 2] = argument("--look").map_or([0.0; 2], |l| {
            let parts: Vec<f32> = l.split(',').map(|v| v.parse().expect("--look takes yaw,pitch in degrees")).collect();
            parts.try_into().expect("--look takes yaw,pitch in degrees")
        });
        // A clear day as an action camera takes it: rich greens, neutral
        // greys, and shadows that stay dark.
        let grade = Grade {
            vividness: 1.25,
            // A sunlit road comes out grey, its light being warm.
            lift_gamma_gain: LiftGammaGain { lift: [0.0; 3], gamma: [1.0; 3], gain: [0.98, 1.0, 1.0], factor: 1.0 },
            display: RgbCurves { combined: Spline::new(&[[0.0, 0.0], [0.25, 0.15], [0.6, 0.55], [0.85, 0.88], [1.0, 1.0]]), ..RgbCurves::default() },
            ..Grade::default()
        };
        let mut composite = Composite::default();
        // The share of reflected light the compositor adds to the albedo:
        // at its default half, it washes dark surfaces (forest, tyres,
        // shadowed paint) to the sky's grey.
        composite.specular = 0.12;
        composite.occlusion = 0.6;

        let options = Options {
            time: 0.0,
            // Late afternoon: a sun behind and right of the runway heading, low
            // enough to warm but high enough to light a valley floor,
            // whose light the renderer reddens through the air it crosses,
            // and haze that warms towards it and hides the far edge.
            sun: Sun {
                direction: Vec3::new(0.45, 0.36, 0.80).normalize().to_array(),
                intensity: 1.2,
            },
            // The sky's, which fills what the sun leaves in shade.
            ambient: [0.80, 0.90, 1.05],
            background: [0.52, 0.57, 0.62],
            // Fair-weather cumulus over the Inn valley: bases about 2,400 m above
            // the sea, just over the Nordkette's ridges, tops near 3,600 m.
            // Heights from the runway, as the world's are.
            sky: Some(Sky {
                // Deep blue, darker than the clouds, which stand out white.
                zenith: [0.24, 0.35, 0.76],
                clouds: 0.25,
                base: 1_800.0,
                top: 3_000.0,
                density: 0.03,
                ..Sky::default()
            }),
            fog: Fog {
                density: 0.00004,
                height_falloff: 0.0006,
                base_height: 0.0,
                scattering: 0.3,
                anisotropy: 0.7,
                // Its own colour; toward the sun it takes the sun's, which the
                // renderer reddens through the air the light crosses.
                color: [0.33, 0.40, 0.50],
                // The Earth's own air at sea level, which turns the far slopes
                // blue and their snow warm.
                air: [5.8e-6, 13.5e-6, 33.1e-6],
                air_falloff: 1.0 / 8_000.0,
            },
            // Past the cockpit, wide enough for a tree or a house to sit on its ground.
            ao_widest: 8.0,
            composite,
            bloom_strength: 0.25,
            // Nothing that darkens or blurs the edges: in a headset they are
            // the edges of sight, not of a picture.
            vignette: Vignette {
                factor: 0.0,
                ..Default::default()
            },
            exposure: 0.8,
            tone_map: ToneMap::Agx,
            // The eye opens up as the view darkens, from a look into the
            // footwell to the night, a dozen stops under the day, where the
            // panel's lamps light what it sees. The key sits under the shade
            // outside, so a day's view from the seat, half cabin and half sunlit
            // valley, keeps its exposure. Within a view,
            // the shaded cabin opens up some toward the sunlit valley through
            // its windows, as the eye does, but stays darker than sunlight.
            adaptation: Adaptation { key: -5.5, strength: 0.8, widest: 10.0 },
            local_exposure: LocalExposure { strength: 0.85, widest: 3.6 },

            grade,

            lens_distortion: LensDistortion {
                distortion: 0.0,
                dispersion: 0.0,
            },
            chromatic_aberration: 0.0,
            shadow_bias: 0.004,
            shadow_normal_bias: 0.004,
            // The 3x3 filter's tap spacing in shadow texels: under 1 the taps
            // share a texel and its stairs show on the cockpit's close faces.
            shadow_softness: 1.25,
            ..Default::default()
        };
        let sim = parked(flight.running);
        let initial_mixture = sim.controls.mixture;
        Self {
            stage: Stage::Fly,
            ask,
            built: false,
            page: menu::Page::default(),
            pointer: [0.0; 2],
            shift: false,
            shortcut: false,
            sim,
            link: None,
            others: Vec::new(),
            people: Vec::new(),
            trample: Trample::default(),
            presses: None,
            propellers: vec![Propeller::default()],
            stride: Stride::default(),
            board: false,
            start_over: false,
            was_seat: Some(0),
            xr: !ask && flight.headset,
            bench: has_argument("--bench-xr"),
            shot: argument("--shot"),
            seat: None,
            recenter_held: false,
            xr_focused: false,
            foveated: false,
            meter: meter::Meter::default(),
            metered: has_argument("--meter"),
            pace: None,
            paced: 0,
            cockpit_hands: hands::CockpitHands::default(),
            // --view <n>: start on the renderer's view n, one of DEBUG_VIEWS.
            debug_view: argument("--view").map_or(0, |n| {
                let n: u32 = n.parse().expect("--view takes a view's number");
                DEBUG_VIEWS.iter().position(|v| v.0 == n).expect("--view takes one of DEBUG_VIEWS")
            }),
            pedals: [0.0; 2],
            trim_wheel: 0.0,
            stick_rudder: false,
            #[cfg(target_arch = "wasm32")]
            screen: None,
            window: None,
            held: HashSet::new(),
            captured: false,
            grip: None,
            head_yaw: look[0].to_radians(),
            head_pitch: look[1].to_radians(),
            photo: None,
            world_settings: photo::World { hour: flight.hour, ..photo::World::default() },
            flight,
            base_options: options,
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
                if has_argument("--record") {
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
            title_frames: 0,
            fps: 0.0,
            accumulator: 0.0,
            error: None,
        }
    }

    /// The window's size and place on a desktop.
    #[cfg(not(target_arch = "wasm32"))]
    fn attributes(&self, event_loop: &ActiveEventLoop) -> Result<winit::window::WindowAttributes, String> {
        let size = if self.xr {
            LogicalSize::new(960.0, 120.0)
        } else {
            let monitor = event_loop.primary_monitor().ok_or("There is no screen to open a window on")?;
            let screen = monitor.size().to_logical::<f64>(monitor.scale_factor());
            let share = (ROOM * screen.width / SIZE.width).min(ROOM * screen.height / SIZE.height).min(1.0);
            LogicalSize::new(SIZE.width * share, SIZE.height * share)
        };
        let attributes = Window::default_attributes()
            .with_title(TITLE)
            .with_inner_size(size);
        let attributes = if self.xr { attributes } else { attributes.with_min_inner_size(MIN_SIZE) };
        Ok(attributes.with_visible(!self.bench && self.shot.is_none()))
    }

    fn open(&mut self, event_loop: &ActiveEventLoop) -> Result<Opened, String> {
        // A browser's canvas is as large as the page makes it.
        #[cfg(target_arch = "wasm32")]
        let attributes = winit::platform::web::WindowAttributesExtWebSys::with_canvas(Window::default_attributes().with_title(TITLE), Some(web::canvas()));
        #[cfg(not(target_arch = "wasm32"))]
        let attributes = self.attributes(event_loop)?;
        let window = Arc::new(event_loop.create_window(attributes).map_err(|e| e.to_string())?);
        #[cfg(xr)]
        if self.bench || self.shot.is_some() {
            return Self::open_bench(window, self.sim.state.position);
        }
        #[cfg(xr)]
        if self.xr {
            return Self::open_headset(window, self.sim.state.position);
        }
        if self.xr || self.bench || self.shot.is_some() {
            return Err("This build has no OpenXR (not on Apple platforms or the web)".into());
        }
        // A browser's was fitted out before, as it can be waited for there.
        #[cfg(target_arch = "wasm32")]
        let screen = self.screen.take().ok_or("The page has no screen fitted out")?;
        #[cfg(not(target_arch = "wasm32"))]
        let screen = {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                flags: wgpu::InstanceFlags::default() - wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL,
                ..wgpu::InstanceDescriptor::new_without_display_handle_from_env()
            });
            let surface = instance.create_surface(window.clone()).map_err(|e| e.to_string())?;
            pollster::block_on(fit_out(&instance, surface, window.inner_size().into(), window.scale_factor(), async |_| ()))?
        };
        let Screen { renderer, models, people, hud, interface, surface, config } = screen;
        if renderer.timing.is_some() && argument("--render-scale").is_none() {
            let frames = argument("--target-fps").map_or(Ok(TARGET_FPS), |frames| frames.parse().map_err(|_| "--target-fps takes a number"))?;
            self.pace = Some(pace::Pace::new(frames, render_scale(window.scale_factor())));
        }
        Ok(Opened {
            window,
            renderer,
            models,
            people,
            // The window opens at once: `step` builds the world.
            world: flight_cockpit::world::World::empty(),
            hud: Some(hud),
            interface: Some(interface),
            display: Display::Desktop { surface, config },
        })
    }

    fn capture(&mut self, captured: bool) -> Result<(), String> {
        let window = &self
            .window
            .as_ref()
            .ok_or("No window to capture the mouse in")?
            .window;
        if captured {
            window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
                .map_err(|e| format!("The mouse cannot be captured: {e}"))?;
        } else {
            window
                .set_cursor_grab(CursorGrabMode::None)
                .map_err(|e| e.to_string())?;
        }
        window.set_cursor_visible(!captured);
        self.captured = captured;
        self.held.clear();
        self.let_go();
        self.refresh_hud();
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

        let look = Quat::from_rotation_y(self.head_yaw) * Quat::from_rotation_x(self.head_pitch) * Vec3::NEG_Z;
        let fast = down(&[KeyCode::ShiftLeft, KeyCode::ShiftRight]);
        let slow = down(&[KeyCode::ControlLeft, KeyCode::ControlRight]);
        if let Some(photo) = self.photo.as_mut() {
            photo.fly(
                dt,
                look,
                axis(&[KeyCode::KeyS, KeyCode::ArrowDown], &[KeyCode::KeyW, KeyCode::ArrowUp]),
                axis(&[KeyCode::KeyA, KeyCode::ArrowLeft], &[KeyCode::KeyD, KeyCode::ArrowRight]),
                axis(&[KeyCode::KeyQ], &[KeyCode::KeyE]),
                fast,
                slow,
            );
            self.stride = Stride { yaw: self.stride.yaw, pitch: self.stride.pitch, ..Stride::default() };
            return;
        }
        if self.sim.on_foot() {
            self.stride = Stride {
                forward: axis(&[KeyCode::KeyS, KeyCode::ArrowDown], &[KeyCode::KeyW, KeyCode::ArrowUp]),
                strafe: axis(&[KeyCode::KeyA, KeyCode::ArrowLeft], &[KeyCode::KeyD, KeyCode::ArrowRight]),
                yaw: self.head_yaw,
                pitch: self.head_pitch,
                jump: down(&[KeyCode::Space]),
                // The engine runs by default; Shift walks, Ctrl crouches.
                walk: fast,
                crouch: slow,
                ..Stride::default()
            };
            return;
        }
        self.stride = Stride { yaw: self.heading_yaw() + self.head_yaw, pitch: self.head_pitch, ..Stride::default() };
        // The co-pilot's controls move as the pilot's do.
        if !self.sim.flying() {
            return;
        }
        let pitch = axis(
            &[KeyCode::KeyW, KeyCode::ArrowUp],
            &[KeyCode::KeyS, KeyCode::ArrowDown],
        );
        let roll = axis(
            &[KeyCode::KeyA, KeyCode::ArrowLeft],
            &[KeyCode::KeyD, KeyCode::ArrowRight],
        );
        let yaw = axis(&[KeyCode::KeyQ], &[KeyCode::KeyE]);
        let throttle = axis(
            &[KeyCode::KeyF, KeyCode::Minus],
            &[KeyCode::KeyR, KeyCode::Equal],
        );
        let trim_input = axis(&[KeyCode::KeyT], &[KeyCode::KeyG]);
        let mixture_input = axis(&[KeyCode::KeyN], &[KeyCode::KeyM]);

        if roll != 0.0 {
            self.yoke_roll = (self.yoke_roll + roll * YOKE_RATE * dt).clamp(-1.0, 1.0);
        } else if !self.grip.is_some_and(|grip| grip.handle == hands::Handle::Yoke) {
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
        let [left, right] = self.pedals;
        let brake = if down(&[KeyCode::KeyB]) {
            1.0
        } else {
            left.min(right)
        };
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
        let trim_input = if self.trim_wheel != 0.0 {
            -self.trim_wheel
        } else {
            trim_input
        };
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

    /// Advances the simulation in the engine's fixed ticks from the
    /// accumulator: alone as its authority, online ahead of the server's.
    fn advance(&mut self, dt: f32) -> Result<(), String> {
        if let Some(link) = &mut self.link {
            link.receive(&mut self.sim)?;
        }
        self.accumulator += dt;
        while self.accumulator >= FIXED_DT {
            self.accumulator -= FIXED_DT;
            let input = self.sim.input(Stride {
                board: std::mem::take(&mut self.board),
                reset: std::mem::take(&mut self.start_over),
                ..self.stride
            });
            match &mut self.link {
                Some(link) => {
                    self.sim.predict(input);
                    link.send(input)?;
                }
                None => self.sim.tick(input),
            }
        }
        let share = self.accumulator / FIXED_DT;
        self.sim.observe(share);
        self.others = self.sim.others(share);
        self.people = self.sim.people(share);
        let states = std::iter::once(&self.sim.state).chain(self.others.iter().map(|other| &other.state));
        self.propellers = states.map(|state| Propeller::new(state.blade, state.rpm, dt)).collect();
        self.change_seat();
        Ok(())
    }

    /// Keeps looking the same way out of the seat, now in the world, and
    /// ahead once back in one; the pilot's controls are taken as they are set.
    fn change_seat(&mut self) {
        if self.sim.seat == self.was_seat {
            return;
        }
        self.was_seat = self.sim.seat;
        let on_foot = self.sim.on_foot();
        self.held.clear();
        self.let_go();
        if self.sim.flying() {
            self.take_controls();
        }
        // The free camera looks where it did.
        if self.photo.is_none() {
            (self.head_yaw, self.head_pitch) = if on_foot { (self.heading_yaw() + self.head_yaw, self.head_pitch) } else { (0.0, 0.0) };
        }
        self.refresh_hud();
    }

    /// Puts the levers where the aircraft's controls are, held by no one.
    fn take_controls(&mut self) {
        let controls = self.sim.controls;
        (self.yoke_roll, self.yoke_pitch) = (controls.roll, controls.pitch);
        let yoke = [controls.roll, controls.pitch];
        self.yoke = Grab2Axis { value: yoke, target: yoke, ..Grab2Axis::new(YOKE_RADIUS) };
        self.throttle = Slide1D { value: controls.throttle, target: controls.throttle, ..Slide1D::new(PLUNGER_TRAVEL) };
        self.brakes = Slide1D::new(1.0);
        self.flaps = hands::flap_lever();
        self.flaps.set(controls.flaps);
        self.cockpit_hands = hands::CockpitHands::default();
        (self.rudder, self.trim, self.mixture) = (controls.yaw, controls.trim, controls.mixture);
    }

    /// Takes a seat on the server, once the world is there to see.
    #[cfg(xr)]
    fn join_online(&mut self) -> Result<(), String> {
        let (link, sim) = online::Link::join(&self.flight.server, &self.flight.room, &self.flight.name)?;
        (self.link, self.sim) = (Some(link), sim);
        self.last = Instant::now();
        Ok(())
    }

    /// Back on the stand and alone, as the flight chosen starts.
    fn park(&mut self) {
        (self.link, self.photo) = (None, None);
        self.sim = parked(self.flight.running);
        self.others.clear();
        self.people.clear();
        self.propellers.truncate(1);
        self.weather_preset = 0;
        self.was_seat = self.sim.seat;
        self.was_on_ground = true;
        self.accumulator = 0.0;
        self.take_controls();
    }

    /// Opens the menu, saying what kept the last flight from going on.
    fn open_menu(&mut self, error: Option<String>) -> Result<(), String> {
        self.capture(false)?;
        self.park();
        self.stage = Stage::Menu(menu::Menu { places: launch::places()?, flight: self.flight.clone(), open: terrain::place().name.clone(), error, focus: None, hovered: None });
        Ok(())
    }

    /// Makes `flight` ready.
    fn begin(&mut self, flight: Flight) -> Result<(), String> {
        self.world_settings.hour = flight.hour;
        self.flight = flight;
        self.park();
        self.stage = if self.built {
            self.boarding()
        } else {
            let dir = place_dir(&self.flight.place);
            let (send, news) = mpsc::channel();
            download(dir, send);
            Stage::Download { news, seen: [0; 2] }
        };
        Ok(())
    }

    /// What follows once the world is there.
    fn boarding(&self) -> Stage {
        if self.flight.headset {
            Stage::Headset
        } else if self.flight.together {
            Stage::Join(None)
        } else {
            Stage::Fly
        }
    }

    /// Hands the window over to the flight.
    fn take_off(&mut self) -> Result<(), String> {
        self.stage = Stage::Fly;
        self.last = Instant::now();
        self.window.as_ref().ok_or("No window to fly in")?.window.set_cursor(CursorIcon::Default);
        self.refresh_hud();
        // --photo <metres>: photo mode from the start, that high over the
        // aircraft, looking as --look turns it.
        if let Some(up) = argument("--photo") {
            let up: f32 = up.parse().map_err(|_| "--photo takes a height in metres")?;
            self.photo = Some(photo::Photo::at(self.sim.state.position + Vec3::Y * up));
        }
        Ok(())
    }

    /// Goes on with whatever stands between the menu and the flight.
    fn step(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        match &mut self.stage {
            Stage::Menu(_) | Stage::Fly => return Ok(()),
            Stage::Download { news, seen } => {
                let downloaded = loop {
                    match news.try_recv() {
                        Ok(News::Progress(progress)) => *seen = progress,
                        Ok(News::Done(downloaded)) => break downloaded,
                        Err(TryRecvError::Empty) => return Ok(()),
                        Err(TryRecvError::Disconnected) => return Err("The download stopped".into()),
                    }
                };
                if let Err(error) = downloaded {
                    return self.open_menu(Some(error));
                }
                self.stage = Stage::Build(flight_cockpit::world::WorldLoader::new(self.sim.state.position, flight_cockpit::ENOUGH)?);
            }
            Stage::Headset => return self.put_on_headset(event_loop),
            Stage::Build(loader) => {
                let opened = self.window.as_mut().ok_or("No window to build the world in")?;
                let start = Instant::now();
                loop {
                    if let Some(world) = loader.step(&mut opened.renderer)? {
                        opened.world = world;
                        self.built = true;
                        if self.ask {
                            return self.open_menu(None);
                        }
                        self.stage = self.boarding();
                        break;
                    }
                    if start.elapsed() >= LOAD_BUDGET {
                        break;
                    }
                }
            }
            Stage::Join(waiting) => {
                let joined = match waiting {
                    Some(link) => link.welcome(),
                    None => online::Link::open(&self.flight.server, &self.flight.room, &self.flight.name).map(|link| {
                        *waiting = Some(link);
                        None
                    }),
                };
                match joined {
                    Err(error) => return self.open_menu(Some(error)),
                    Ok(None) => return Ok(()),
                    Ok(Some(sim)) => (self.link, self.sim) = (waiting.take(), sim),
                }
                self.stage = Stage::Fly;
            }
        }
        if matches!(self.stage, Stage::Fly) {
            return self.take_off();
        }
        Ok(())
    }

    /// Goes on in the headset, whose session brings its own renderer. Without
    /// one to put on, the menu says so.
    #[cfg(xr)]
    fn put_on_headset(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        let window = self.window.as_ref().ok_or("No window to leave")?.window.clone();
        match Self::open_headset(window, self.sim.state.position) {
            Ok(opened) => self.window = Some(opened),
            Err(error) => return self.open_menu(Some(error)),
        }
        self.xr = true;
        if self.flight.together {
            self.join_online()?;
        }
        // The compositor paces the frames, from `about_to_wait`.
        event_loop.set_control_flow(ControlFlow::Poll);
        self.take_off()
    }

    #[cfg(not(xr))]
    fn put_on_headset(&mut self, _: &ActiveEventLoop) -> Result<(), String> {
        Err("This build has no OpenXR (not on Apple platforms or the web)".into())
    }

    /// Sizes the surface to the window, in the screen's own pixels.
    fn fit(&mut self) -> Result<(), String> {
        let opened = self.window.as_mut().ok_or("No window to fit")?;
        let Display::Desktop { surface, config } = &mut opened.display else {
            return Ok(());
        };
        let size = opened.window.inner_size();
        (config.width, config.height) = (size.width.max(1), size.height.max(1));
        surface.configure(opened.renderer.device(), config);
        opened.renderer.set_render_scale(self.pace.as_ref().map_or_else(|| render_scale(opened.window.scale_factor()), pace::Pace::scale))?;
        opened.renderer.resize(config.width, config.height)
    }

    /// The page over the scene; none in flight.
    fn lay_out(&self, size: [f64; 2]) -> Option<menu::Page> {
        let place = &self.flight.place;
        let mut share = None;
        let status = match &self.stage {
            Stage::Menu(menu) => return Some(menu.page(size)),
            Stage::Fly => return None,
            Stage::Download { seen: [_, 0], .. } => "Looking for aerial imagery".into(),
            Stage::Download { seen: [done, all], .. } => {
                share = Some(*done as f64 / *all as f64);
                format!("Aerial imagery from basemap.at: {done} of {all}. This is only needed once.")
            }
            Stage::Headset => "Opening the headset".into(),
            Stage::Build(loader) => {
                share = loader.share();
                loader.status()
            }
            Stage::Join(_) => format!("Joining the room {}", self.flight.room),
        };
        // Folders are in lower case.
        let title: String = place.chars().take(1).flat_map(char::to_uppercase).chain(place.chars().skip(1)).collect();
        Some(menu::waiting(size, &title, &status, share))
    }

    /// What the pointer is on.
    fn pointed(&self) -> Option<menu::Action> {
        let interface = self.window.as_ref()?.interface.as_ref()?;
        self.page.action(interface.hit(self.pointer)?)
    }

    /// Does what the menu was asked for and cannot do itself.
    fn answer(&mut self, event_loop: &ActiveEventLoop, asked: Option<menu::Action>) -> Result<(), String> {
        let Stage::Menu(menu) = &self.stage else {
            return Ok(());
        };
        match asked {
            Some(menu::Action::Fly) => {
                let flight = menu.flight.clone();
                if let Err(error) = flight.save() {
                    self.flight = flight;
                    return self.open_menu(Some(error));
                }
                if flight.place != menu.open {
                    self.flight = flight;
                    return self.open_menu(Some("Restart the game to fly there.".into()));
                }
                self.ask = false;
                self.begin(flight)
            }
            Some(menu::Action::Quit) => {
                event_loop.exit();
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Low beside the parked aircraft and drifting around its nose, which
    /// leaves the left of the picture to the menu: the eye, and the way it looks.
    fn beside(&self) -> (Vec3, Vec3) {
        let around = 0.75 + 0.18 * (self.options.time * 0.07).sin();
        let eye = Vec3::new(-around.sin() * 13.0, -0.4, -around.cos() * 13.0);
        let ahead = (Vec3::new(0.23, 0.3, 0.5) - eye).normalize();
        let right = ahead.cross(Vec3::Y).normalize();
        let turned = self.sim.state.orientation;
        (turned * eye, turned * (ahead * 13.0 - right * 2.6).normalize())
    }

    /// Adds what is `local` to the cockpit to this frame, turned with the
    /// aircraft.
    #[cfg(xr)]
    fn add_to_cockpit(&mut self, local: Vec<Vertex>) {
        let rotation = self.sim.state.orientation;
        self.dynamic_verts.extend(local.into_iter().map(|vertex| Vertex {
            position: (rotation * Vec3::from_array(vertex.position)).to_array(),
            normal: (rotation * Vec3::from_array(vertex.normal)).to_array(),
            ..vertex
        }));
    }

    fn flip_master(&mut self) {
        self.sim.controls.master_switch = !self.sim.controls.master_switch;
        self.audio.trigger_switch_click();
        self.refresh_hud();
    }

    fn turn_key(&mut self, magnetos: MagnetoSwitch) {
        self.sim.controls.magnetos = magnetos;
        self.sim.controls.ignition = magnetos != MagnetoSwitch::Off;
        self.audio.trigger_switch_click();
        self.refresh_hud();
    }

    /// Rebuilds the world and cockpit meshes for this frame. The world is
    /// authored in absolute coordinates and shifted by the aircraft position;
    /// the cockpit is local to the pilot eye and only rotated, since the eye
    /// is the floating origin.
    fn build_meshes(&mut self, elapsed: f32) {
        self.dynamic_verts.clear();
        self.cockpit_verts.clear();
        let state = self.sim.state;
        build_cockpit_mesh(
            &self.sim.controls,
            &self.sim.instruments,
            elapsed,
            state.rpm,
            &mut self.cockpit_verts,
        );
        let rotation = state.orientation;
        self.dynamic_verts
            .extend(self.cockpit_verts.iter().map(|vertex| Vertex {
                position: (rotation * Vec3::from_array(vertex.position)).to_array(),
                normal: (rotation * Vec3::from_array(vertex.normal)).to_array(),
                color: vertex.color,
                material: vertex.material,
            }));
    }

    /// The HUD over the view: the frame rate, the view and the clock, the
    /// world settings, and the cockpit's readouts. Laid out again as often as
    /// the readouts change, and whenever the window does.
    fn refresh_hud(&mut self) {
        let dot = self.pointing();
        let Some(opened) = self.window.as_mut() else {
            return;
        };
        let Some(hud) = opened.hud.as_mut() else {
            return;
        };
        let Display::Desktop { config, .. } = &opened.display else {
            return;
        };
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
        let view = match (&self.photo, self.sim.seat) {
            (Some(photo), _) if photo.running || self.link.is_some() => "PHOTO (running)",
            (Some(_), _) => "PHOTO (paused)",
            (None, None) => "ON FOOT",
            (None, Some(0)) => "SEAT",
            (None, Some(_)) => "CO-PILOT",
        };
        let settings = &self.world_settings;
        let pilots = self.link.is_some().then(|| {
            let names: Vec<&str> = self.sim.game.state.players.values().map(|p| p.name.as_str()).collect();
            format!("ONLINE {} · {}", names.len(), names.join(", "))
        });
        let [width, height] = opened.renderer.scene_size();
        let model = cheet_hud::Model {
            metrics: Some(format!("{width}×{height} · {:.0} fps · {:.1} ms", self.fps, 1000.0 / self.fps.max(0.001))),
            mode: String::new(),
            timer: String::new(),
            feed: Vec::new(),
            scoreboard: None,
            score_title: String::new(),
            player: None,
            radar: false,
            hints: Vec::new(),
            radial: None,
            objective: Some(cheet_hud::Objective {
                lines: pilots.into_iter().chain([
                    format!("{view} · {} · {}", DEBUG_VIEWS[self.debug_view].1, settings.clock()),
                    format!(
                        "IAS {:.0} kt · ALT {:.0} ft · VSI {:+.0}",
                        instruments.airspeed_kts, instruments.altitude_ft, instruments.vsi_fpm
                    ),
                    format!(
                        "{:.0} RPM · THR {:.0}% · MIX {:.0}% · FLAP {:.0}°",
                        instruments.rpm,
                        controls.throttle * 100.0,
                        controls.mixture * 100.0,
                        self.sim.state.flap_deg
                    ),
                    format!("MSTR {mstr} · MAG {mag} · {wx} · {ground}{rec}"),
                    format!("EV {:+.2} · Gamma {:.2}", settings.exposure, settings.gamma),
                ]).collect(),
            }),
            banner: None,
            theme: None,
            gauge: None,
            meter: None,
            dot,
        };
        hud.update(&model, config.width, config.height, opened.window.scale_factor() as f32);
        if let Err(error) = opened.renderer.upload_hud(&hud.drawing()) {
            eprintln!("HUD: {error}");
        }
    }

    /// In a seat, the pilot's or the co-pilot's, looking from it.
    fn in_cockpit(&self) -> bool {
        !self.sim.on_foot() && self.photo.is_none()
    }

    /// The eye, from the pilot's in the aircraft (the floating origin).
    fn view_offset(&self) -> Vec3 {
        let eye = match (&self.photo, self.sim.eye) {
            (Some(photo), _) => photo.position,
            (None, Some(eye)) => eye,
            (None, None) => {
                let seat = self.sim.seat.expect("off their feet, a pilot is seated");
                return self.sim.state.orientation * SEAT_EYES[seat];
            }
        };
        eye - self.sim.state.position
    }

    /// The way the aircraft's nose points, as a view yaw.
    fn heading_yaw(&self) -> f32 {
        let nose = self.sim.state.orientation * Vec3::NEG_Z;
        (-nose.x).atan2(-nose.z)
    }

    /// Into photo mode from wherever the eye is, or back to it.
    fn toggle_photo(&mut self) {
        self.let_go();
        if self.photo.take().is_some() {
            if self.in_cockpit() {
                self.head_yaw = 0.0;
                self.head_pitch = 0.0;
            }
        } else {
            if self.in_cockpit() {
                self.head_yaw += self.heading_yaw();
            }
            let eye = self.sim.state.position + self.view_offset();
            self.photo = Some(photo::Photo::at(eye));
        }
        self.held.clear();
        self.refresh_hud();
    }

    fn reset(&mut self) {
        self.let_go();
        // Back to how the game started: cold and dark, or running. Online the
        // server puts the aircraft back on its stand, always cold.
        if self.link.is_some() {
            self.start_over = true;
            self.sim.controls = ControlInput { magnetos: MagnetoSwitch::Off, ..ControlInput::default() };
        } else {
            let weather = self.sim.weather;
            self.sim = parked(self.flight.running);
            self.sim.weather = weather;
        }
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
    fn update(&mut self) -> Result<(), String> {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().min(MAX_FRAME_DT);
        self.last = now;
        let elapsed = (now - self.started).as_secs_f32();

        if matches!(self.stage, Stage::Fly) {
            self.update_controls(dt);
            // Photo mode holds the moment unless it is told to run; the others
            // online fly on whatever one pilot looks at.
            if self.link.is_some() || self.photo.as_ref().map_or(true, |photo| photo.running) {
                if let Err(error) = self.advance(dt) {
                    // A headset has no menu to say it in.
                    if self.xr {
                        return Err(error);
                    }
                    self.open_menu(Some(error))?;
                }
            }
        }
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
        }
        self.instances.clear();
        let eye = self.sim.state.position + self.view_offset();
        if let Some(opened) = self.window.as_mut() {
            opened.world.stream(&mut opened.renderer, eye, dt)?;
        }
        self.presses = Trample::grows(eye).then(|| self.trample.presses(&self.sim, self.accumulator / FIXED_DT, eye, self.sim.state.position));
        if let Some(opened) = self.window.as_ref() {
            let own = Shown { state: self.sim.state, controls: self.sim.controls, instruments: self.sim.instruments };
            for (shown, propeller) in std::iter::once(&own).chain(&self.others).zip(&self.propellers) {
                opened.models.build_instances(shown.state.position - own.state.position, shown, elapsed, *propeller, &mut self.instances);
            }
            let sways = self.sim.sways(self.accumulator / FIXED_DT);
            opened.world.instances(self.sim.state.position, eye, &sways, elapsed, self.street_lit(), &mut self.instances);
        }
        let view = match (&self.photo, self.sim.on_foot()) {
            (Some(_), _) => View::Outside,
            // The engine's yaw turns the other way.
            (None, true) => View::Foot { yaw: -self.head_yaw },
            (None, false) => View::Seat,
        };
        if let Some(opened) = self.window.as_mut() {
            opened.people.draw(&mut opened.renderer, &self.people, self.sim.id, view, self.sim.state.position, elapsed, self.accumulator / FIXED_DT)?;
        }

        self.options.time = elapsed;
        self.options.view = DEBUG_VIEWS[self.debug_view].0;
        // The indirect light's grid is the airframe's: it turns with it.
        self.options.indirect_frame = Mat4::from_quat(self.sim.state.orientation).to_cols_array();
        self.world_settings.apply(&self.base_options, &mut self.options);
        // The world is drawn around the aircraft: the shadow pages stay put
        // in the world as it moves.
        self.options.origin = self.sim.state.position.as_dvec3().to_array();
        self.title_frames += 1;
        let since = (now - self.last_title).as_secs_f32();
        if since >= TITLE_INTERVAL {
            self.fps = self.title_frames as f32 / since;
            self.title_frames = 0;
            self.refresh_hud();
            self.last_title = now;
        }
        Ok(())
    }

    fn street_lit(&self) -> bool {
        self.world_settings.sun().y < STREET_LIT
    }

    /// The street lamps near the eye, once it gets dark, and the cabin's
    /// lights, which turn with the aircraft: the dome light, off,
    /// as by day the sun and sky light the cabin; and the panel's flood
    /// lights under the glare shield, lit while the master switch is on, as a
    /// 172S's are. They stand still on the airframe, whose indirect light
    /// they light: its probes settle around them. By day the lamps are left
    /// out: the sun drowns them, and their shadows would cost what no one sees.
    fn lights(&self) -> Vec<Light> {
        let lamps = self.sim.controls.master_switch && self.world_settings.sun().y < 0.0;
        let orientation = self.sim.state.orientation;
        let flood = |at: Vec3| Light {
            position: (orientation * at).to_array(),
            color: [1.0, 0.93, 0.82],
            intensity: if lamps { PANEL_FLOOD_INTENSITY } else { 0.0 },
            radius: 1.2,
            source_radius: 0.15,
            shadow_clearance: 0.02,
            bounce: false,
        };
        [
            Light {
                position: (orientation * Vec3::new(0.0, 0.22, 0.15)).to_array(),
                color: [1.0, 0.98, 0.94],
                intensity: 0.0,
                radius: 3.0,
                source_radius: 0.2,
                shadow_clearance: 0.15,
                bounce: true,
            },
            flood(PANEL_FLOODS[0]),
            flood(PANEL_FLOODS[1]),
        ]
        .into_iter()
        .chain(self.window.iter().flat_map(|opened| opened.models.lamps()).map(|(at, color)| Light {
            position: (orientation * at).to_array(),
            color,
            intensity: if lamps { NAV_LIGHT_INTENSITY } else { 0.0 },
            radius: 10.0,
            source_radius: 0.03,
            // Past the lens, which holds the lamp.
            shadow_clearance: 0.06,
            bounce: false,
        }))
        .chain(self.window.iter().filter(|_| self.street_lit()).flat_map(|opened| {
            let aircraft = self.sim.state.position;
            opened.world.lights(aircraft, aircraft + self.view_offset())
        }))
        .collect()
    }

    fn draw_desktop(&mut self) -> Result<(), String> {
        #[cfg(target_arch = "wasm32")]
        if web::released() && self.captured {
            self.capture(false)?;
        }
        let before = self.last;
        self.update()?;
        let dt = (self.last - before).as_secs_f32();
        let flying = matches!(self.stage, Stage::Fly);
        let marked = if flying { self.marked_control() } else { None };
        let held = self.grip.is_some();
        let lights = self.lights();
        let (seated, offset, beside) = (self.in_cockpit(), self.view_offset(), self.beside());
        let (physical, factor) = {
            let window = &self.window.as_ref().ok_or("No window to draw in")?.window;
            (window.inner_size(), window.scale_factor())
        };
        let size = [f64::from(physical.width) / factor, f64::from(physical.height) / factor];
        let page = self.lay_out(size);
        let opened = self.window.as_mut().ok_or("No window to draw in")?;
        let Display::Desktop { surface, config } = &mut opened.display else {
            return Ok(());
        };
        use wgpu::CurrentSurfaceTexture::*;
        let asked = Instant::now();
        let acquired = surface.get_current_texture();
        let waited = asked.elapsed();
        let output = match acquired {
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
        let fov_x = if flying { FOV_X } else { MENU_FOV_X };
        let fov_y = 2.0 * ((fov_x * 0.5).tan() / aspect).atan();
        let (eye, forward, up) = if !flying {
            (beside.0, beside.1, Vec3::Y)
        } else if seated {
            let head_rotation =
                Quat::from_rotation_y(self.head_yaw) * Quat::from_rotation_x(self.head_pitch);
            let cam_rotation = self.sim.state.orientation * head_rotation;
            (
                offset,
                cam_rotation * Vec3::NEG_Z,
                cam_rotation * Vec3::Y,
            )
        } else {
            let head_rotation =
                Quat::from_rotation_y(self.head_yaw) * Quat::from_rotation_x(self.head_pitch);
            (offset, head_rotation * Vec3::NEG_Z, Vec3::Y)
        };
        let camera = Camera {
            view_projection: (Mat4::perspective_rh(fov_y, aspect, 0.12, WORLD_FAR)
                * Mat4::look_to_rh(eye, forward, up))
            .to_cols_array(),
            eye: eye.to_array(),
            model: Mat4::IDENTITY.to_cols_array(),
            to_world: Mat4::IDENTITY.to_cols_array(),
            forward: forward.to_array(),
            fov_y,
        };

        // Drawn over the finished picture, not lit in it: as bright in a dark
        // cabin as against the sun.
        let page = page.or_else(|| {
            let (at, radius) = marked?;
            let clip = Mat4::from_cols_array(&camera.view_projection) * at.extend(1.0);
            let place = [(1.0 + clip.x / clip.w) * 0.5, (1.0 - clip.y / clip.w) * 0.5];
            let radius = f64::from(radius / clip.w / (fov_y * 0.5).tan()) * size[1] * 0.5;
            Some(menu::ring(size, [f64::from(place[0]) * size[0], f64::from(place[1]) * size[1]], radius, held))
        });

        opened.renderer.set_local_lights(&lights)?;

        let view = output.texture.create_view(&Default::default());
        let cpu = self.last.elapsed();
        let stats = opened.renderer.render(
            &view,
            &Frame {
                camera,
                instances: &self.instances,
                options: self.options,
                dynamic: &self.dynamic_verts,
                // The HUD, over the whole screen.
                overlay: (opened.hud.is_some() && flying).then_some(Overlay {
                    world_space: false,
                    radar: &[],
                    panel: [[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]],
                }),
                grass: self.presses.as_deref(),
                ..Default::default()
            },
        )?;
        if let Some(page) = page {
            let interface = opened.interface.as_mut().ok_or("A screen has an interface")?;
            let (device, queue) = (opened.renderer.device(), opened.renderer.queue());
            interface.show(device, queue, page.document.clone(), factor as f32, flying);
            interface.paint(device, queue, &view, [config.width, config.height], dt);
            self.page = page;
        }
        opened.renderer.queue().present(output);
        #[cfg(target_arch = "wasm32")]
        web::reveal();
        if self.metered {
            self.meter.frame(cpu, stats, &opened.renderer, false);
        }
        if let (Some(pace), Some(timing), true) = (&mut self.pace, &opened.renderer.timing, flying) {
            let (timed, took) = (timing.completed(), timing.span());
            if timed != self.paced && pace.frame(took, dt * 1000.0, (self.last.elapsed() - waited).as_secs_f32() * 1000.0) {
                opened.renderer.set_render_scale(pace.scale())?;
            }
            self.paced = timed;
        }
        opened.window.request_redraw();
        Ok(())
    }

    fn handle(&mut self, event_loop: &ActiveEventLoop, event: WindowEvent) -> Result<(), String> {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) => {
                self.fit()?;
                self.refresh_hud();
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                let keys = modifiers.state();
                (self.shift, self.shortcut) = (keys.shift_key(), keys.control_key() || keys.super_key());
            }
            WindowEvent::CursorMoved { position, .. } => {
                let factor = self.window.as_ref().ok_or("No window to point in")?.window.scale_factor();
                self.pointer = [position.x / factor, position.y / factor];
                let pointed = self.pointed();
                if let (Stage::Menu(menu), Some(opened)) = (&mut self.stage, &self.window) {
                    menu.hovered = pointed;
                    opened.window.set_cursor(match pointed {
                        Some(menu::Action::Edit(_)) => CursorIcon::Text,
                        Some(_) => CursorIcon::Pointer,
                        None => CursorIcon::Default,
                    });
                }
            }
            WindowEvent::RedrawRequested if !self.xr && !self.bench && self.shot.is_none() => {
                self.draw_desktop()?;
                self.step(event_loop)?;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } if !self.captured => {
                #[cfg(target_arch = "wasm32")]
                self.audio.resume()?;
                let pointed = self.pointed();
                match &mut self.stage {
                    Stage::Menu(menu) => {
                        let asked = pointed.and_then(|action| menu.act(action));
                        self.answer(event_loop, asked)?;
                    }
                    Stage::Fly => self.capture(true)?,
                    _ => {}
                }
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => self.take(),
            WindowEvent::MouseInput { state: ElementState::Released, button: MouseButton::Left, .. } => self.let_go(),
            WindowEvent::Focused(false) if self.captured => self.capture(false)?,
            WindowEvent::KeyboardInput { event, .. } if !matches!(self.stage, Stage::Fly) => {
                let (shift, shortcut) = (self.shift, self.shortcut);
                if let (Stage::Menu(menu), ElementState::Pressed, false) = (&mut self.stage, event.state, shortcut) {
                    let asked = menu.press(&event.logical_key, event.text.as_deref(), shift);
                    self.answer(event_loop, asked)?;
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return Ok(());
                };
                match (event.state, code) {
                    (ElementState::Pressed, KeyCode::Escape) if self.captured => {
                        self.capture(false)?;
                    }
                    (ElementState::Pressed, KeyCode::KeyC) if !event.repeat => {
                        self.head_yaw = 0.0;
                        self.head_pitch = 0.0;
                        self.seat = None;
                    }
                    // V steps out of the seat, or back in at a door; E too,
                    // as the engine's use key gets into a vehicle.
                    (ElementState::Pressed, KeyCode::KeyV) if !event.repeat && self.photo.is_none() => {
                        self.board = true;
                    }
                    (ElementState::Pressed, KeyCode::KeyE) if !event.repeat && self.sim.on_foot() && self.photo.is_none() => {
                        self.board = true;
                    }
                    (ElementState::Pressed, KeyCode::KeyP) if !event.repeat => self.toggle_photo(),
                    (ElementState::Pressed, KeyCode::F8) if !event.repeat => {
                        self.debug_view = (self.debug_view + 1) % DEBUG_VIEWS.len();
                        self.refresh_hud();
                    }
                    (ElementState::Pressed, KeyCode::Tab) if !event.repeat && self.photo.is_some() => {
                        if let Some(photo) = self.photo.as_mut() {
                            photo.running = !photo.running;
                        }
                        self.refresh_hud();
                    }
                    // The world's settings: 1/2 the time of day, 3/4 the
                    // exposure, 5/6 the gamma, 0 back to as authored.
                    (ElementState::Pressed, code @ (KeyCode::Digit1 | KeyCode::Digit2 | KeyCode::Digit3 | KeyCode::Digit4 | KeyCode::Digit5 | KeyCode::Digit6 | KeyCode::Digit0)) => {
                        let w = &mut self.world_settings;
                        match code {
                            KeyCode::Digit1 => w.hour = (w.hour - 0.25).rem_euclid(24.0),
                            KeyCode::Digit2 => w.hour = (w.hour + 0.25).rem_euclid(24.0),
                            KeyCode::Digit3 => w.exposure -= 0.25,
                            KeyCode::Digit4 => w.exposure += 0.25,
                            KeyCode::Digit5 => w.gamma = (w.gamma - 0.05).max(0.3),
                            KeyCode::Digit6 => w.gamma = (w.gamma + 0.05).min(3.0),
                            _ => *w = photo::World::default(),
                        }
                        self.refresh_hud();
                    }                    (ElementState::Pressed, KeyCode::Space) if !event.repeat && self.in_cockpit() && self.sim.flying() => {
                        self.yoke_roll = 0.0;
                        self.yoke_pitch = 0.0;
                        self.rudder = 0.0;
                    }
                    (ElementState::Pressed, KeyCode::KeyK) if !event.repeat && self.sim.flying() => self.flip_master(),
                    (ElementState::Pressed, KeyCode::KeyI) if !event.repeat && self.sim.flying() => {
                        self.turn_key(match self.sim.controls.magnetos {
                            MagnetoSwitch::Off => MagnetoSwitch::Right,
                            MagnetoSwitch::Right => MagnetoSwitch::Left,
                            MagnetoSwitch::Left => MagnetoSwitch::Both,
                            MagnetoSwitch::Both | MagnetoSwitch::Start => MagnetoSwitch::Off,
                        });
                    }
                    (ElementState::Pressed, KeyCode::KeyH) if !event.repeat && self.sim.flying() => self.turn_key(MagnetoSwitch::Start),
                    (ElementState::Released, KeyCode::KeyH) if self.sim.flying() => {
                        if self.sim.controls.magnetos == MagnetoSwitch::Start {
                            self.sim.controls.magnetos = MagnetoSwitch::Both;
                            self.refresh_hud();
                        }
                    }
                    (ElementState::Pressed, KeyCode::F5) if !event.repeat && self.link.is_none() => {
                        self.weather_preset = (self.weather_preset + 1) % 4;
                        self.sim.weather = match self.weather_preset {
                            0 => Weather::default(),
                            1 => weather::headwind(12.0),
                            2 => weather::crosswind(10.0),
                            _ => weather::gusty_crosswind(),
                        };
                        self.audio.trigger_switch_click();
                        self.refresh_hud();
                    }
                    (ElementState::Pressed, KeyCode::F9) if !event.repeat => {
                        let _ = self.recorder.toggle();
                        self.refresh_hud();
                    }
                    (ElementState::Pressed, KeyCode::Backspace) if !event.repeat && (self.link.is_none() || self.sim.flying()) => self.reset(),
                    (ElementState::Pressed, KeyCode::BracketLeft) if !event.repeat && self.sim.flying() => {
                        let prev = self.flaps.value();
                        self.flaps.step(1);
                        if self.flaps.value() != prev {
                            self.audio.trigger_flap_detent();
                        }
                    }
                    (ElementState::Pressed, KeyCode::BracketRight) if !event.repeat && self.sim.flying() => {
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
            // The first error is the cause; what fails after it, as an event
            // for the window it never opened, is only its echo.
            self.error.get_or_insert(error);
            #[cfg(target_arch = "wasm32")]
            web::fail(self.error.as_ref().expect("it was just set"));
            event_loop.exit();
        }
    }
}

/// Everything a window of `size` pixels draws with, on `surface`. `step` hears
/// what comes next, each a while's work.
async fn fit_out(instance: &wgpu::Instance, surface: wgpu::Surface<'static>, size: [u32; 2], scale_factor: f64, step: impl AsyncFn(&'static str)) -> Result<Screen, String> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        })
        .await
        .map_err(|e| format!("No GPU adapter: {e}"))?;
    // The GPU's passes are timed where the adapter can: see `pace`.
    let timestamps = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_limits: Renderer::limits(&adapter.limits()),
            // Two MSAA samples a pixel, where the adapter has them, for supersampling.
            required_features: (timestamps | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) & adapter.features(),
            ..Default::default()
        })
        .await
        .map_err(|e| e.to_string())?;
    // The renderer encodes display light itself, so the surface must not.
    let format = surface
        .get_capabilities(&adapter)
        .formats
        .into_iter()
        .find(|f| {
            matches!(
                f,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
            )
        })
        .ok_or("The window's surface has no non-sRGB 8-bit format")?;
    let config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: size[0].max(1),
        height: size[1].max(1),
        present_mode: wgpu::PresentMode::AutoVsync,
        color_space: wgpu::SurfaceColorSpace::Auto,
        // With one, the CPU and the GPU would take turns, each idle while
        // the other works.
        desired_maximum_frame_latency: 2,
        alpha_mode: wgpu::CompositeAlphaMode::Opaque,
        view_formats: vec![],
    };
    // Supersampled, the downsample smooths edges as well as the extra
    // MSAA samples did, for much less of the world pass: two will do.
    let scale = render_scale(scale_factor);
    let two = device.features().contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
    let samples = if scale > 1.0 && two { 2 } else { 4 };
    step("Compiling the shaders, which the first visit waits for").await;
    let mut renderer = Renderer::with_samples(device, queue, format, config.width, config.height, samples)?;
    surface.configure(renderer.device(), &config);
    // The headset sets its own size.
    renderer.set_render_scale(scale)?;
    let sharpness = argument("--sharpness").map_or(Ok(SHARPNESS), |sharpness| sharpness.parse().map_err(|_| "--sharpness takes a number, 0 to 1"))?;
    renderer.set_sharpness(sharpness);
    // A browser compiles them meanwhile, and holds up what comes next until then.
    #[cfg(target_arch = "wasm32")]
    web::caught_up(renderer.queue()).await;
    step("Loading the aircraft").await;
    let models =
        AircraftModelSet::load_from_dir(Path::new("assets/cessna-172"), &mut renderer)?;
    step("Loading the pilot").await;
    let people = People::load_from_dir(Path::new("assets/pilot"), &mut renderer)?;
    let interface = interface::Interface::new(renderer.device(), renderer.queue(), format, Path::new("assets/fonts"))?;
    let hud = cheet_hud::Hud::new(hud_fonts()?);
    Ok(Screen { renderer, models, people, hud, interface, surface, config })
}

/// Downloads the imagery the place in `dir` needs, telling `news` how it goes.
#[cfg(not(target_arch = "wasm32"))]
fn download(dir: PathBuf, news: mpsc::Sender<News>) {
    std::thread::spawn(move || {
        // Nobody listens once the window is closed, which is fine.
        let downloaded = flight_cockpit::imagery::download(&dir, |done, all| drop(news.send(News::Progress([done, all]))));
        drop(news.send(News::Done(downloaded)));
    });
}

#[cfg(target_arch = "wasm32")]
use web::download;

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let opened = self.open(event_loop).and_then(|opened| {
            opened.window.request_redraw();
            self.window = Some(opened);
            // A headset's world is built by now; a screen's is once it is
            // known which.
            #[cfg(xr)]
            if self.xr || self.bench || self.shot.is_some() {
                self.stage = Stage::Fly;
                return if self.flight.together { self.join_online() } else { Ok(()) };
            }
            self.begin(self.flight.clone())
        });
        if self.xr {
            // The compositor paces the frames, from `about_to_wait`.
            event_loop.set_control_flow(ControlFlow::Poll);
        }
        self.fail(event_loop, opened);
    }

    #[cfg(xr)]
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let (Some(path), true) = (self.shot.clone(), self.window.is_some()) {
            let shot = self.run_shot(event_loop, &path);
            self.fail(event_loop, shot);
            return;
        }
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
            if let Some(grip) = self.grip {
                self.drag(grip, [delta.0 as f32, delta.1 as f32]);
                return;
            }
            self.head_yaw -= delta.0 as f32 * TURN;
            if self.in_cockpit() {
                self.head_yaw = self.head_yaw.clamp(-HEAD_YAW_LIMIT, HEAD_YAW_LIMIT);
            }
            self.head_pitch = (self.head_pitch - delta.1 as f32 * TURN)
                .clamp(-HEAD_PITCH_LIMIT, HEAD_PITCH_LIMIT);
        }
    }
}

/// The folder `assets` is in: the workspace root, wherever cargo runs from, or
/// the binary's own where it was built with FLIGHT_PACKAGED set, to be handed out.
#[cfg(not(target_arch = "wasm32"))]
fn assets_root() -> Result<PathBuf, String> {
    if option_env!("FLIGHT_PACKAGED").is_none() {
        return Ok(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")));
    }
    let binary = std::env::current_exe().map_err(|e| e.to_string())?;
    Ok(binary.parent().expect("a binary is in a folder").to_path_buf())
}

/// The page calls `web::fly` instead.
#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), String> {
    std::env::set_current_dir(assets_root()?).map_err(|e| e.to_string())?;
    let (flight, ask) = launch::chosen()?;
    // These open straight into their world.
    let at_once = !ask && (flight.headset || has_argument("--bench-xr") || has_argument("--shot"));
    let dir = place_dir(&flight.place);
    if at_once {
        flight_cockpit::imagery::download(&dir, |done, all| eprintln!("Downloading aerial imagery from basemap.at: {done}/{all}"))?;
    }
    terrain::open_place(&dir)?;
    let mut app = App::new(flight, ask);
    winit::event_loop::EventLoop::new()
        .map_err(|e| e.to_string())?
        .run_app(&mut app)
        .map_err(|e| e.to_string())?;
    app.error.map_or(Ok(()), Err)
}

/// A place's folder.
fn place_dir(place: &str) -> PathBuf {
    Path::new("assets/terrain").join(place)
}

/// Alone at the runway's start, the engine idling or all of it off.
fn parked(running: bool) -> FlightSim {
    if running { FlightSim::new_on_runway() } else { FlightSim::new_cold_and_dark() }
}

/// The scene's size as a share of the window's: a pixel for each logical one,
/// whatever the screen's density, stretched over the window. The menu and the
/// HUD are drawn at the screen's own pixels. In flight `pace` goes on from
/// there, unless --render-scale picks another (0.25 to 2).
fn render_scale(scale_factor: f64) -> f32 {
    match argument("--render-scale") {
        Some(chosen) => chosen.parse().expect("--render-scale takes a number"),
        None => (1.0 / scale_factor) as f32,
    }
}

/// The HUD's typefaces: Barlow (SIL Open Font License, assets/fonts/OFL.txt).
fn hud_fonts() -> Result<cheet_hud::Fonts, String> {
    let read = |name: &str| flight_core::files::read(&Path::new("assets/fonts").join(name));
    cheet_hud::Fonts::new(read("Barlow-Regular.ttf")?, read("Barlow-SemiBold.ttf")?, read("BarlowCondensed-SemiBold.ttf")?)
}
