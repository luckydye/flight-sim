//! `--xr` and `--bench-xr`: the cockpit in a headset through OpenXR, and the
//! headset's frame timed offscreen. Built only where OpenXR is (see build.rs:
//! not on Apple platforms or the web).
use super::{bench, hands, App, Display, Opened, STICK_DEADZONE, XR_FAR, XR_NEAR};
use cheet_renderer::{wgpu, Frame, Renderer};
use flight_cockpit::people::People;
use flight_cockpit::AircraftModelSet;
use glam::{Mat4, Vec3};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use winit::event_loop::ActiveEventLoop;
use winit::window::Window;

/// The headset's session and controllers, as `Display::Headset` holds them.
pub struct Headset {
    controllers: cheet_xr::Controllers,
    xr: cheet_xr::Session,
}

impl App {
    /// The headset session, and a renderer on the GPU OpenXR chose. The
    /// window is kept for keyboard input only.
    pub(super) fn open_headset(window: Arc<Window>, place: Option<&str>) -> Result<Opened, String> {
        let xr = cheet_xr::Session::new(cheet_xr::Gpu::new("flight-sim")?)?;
        let controllers = cheet_xr::Controllers::new(xr.instance(), &xr.session)?;
        let [width, height] = xr.size();
        let mut renderer = Renderer::new(
            xr.device().clone(),
            xr.queue().clone(),
            xr.format(),
            width,
            height,
        )?;
        cheet_xr::gloves::upload(&mut renderer)?;
        // Depth first, so the shading runs once per pixel of the dense
        // cockpit: the world pass takes about half the time.
        renderer.set_depth_prepass(true);
        let models =
            AircraftModelSet::load_from_dir(Path::new("assets/cessna-172"), &mut renderer)?;
        let people = People::load_from_dir(Path::new("assets/pilot"), &mut renderer)?;
        let world = flight_cockpit::world::World::build(&mut renderer, place)?;
        Ok(Opened {
            window,
            renderer,
            models,
            people,
            world,
            hud: None,
            interface: None,
            display: Display::Headset(Headset { controllers, xr }),
        })
    }

    /// `--bench-xr`'s renderer, on two offscreen eye layers.
    pub(super) fn open_bench(window: Arc<Window>, place: Option<&str>) -> Result<Opened, String> {
        let (device, queue) = bench::device()?;
        let (eyes, format) = bench::targets(&device);
        let [width, height] = bench::SIZE;
        let mut renderer = Renderer::new(device, queue, format, width, height)?;
        let models =
            AircraftModelSet::load_from_dir(Path::new("assets/cessna-172"), &mut renderer)?;
        let people = People::load_from_dir(Path::new("assets/pilot"), &mut renderer)?;
        let world = flight_cockpit::world::World::build(&mut renderer, place)?;
        Ok(Opened {
            window,
            renderer,
            models,
            people,
            world,
            hud: None,
            interface: None,
            display: Display::Bench { eyes },
        })
    }

    /// One frame to the headset: waits for the compositor, steps the sim to
    /// then, and draws both eyes from the seat the head was recentred in.
    pub(super) fn draw_headset(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        // The controls are at the pilot's hands, not the co-pilot's.
        let flying = self.in_cockpit() && self.sim.flying();
        let opened = self.window.as_mut().ok_or("No headset to draw in")?;
        let Display::Headset(Headset { xr, controllers }) = &mut opened.display else {
            return Ok(());
        };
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
        let Some(time) = xr.wait()? else {
            return Ok(());
        };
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
        // The triggers are the pedals and the right stick's y the trim wheel,
        // which `update_controls` reads with the keyboard.
        self.pedals = input.trigger;
        let wheel = input.sticks[1][1];
        self.trim_wheel = if wheel.abs() > STICK_DEADZONE {
            wheel
        } else {
            0.0
        };

        // Hands work the controls in the cockpit frame (the seat's), before
        // the controls spring and feed the flight model this frame.
        let controls = hands::Controls {
            yoke: &mut self.yoke,
            throttle: &mut self.throttle,
            mixture: &mut self.mixture,
            flaps: &mut self.flaps,
            trim: &mut self.trim,
            master: &mut self.sim.controls.master_switch,
            magnetos: &mut self.sim.controls.magnetos,
        };
        let feedback = match self.seat.filter(|_| flying) {
            Some(seat) => {
                let local = controllers.poses(&xr.session, &xr.stage, time, seat)?;
                self.cockpit_hands.update(local, input.squeeze, controls)
            }
            None => {
                self.cockpit_hands.release_all(controls);
                hands::Feedback::default()
            }
        };
        for hand in 0..2 {
            if feedback.ticked[hand] {
                controllers.pulse(&xr.session, hand, 0.8, 0.02)?;
            } else if feedback.took[hand] {
                controllers.pulse(&xr.session, hand, 0.35, 0.03)?;
            }
        }
        if feedback.detent {
            self.audio.trigger_flap_detent();
        }
        if feedback.click {
            self.sim.controls.ignition =
                self.sim.controls.magnetos != flight_core::MagnetoSwitch::Off;
            self.audio.trigger_switch_click();
            self.refresh_hud();
        }

        self.update()?;
        // The switches the cockpit model has no moving parts for, and the
        // rings round what the hands can take, turned with the aircraft.
        if self.in_cockpit() {
            let mut local = Vec::new();
            let controls = &self.sim.controls;
            self.cockpit_hands
                .draw(controls.master_switch, controls.magnetos, &mut local);
            let rotation = self.sim.state.orientation;
            self.dynamic_verts
                .extend(local.into_iter().map(|v| cheet_renderer::Vertex {
                    position: (rotation * Vec3::from_array(v.position)).to_array(),
                    normal: (rotation * Vec3::from_array(v.normal)).to_array(),
                    ..v
                }));
        }
        let lights = self.cabin_lights();
        let seat = self.seat.unwrap_or(Mat4::IDENTITY);
        // The floating origin is the pilot's eye: in the cockpit your seat
        // turns with the aircraft; walking around, it stands where you walk.
        let placement = if self.in_cockpit() {
            Mat4::from_translation(self.view_offset()) * Mat4::from_quat(self.sim.state.orientation) * seat
        } else {
            Mat4::from_translation(self.view_offset()) * Mat4::from_rotation_y(self.head_yaw) * seat
        };
        let opened = self.window.as_mut().ok_or("No headset to draw in")?;
        let Display::Headset(Headset { xr, controllers }) = &mut opened.display else {
            return Ok(());
        };
        let hands = controllers.poses(&xr.session, &xr.stage, time, placement)?;
        cheet_xr::gloves::append(&hands, &mut self.instances);
        let gaze = controllers.gaze(&xr.session, &xr.stage, time, placement)?;
        opened.renderer.set_local_lights(&lights)?;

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
            Some(gaze) => {
                opened
                    .renderer
                    .render_foveated_views(&eyes, Some(gaze.to_array()), &frame)?
            }
            None => opened.renderer.render_views(&eyes, &frame)?,
        };
        let cpu = frame_start.elapsed();
        xr.submit(time, &views)?;
        self.meter.frame(cpu, stats, &opened.renderer, foveated);
        Ok(())
    }

    /// `--bench-xr`: the headset's frame, offscreen, at full resolution and
    /// then foveated, every pass of every frame timed. Exits when done.
    pub(super) fn run_bench(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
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
                self.update()?;
                let lights = self.cabin_lights();
                let aircraft = Mat4::from_quat(self.sim.state.orientation);
                let opened = self.window.as_mut().ok_or("No bench renderer")?;
                let Display::Bench { eyes } = &opened.display else {
                    return Ok(());
                };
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
                opened.renderer.set_local_lights(&lights)?;
                let frame_data = Frame {
                    instances: &self.instances,
                    options: self.options,
                    dynamic: &self.dynamic_verts,
                    ..Default::default()
                };
                if foveated {
                    opened
                        .renderer
                        .render_foveated_views(&cameras, None, &frame_data)?;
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
}

impl App {
    /// `--shot <file>`: the aircraft from outside, behind and left of it, at
    /// rest and then with full right roll, full back pressure, full right
    /// rudder and the flaps at 20°, saved as `<file>-rest.bmp` and
    /// `<file>-deflected.bmp`. Exits when done.
    pub(super) fn run_shot(
        &mut self,
        event_loop: &ActiveEventLoop,
        path: &str,
    ) -> Result<(), String> {
        self.shot = None;
        self.photo = None;
        for (name, deflected) in [("rest", false), ("deflected", true)] {
            if deflected {
                self.flaps.set(2);
            }
            // Long enough for the controls' springs and the flap motor.
            for _ in 0..240 {
                if deflected {
                    self.yoke_roll = 1.0;
                    self.yoke_pitch = 1.0;
                    self.rudder = 1.0;
                }
                self.update()?;
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            let aircraft = Mat4::from_quat(self.sim.state.orientation);
            // On foot: out of the door as anyone gets out, two seconds' walk
            // away to the left, and back in to go on.
            let mut walked = None;
            if !deflected {
                let away = self.heading_yaw() + std::f32::consts::FRAC_PI_2;
                let step = |sim: &mut flight_core::FlightSim, stride| {
                    let input = sim.input(stride);
                    sim.tick(input);
                };
                step(&mut self.sim, flight_core::Stride { board: true, yaw: away, ..Default::default() });
                for _ in 0..120 {
                    step(&mut self.sim, flight_core::Stride { forward: 1.0, yaw: away, ..Default::default() });
                }
                self.sim.observe(1.0);
                let eye = self.sim.eye.ok_or("The door is blocked")? - self.sim.state.position;
                eprintln!("On foot: walked to {eye:.2}");
                walked = Some(self.sim.state.orientation.inverse() * eye);
                self.reset();
            }
            // The whole aircraft from behind and left, and the tail from
            // behind it, in the aircraft's frame.
            let mut views = vec![
                (
                    "wide",
                    Vec3::new(-7.5, 3.2, 10.5),
                    Vec3::new(0.6, 0.0, 1.8),
                    0.62,
                ),
                (
                    "tail",
                    Vec3::new(-1.2, 1.6, 9.0),
                    Vec3::new(0.23, 0.5, 4.8),
                    0.38,
                ),
                // The world: over the field from the south, and towards
                // the mountains in the north-west.
                (
                    "air",
                    Vec3::new(-250.0, 380.0, 900.0),
                    Vec3::new(0.0, 0.0, -1_200.0),
                    0.75,
                ),
                // The cabin from just behind the pilot's eye.
                (
                    "cockpit",
                    Vec3::new(0.15, 0.05, 0.30),
                    Vec3::new(0.05, -0.45, -0.70),
                    0.75,
                ),
                // Steeply down on the runway, to check it lies on the
                // imagery's.
                (
                    "top",
                    Vec3::new(0.0, 1_400.0, 200.0),
                    Vec3::new(0.0, 0.0, -650.0),
                    0.6,
                ),
                (
                    "range",
                    Vec3::new(0.0, 260.0, 0.0),
                    Vec3::new(-3_000.0, 120.0, -4_500.0),
                    0.75,
                ),
                // Above the cloud deck, down the valley.
                (
                    "clouds",
                    Vec3::new(1_500.0, 3_400.0, 4_000.0),
                    Vec3::new(-1_000.0, 1_800.0, -8_000.0),
                    0.75,
                ),
                // Low over the river (at Innsbruck), up it: what the water mirrors.
                (
                    "river",
                    Vec3::new(725.0, 12.0, -800.0),
                    Vec3::new(690.0, 4.0, -3_500.0),
                    0.75,
                ),
            ];
            if let Some(eye) = walked {
                views.push(("onfoot", eye, Vec3::new(0.0, -0.3, 0.8), 0.75));
            }
            for (view, eye, target, half) in views {
                let eye = aircraft.transform_point3(eye);
                let target = aircraft.transform_point3(target);
                let to_world = Mat4::look_at_rh(eye, target, Vec3::Y).inverse();
                let fov = cheet_xr::xr::Fovf {
                    angle_left: -half,
                    angle_right: half,
                    angle_up: half,
                    angle_down: -half,
                };
                let lights = self.cabin_lights();
                let opened = self.window.as_mut().ok_or("No shot renderer")?;
                let Display::Bench { eyes } = &opened.display else {
                    return Ok(());
                };
                let target_view = eyes.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: 0,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                opened.renderer.set_local_lights(&lights)?;
                let frame = Frame {
                    instances: &self.instances,
                    options: self.options,
                    dynamic: &self.dynamic_verts,
                    ..Default::default()
                };
                let camera = cheet_xr::eye_camera(to_world, fov, 0.1, XR_FAR);
                // A few frames, for the history the reflections and exposure use.
                // Each waited on, so the shadow pages the frame before marked
                // are drawn by the next.
                for _ in 0..8 {
                    opened
                        .renderer
                        .render_views(&[(&target_view, camera)], &frame)?;
                    let _ = opened.renderer.device().poll(wgpu::PollType::wait_indefinitely());
                }
                let [width, height] = bench::SIZE;
                let row = (width * 4).div_ceil(256) * 256;
                let device = opened.renderer.device().clone();
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("shot"),
                    size: (row * height) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.copy_texture_to_buffer(
                    eyes.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row),
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                opened.renderer.queue().submit([encoder.finish()]);
                buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .map_err(|e| e.to_string())?;
                let pixels = buffer
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| e.to_string())?
                    .to_vec();
                let file = format!("{path}-{view}-{name}.bmp");
                std::fs::write(&file, bmp(&pixels, width, height, row))
                    .map_err(|e| format!("{file}: {e}"))?;
                eprintln!("Shot: {file}");
            }
        }
        event_loop.exit();
        Ok(())
    }
}

/// A 24-bit BMP from RGBA rows `row` bytes apart, top row first.
fn bmp(rgba: &[u8], width: u32, height: u32, row: u32) -> Vec<u8> {
    let stride = (width * 3).div_ceil(4) * 4;
    let size = 54 + stride * height;
    let mut out = Vec::with_capacity(size as usize);
    out.extend(b"BM");
    for v in [size, 0, 54, 40, width, height] {
        out.extend(v.to_le_bytes());
    }
    out.extend(1u16.to_le_bytes());
    out.extend(24u16.to_le_bytes());
    out.extend([0u8; 24]);
    for y in (0..height).rev() {
        let line = &rgba[(y * row) as usize..][..(width * 4) as usize];
        let start = out.len();
        for px in line.chunks(4) {
            out.extend([px[2], px[1], px[0]]);
        }
        out.resize(start + stride as usize, 0);
    }
    out
}

/// The play-area transform that puts `head` (a head pose in the play area)
/// at the pilot's eye, facing forward: only its heading is undone, so the
/// horizon stays level whichever way the head was tilted.
fn seat(head: Mat4) -> Mat4 {
    let forward = head.transform_vector3(Vec3::NEG_Z);
    let heading = f32::atan2(-forward.x, -forward.z);
    Mat4::from_rotation_y(-heading) * Mat4::from_translation(-head.w_axis.truncate())
}
