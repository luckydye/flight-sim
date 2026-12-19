//! `--xr` and `--bench-xr`: the cockpit in a headset through OpenXR, and the
//! headset's frame timed offscreen. Built only where OpenXR is (see build.rs:
//! not on Apple platforms or the web).
use super::{bench, hands, App, Display, Opened, STICK_DEADZONE, XR_FAR, XR_NEAR};
use cheet_renderer::{wgpu, Frame, Renderer};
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
    pub(super) fn open_headset(window: Arc<Window>) -> Result<Opened, String> {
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
        Ok(Opened { window, renderer, models, display: Display::Headset(Headset { controllers, xr }) })
    }

    /// `--bench-xr`'s renderer, on two offscreen eye layers.
    pub(super) fn open_bench(window: Arc<Window>) -> Result<Opened, String> {
        let (device, queue) = bench::device()?;
        let (eyes, format) = bench::targets(&device);
        let [width, height] = bench::SIZE;
        let mut renderer = Renderer::new(device, queue, format, width, height)?;
        let models = AircraftModelSet::load_from_dir(Path::new("assets/cessna-172"), &mut renderer)?;
        Ok(Opened { window, renderer, models, display: Display::Bench { eyes } })
    }

    /// One frame to the headset: waits for the compositor, steps the sim to
    /// then, and draws both eyes from the seat the head was recentred in.
    pub(super) fn draw_headset(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        let opened = self.window.as_mut().ok_or("No headset to draw in")?;
        let Display::Headset(Headset { xr, controllers }) = &mut opened.display else { return Ok(()) };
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
        // The triggers are the pedals and the right stick's y the trim wheel,
        // which `update_controls` reads with the keyboard.
        self.pedals = input.trigger;
        let wheel = input.sticks[1][1];
        self.trim_wheel = if wheel.abs() > STICK_DEADZONE { wheel } else { 0.0 };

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
        let Display::Headset(Headset { xr, controllers }) = &mut opened.display else { return Ok(()) };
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
}

/// The play-area transform that puts `head` (a head pose in the play area)
/// at the pilot's eye, facing forward: only its heading is undone, so the
/// horizon stays level whichever way the head was tilted.
fn seat(head: Mat4) -> Mat4 {
    let forward = head.transform_vector3(Vec3::NEG_Z);
    let heading = f32::atan2(-forward.x, -forward.z);
    Mat4::from_rotation_y(-heading) * Mat4::from_translation(-head.w_axis.truncate())
}
