//! `--bench-xr`: the headset's frame, drawn offscreen with no runtime in the
//! way, to see what the renderer itself costs. Two 2160x2160 eyes (the
//! headset's recommended size) from the pilot's seat, first at full
//! resolution, then foveated around the centre; after each frame the GPU is
//! waited on, so every frame's pass timings are read, not a sample.
use cheet_renderer::{timing, wgpu, Renderer};

pub const SIZE: [u32; 2] = [2160, 2160];
pub const FRAMES: usize = 300;
/// Frames drawn before measuring, while pipelines and shadow maps settle.
pub const WARMUP: usize = 30;

/// A device like the headset's (Vulkan, with GPU timing), with no window.
pub fn device() -> Result<(wgpu::Device, wgpu::Queue), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| format!("No Vulkan GPU: {e}"))?;
    let wanted = wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
        | wgpu::Features::RG11B10UFLOAT_RENDERABLE;
    let mut limits = Renderer::limits(&adapter.limits());
    limits.max_buffer_size = limits.max_buffer_size.min(u32::MAX as u64);
    eprintln!("Bench GPU: {}", adapter.get_info().name);
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & wanted,
        required_limits: limits,
        ..Default::default()
    }))
    .map_err(|e| e.to_string())
}

/// The two eye layers the frames are drawn into, as the headset's swapchain.
pub fn targets(device: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureFormat) {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench eyes"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    (texture, format)
}

/// Per pass, each measured frame's milliseconds.
#[derive(Default)]
pub struct Samples {
    frame: Vec<f32>,
    groups: Vec<Vec<f32>>,
}

impl Samples {
    /// Records the frame the GPU just finished, if its timings came back.
    pub fn record(&mut self, renderer: &Renderer, wall_ms: f32) {
        self.frame.push(wall_ms);
        let Some(timing) = &renderer.timing else {
            return;
        };
        let spans = timing.millis();
        self.groups.resize(timing::GROUPS.len(), Vec::new());
        for (group, samples) in self.groups.iter_mut().enumerate() {
            let span = spans
                .get(group * 2..group * 2 + 2)
                .map_or(0.0, |s| (s[1] - s[0]).max(0.0));
            samples.push(span);
        }
    }

    pub fn print(&self, name: &str) {
        let stats = |samples: &[f32]| {
            let mut sorted = samples.to_vec();
            sorted.sort_by(f32::total_cmp);
            let mean = sorted.iter().sum::<f32>() / sorted.len().max(1) as f32;
            let p95 = sorted.get(sorted.len() * 95 / 100).copied().unwrap_or(0.0);
            let max = sorted.last().copied().unwrap_or(0.0);
            (mean, p95, max)
        };
        let (mean, p95, max) = stats(&self.frame);
        eprintln!("== {name}: {} frames, wall (CPU+GPU, waited) mean {mean:.2} p95 {p95:.2} max {max:.2} ms", self.frame.len());
        let mut rows: Vec<_> = self
            .groups
            .iter()
            .enumerate()
            .map(|(group, samples)| (timing::GROUPS[group], stats(samples)))
            .filter(|(_, (mean, _, max))| *mean > 0.01 || *max > 0.05)
            .collect();
        rows.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        for (group, (mean, p95, max)) in rows {
            eprintln!("  {group:<18} mean {mean:6.2}  p95 {p95:6.2}  max {max:6.2} ms");
        }
    }
}
