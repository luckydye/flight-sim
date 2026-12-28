//! Once a second in `--xr`: frame rate, host CPU time per frame, GPU frame
//! time and its costliest passes, to tune the headset view against.
use cheet_renderer::{timing, Renderer, Stats};
use std::time::Duration;
use web_time::Instant;

pub struct Meter {
    since: Instant,
    frames: u32,
    cpu: Duration,
    worst: Duration,
}

impl Default for Meter {
    fn default() -> Self {
        Self {
            since: Instant::now(),
            frames: 0,
            cpu: Duration::ZERO,
            worst: Duration::ZERO,
        }
    }
}

impl Meter {
    /// Counts a frame whose host work took `cpu`, and prints the second's
    /// figures when one has passed.
    pub fn frame(&mut self, cpu: Duration, stats: Stats, renderer: &Renderer, eye_tracked: bool) {
        self.frames += 1;
        self.cpu += cpu;
        self.worst = self.worst.max(cpu);
        let elapsed = self.since.elapsed();
        if elapsed < Duration::from_secs(1) {
            return;
        }
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let mut line = format!(
            "{:?} {:.0} FPS · CPU {:.1} ms (worst {:.1}) · {} draws · {}k tris · {}",
            renderer.scene_size(),
            self.frames as f64 / elapsed.as_secs_f64(),
            ms(self.cpu) / self.frames as f64,
            ms(self.worst),
            stats.draw_calls,
            stats.triangles / 1000,
            if eye_tracked {
                "foveated at gaze"
            } else {
                "full res"
            },
        );
        if let Some(timing) = &renderer.timing {
            let spans = timing.millis();
            let span = |group: usize| {
                spans
                    .get(group * 2..group * 2 + 2)
                    .map_or(0.0, |s| (s[1] - s[0]).max(0.0))
            };
            let mut passes: Vec<_> = (0..timing::GROUPS.len())
                .filter(|&group| group != timing::FRAME)
                .map(|group| (timing::GROUPS[group], span(group)))
                .filter(|(_, ms)| *ms > 0.05)
                .collect();
            passes.sort_by(|a, b| b.1.total_cmp(&a.1));
            line += &format!(" · GPU {:.1} ms: ", timing.span());
            line += &passes
                .iter()
                .take(if crate::launch::has_argument("--meter") { 16 } else { 4 })
                .map(|(name, ms)| format!("{name} {ms:.1}"))
                .collect::<Vec<_>>()
                .join(", ");
        }
        eprintln!("{line}");
        *self = Self::default();
    }
}
