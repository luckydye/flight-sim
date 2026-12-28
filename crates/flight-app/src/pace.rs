//! Which resolution the world is drawn at so that the GPU is done with a frame
//! in time: the largest step that leaves it some to spare.
use std::time::Duration;

/// Shares of the screen's own pixels a side. A change makes all the renderer
/// draws into anew, so there are few of them.
const STEPS: [f32; 7] = [0.42, 0.5, 0.59, 0.67, 0.77, 0.88, 1.0];
/// It goes down once frames take more than this share of the time there is, and
/// up only where the next step is expected to take less than that one.
const FULL: f32 = 0.92;
const SPARE: f32 = 0.85;
/// Frames that come this much over their time apart, on average, are late.
const LATE: f32 = 1.05;
/// The share of a frame's cost that goes by its pixels, about: shadows and
/// vertices cost the same at any size.
const PIXELS: f32 = 0.5;
/// How many frames are judged together, by the median: one alone may have waited for
/// something else. Those just after a change, still timed before it, are left out.
const JUDGED: usize = 48;
const SETTLING: usize = 12;
/// How many times that must have room to spare before it goes up: twice as many
/// each time the step it went up to was too much, to at most so many.
const PATIENT: u32 = 3;
const MOST_PATIENT: u32 = 48;

pub struct Pace {
    /// How long a frame may take, milliseconds.
    pub budget: f32,
    pub step: usize,
    pub timed: Vec<f32>,
    /// How long all of those took to come, and the host's work on them.
    pub apart: f32,
    pub host: f32,
    pub settling: usize,
    pub spare: u32,
    pub patient: u32,
    /// Whether it last went up.
    pub rose: bool,
}

impl Pace {
    /// For so many frames a second, first at the step nearest `scale`.
    pub fn new(frames: f32, scale: f32) -> Self {
        let step = (0..STEPS.len()).min_by(|&a, &b| (STEPS[a] - scale).abs().total_cmp(&(STEPS[b] - scale).abs())).expect("there are steps");
        Self { budget: Duration::from_secs(1).as_secs_f32() * 1000.0 / frames, step, timed: Vec::new(), apart: 0.0, host: 0.0, settling: SETTLING, spare: 0, patient: PATIENT, rose: false }
    }

    pub fn scale(&self) -> f32 {
        STEPS[self.step]
    }

    /// Takes in a frame, in milliseconds: how long the GPU was timed at it, how
    /// long after the last one it came and how much of that the host worked.
    /// Returns whether the scale is another from now on.
    pub fn frame(&mut self, gpu: f32, apart: f32, host: f32) -> bool {
        if self.settling > 0 {
            self.settling -= 1;
            return false;
        }
        // A hitch counts as no more than one frame missed.
        self.apart += apart.min(self.budget * 2.0);
        self.host += host.min(self.budget * 2.0);
        self.timed.push(gpu);
        if self.timed.len() < JUDGED {
            return false;
        }
        self.timed.sort_by(f32::total_cmp);
        let took = self.timed[JUDGED / 2];
        self.timed.clear();
        // Not all the GPU does is timed, but where the host was done in time
        // and frames were late, it was the GPU.
        let whole = self.budget * JUDGED as f32;
        let late = self.apart > whole * LATE && self.host < whole * FULL;
        (self.apart, self.host) = (0.0, 0.0);
        let before = self.step;
        if late || took > self.budget * FULL {
            self.spare = 0;
            self.step = self.step.saturating_sub(1);
            if self.rose {
                self.patient = (self.patient * 2).min(MOST_PATIENT);
            }
            self.rose = false;
        } else if self.step + 1 < STEPS.len() {
            let pixels = (STEPS[self.step + 1] / self.scale()).powi(2);
            let next = took * (1.0 + PIXELS * (pixels - 1.0));
            self.spare = if next < self.budget * SPARE { self.spare + 1 } else { 0 };
            if self.spare == self.patient {
                self.spare = 0;
                self.step += 1;
                if self.rose {
                    self.patient = PATIENT;
                }
                self.rose = true;
            }
        }
        if self.step != before {
            self.settling = SETTLING;
        }
        self.step != before
    }
}
