//! Lays a document out with the layout engine and paints it over a frame. The
//! engine's reference solver is the faster one for a page this small; its
//! renderer draws what that solved, moving towards every new layout.
use ab_glyph::{point, Font, FontVec, PxScale, ScaleFont};
use cheet_renderer::wgpu;
use layout_engine::constraint::NodeId;
use layout_engine::cpu::{solve, Settings};
use layout_engine::document::Document;
use layout_engine::lower::{check, Shaper};
use layout_engine::parts::Parts;
use layout_engine::render_graph::{hit_test, render_graph, DrawItem, Paint};
use layout_gpu::renderer::{upload_atlas, Atlas, Camera, Canvas, Glyph, Picture, RenderPipelines, Scene};
use layout_gpu::solver::{GpuSolver, Pipelines};
use std::collections::HashMap;
use std::path::Path;

/// The type scale, in logical pixels. A document's texts name no typeface:
/// each size has its own, see [`face`].
pub const TITLE: f32 = 40.0;
pub const HEADING: f32 = 30.0;
pub const BUTTON: f32 = 18.0;
pub const OPTION: f32 = 15.0;
pub const BODY: f32 = 14.0;
/// What is engraved beside a control.
pub const LEGEND: f32 = 12.0;

const FACES: [&str; 3] = ["BarlowCondensed-SemiBold.ttf", "Barlow-SemiBold.ttf", "Barlow-Regular.ttf"];
/// Line height over the typeface's own.
const LEADING: f32 = 1.05;
/// The glyph atlas's side, and the gap between glyphs, in pixels.
const ATLAS: u32 = 2048;
const GAP: u32 = 1;

/// Which of `FACES` a size is set in.
pub fn face(size: f32) -> usize {
    if size >= HEADING {
        0
    } else if size >= OPTION || size <= LEGEND {
        1
    } else {
        2
    }
}

/// `font` with an em of `size` pixels.
pub fn em(font: &FontVec, size: f32) -> PxScale {
    PxScale::from(size * font.height_unscaled() / font.units_per_em().expect("a typeface has an em"))
}

/// The typefaces, and the glyphs drawn from them so far for one screen scale.
pub struct Glyphs {
    pub fonts: Vec<FontVec>,
    pub scale: f32,
    pub atlas: Atlas,
    /// By typeface, character and size in pixels: relative to the pen on the
    /// baseline, in pixels. `None` for what leaves no mark, as a space.
    pub drawn: HashMap<(usize, char, u32), Option<Glyph>>,
    /// The next free corner of the atlas's current row, and that row's height.
    pub corner: [u32; 2],
    pub row: u32,
    /// Whether the atlas has glyphs the GPU has not.
    pub changed: bool,
}

impl Glyphs {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let mut fonts = Vec::new();
        for name in FACES {
            let file = dir.join(name);
            let bytes = flight_core::files::read(&file)?;
            fonts.push(FontVec::try_from_vec(bytes).map_err(|e| format!("{}: {e}", file.display()))?);
        }
        let atlas = Atlas { size: [ATLAS; 2], coverage: vec![0; (ATLAS * ATLAS) as usize] };
        Ok(Self { fonts, scale: 1.0, atlas, drawn: HashMap::new(), corner: [0; 2], row: 0, changed: true })
    }

    /// Starts over for another screen scale.
    pub fn rescale(&mut self, scale: f32) {
        self.scale = scale;
        self.atlas.coverage.fill(0);
        self.drawn.clear();
        (self.corner, self.row, self.changed) = ([0; 2], 0, true);
    }

    /// Draws `character` into the atlas.
    pub fn draw(&mut self, face: usize, character: char, pixels: f32) -> Option<Glyph> {
        let font = &self.fonts[face];
        let glyph = font.glyph_id(character).with_scale_and_position(em(font, pixels), point(0.0, 0.0));
        let outline = font.outline_glyph(glyph)?;
        let bounds = outline.px_bounds();
        let [width, height] = [bounds.width(), bounds.height()].map(|side| side.ceil() as u32);
        if self.corner[0] + width > ATLAS {
            self.corner = [0, self.corner[1] + self.row + GAP];
            self.row = 0;
        }
        let [left, top] = self.corner;
        assert!(left + width <= ATLAS && top + height <= ATLAS, "the glyph atlas is full");
        outline.draw(|x, y, coverage| {
            self.atlas.coverage[((top + y) * ATLAS + left + x) as usize] = (coverage.min(1.0) * 255.0) as u8;
        });
        self.corner[0] += width + GAP;
        self.row = self.row.max(height);
        self.changed = true;
        Some(Glyph {
            offset: [bounds.min.x, bounds.min.y],
            size: [width as f32, height as f32],
            uv: [left, top, left + width, top + height].map(|edge| edge as f32),
        })
    }

    /// The glyphs of `word`, from its top left in logical pixels.
    pub fn word(&mut self, word: &str, size: f32) -> Vec<Glyph> {
        let (face, pixels, scale) = (face(size), size * self.scale, self.scale);
        let (baseline, pens) = {
            let font = &self.fonts[face];
            let scaled = font.as_scaled(em(font, pixels));
            let baseline = (scaled.ascent() + scaled.height() * (LEADING - 1.0) / 2.0).round();
            (baseline, pens(font, word, pixels))
        };
        let mut glyphs = Vec::new();
        for (character, pen) in word.chars().zip(pens) {
            let key = (face, character, pixels.to_bits());
            if !self.drawn.contains_key(&key) {
                let drawn = self.draw(face, character, pixels);
                self.drawn.insert(key, drawn);
            }
            glyphs.extend(self.drawn[&key].map(|glyph| Glyph {
                offset: [(pen + glyph.offset[0]) / scale, (baseline + glyph.offset[1]) / scale],
                size: glyph.size.map(|side| side / scale),
                uv: glyph.uv,
            }));
        }
        glyphs
    }
}

/// Where the pen is before each character of `word`, and after the last.
pub fn pens(font: &FontVec, word: &str, pixels: f32) -> Vec<f32> {
    let scaled = font.as_scaled(em(font, pixels));
    let (mut pen, mut last, mut pens) = (0.0, None, Vec::new());
    for character in word.chars() {
        let id = font.glyph_id(character);
        pen += last.map_or(0.0, |last| scaled.kern(last, id));
        pens.push(pen);
        pen += scaled.h_advance(id);
        last = Some(id);
    }
    pens.push(pen);
    pens
}

impl Shaper for Glyphs {
    fn word_width(&self, word: &str, size: f32) -> f64 {
        f64::from(*pens(&self.fonts[face(size)], word, size).last().expect("the pen ends somewhere"))
    }

    fn line_height(&self, size: f32) -> f64 {
        let font = &self.fonts[face(size)];
        f64::from(font.as_scaled(em(font, size)).height() * LEADING)
    }
}

pub struct Interface {
    pub pipelines: Pipelines,
    pub paints: RenderPipelines,
    pub solver: GpuSolver,
    pub glyphs: Glyphs,
    pub atlas: wgpu::TextureView,
    pub document: Document,
    pub parts: Parts,
    /// What is painted, back to front.
    pub items: Vec<DrawItem>,
    pub scene: Scene,
    pub canvas: Canvas,
}

impl Interface {
    /// Paints on views of `format`, with the typefaces in `fonts`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, fonts: &Path) -> Result<Self, String> {
        let (pipelines, paints) = (Pipelines::new(device), RenderPipelines::new(device, format));
        let solver = GpuSolver::new(device, &pipelines, Settings::REST);
        let glyphs = Glyphs::load(fonts)?;
        let atlas = upload_atlas(device, queue, &glyphs.atlas);
        let scene = Scene::new(device, &paints, &solver, &[], &atlas);
        let canvas = Canvas::new(device, &paints, [1; 2]);
        Ok(Self { pipelines, paints, solver, glyphs, atlas, document: Document::default(), parts: Parts::default(), items: Vec::new(), scene, canvas })
    }

    /// Lays out `document`, a single tree, for a screen of `scale` pixels to a
    /// logical one. Elements it shares with the last one move to their places,
    /// or are there `at_once`, as what follows the view has to be.
    pub fn show(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, document: Document, scale: f32, at_once: bool) {
        if document == self.document && scale == self.glyphs.scale {
            return;
        }
        if let Err(reason) = check(&document) {
            panic!("the page has no layout: {reason}");
        }
        let &[root] = &document.roots[..] else { panic!("a page is one tree") };
        if scale != self.glyphs.scale {
            self.glyphs.rescale(scale);
        }
        let edited = document.changed_roots(&self.document);
        // A window being resized is not followed in slow motion.
        let resized = self.document.elements.get(&root).is_some_and(|old| old.size != document.element(root).size);
        self.document = document;
        let mut changes = self.parts.update(&self.document, &edited, &self.glyphs);
        changes.extend(self.parts.restart(&self.document));
        self.solver.apply(device, queue, &self.pipelines, &self.parts, &changes);

        let key = self.parts.keys[&root];
        let part = self.parts.parts.get_mut(&key).expect("every root has a part");
        let mut state = part.state.clone();
        let solution = solve(&part.lowered.problem, &part.plan, &mut state, Settings::REST);
        self.solver.write_geometry(queue, key, &solution.x, &solution.flow_positions);
        (part.state.x, part.state.forces) = (solution.x.clone(), state.forces);
        (part.geometry, part.forces) = (solution.x, solution.forces);
        if resized || at_once || !part.is_placed {
            part.arrive();
        }

        self.items = render_graph(&self.document, &part.lowered, root);
        let mut words = vec![Vec::new(); part.lowered.words.len()];
        for item in &self.items {
            if let Paint::Word { word, size, .. } = item.paint {
                words[word] = self.glyphs.word(&part.lowered.words[word].text, size);
            }
        }
        if std::mem::take(&mut self.glyphs.changed) {
            self.atlas = upload_atlas(device, queue, &self.glyphs.atlas);
        }
        let picture = Picture::new(&self.items, &part.lowered, &self.solver.slots[&key], &words);
        self.scene = Scene::new(device, &self.paints, &self.solver, &[&picture], &self.atlas);
    }

    /// The topmost element at `at`, in logical pixels.
    pub fn hit(&self, at: [f64; 2]) -> Option<NodeId> {
        let part = self.parts.parts.values().next()?;
        hit_test(&self.items, &part.geometry, at)
    }

    /// Paints over `view`, `size` pixels large, `dt` seconds after the last time.
    pub fn paint(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView, size: [u32; 2], dt: f32) {
        for part in self.parts.parts.values_mut() {
            part.advance(&self.document, f64::from(dt.clamp(1.0 / 240.0, 1.0 / 20.0)), None);
        }
        self.solver.write_shown(queue, &self.parts, self.parts.parts.keys().copied());
        if self.canvas.size != size {
            self.canvas = Canvas::new(device, &self.paints, size);
        }
        self.scene.set_camera(
            queue,
            Camera { pan: [0.0; 2], size: size.map(|side| side as f32), zoom: self.glyphs.scale, shown_at: self.solver.shown_at() },
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        self.scene.draw(&self.paints, &mut encoder, &self.canvas);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("interface"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            self.scene.show(&self.paints, &mut pass, &self.canvas);
        }
        queue.submit([encoder.finish()]);
    }
}
