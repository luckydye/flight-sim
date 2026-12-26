//! What the streets are paved with, painted here: per type of street
//! `VARIANTS` pictures, each as wide as the street and `period` metres long,
//! over and over along it. Markings, wheel tracks, cracks and paving are all in
//! them, so further off they blur as the renderer's mip levels do. Their alpha
//! says where a street lies: at its sides it crumbles into the ground around it.
use crate::detail;
use crate::streets::BANK;
use flight_core::streets::{Kind, VARIANTS};
use flight_core::terrain::hash;
use glam::Vec3;
use std::sync::LazyLock;

/// A picture's size, texels: across the street and along it.
pub const SIZE: [usize; 2] = [512, 1024];

/// The side of a picture of ground without a direction, metres.
pub const SQUARE: f32 = 32.0;

const WHITE: Vec3 = Vec3::new(0.84, 0.84, 0.81);
const GRASS: Vec3 = Vec3::new(0.38, 0.44, 0.24);
const GRAVEL: Vec3 = Vec3::new(0.57, 0.545, 0.49);
const DIRT: Vec3 = Vec3::new(0.42, 0.34, 0.25);
const CONCRETE: Vec3 = Vec3::new(0.58, 0.57, 0.54);

/// How long the pictures of `kind` are, metres: whole numbers of what its
/// dashes and slabs take.
pub fn period(kind: Kind) -> f32 {
    match kind {
        Kind::Highway | Kind::Motorway => 36.0,
        Kind::Country | Kind::Village => 24.0,
        Kind::Lane | Kind::Track => 16.0,
    }
}

/// What gravel and dirt are painted with: the ground's own, as `detail` has them.
static PEBBLES: LazyLock<Vec<f32>> = LazyLock::new(detail::gravel);
static CLODS: LazyLock<Vec<f32>> = LazyLock::new(detail::soil);

/// How far the pictures of `kind` reach either side of its middle, metres.
pub fn reach(kind: Kind) -> f32 {
    kind.half() + BANK[0]
}

/// A picture of the street from above, sRGB, solid where its alpha is over a half.
pub fn picture(kind: Kind, variant: usize) -> Vec<u8> {
    let canvas = Canvas { period: period(kind), seed: (kind as u32 * VARIANTS as u32 + variant as u32) * 16 + 900 };
    let color = |x: f32, y: f32| match kind {
        Kind::Highway => canvas.highway(x, y, variant),
        Kind::Country => canvas.country(x, y, variant),
        Kind::Village => canvas.village(x, y, variant),
        Kind::Lane => canvas.lane(x, y, variant),
        Kind::Track => canvas.track(x, y, variant),
        Kind::Motorway => canvas.motorway(x, y, variant),
    };
    canvas.paint(reach(kind), color, |x, y| canvas.crumbles(x, y, canvas.solid(kind, x, y, variant)))
}

/// How many pictures of ground without a direction there are, and which is
/// gravel, for where only tracks meet. The first `VARIANTS` are asphalt, for the
/// other junctions.
pub const SQUARES: usize = VARIANTS + 1;
pub const GRAVELLED: usize = VARIANTS;

/// The pictures of such ground, `SQUARE` metres a side.
pub fn square(look: usize) -> Vec<u8> {
    let canvas = Canvas { period: SQUARE, seed: ((Kind::ALL.len() * VARIANTS + look) * 16 + 900) as u32 };
    let color = |x: f32, y: f32| if look == GRAVELLED { canvas.gravel(x, y) } else { canvas.asphalt(x, y, look, &[]) };
    canvas.paint(SQUARE * 0.5, color, |_, _| 1.0)
}

/// Whether `v` lies in a band `wide` about `at`.
fn band(v: f32, at: f32, wide: f32) -> bool {
    (v - at).abs() < wide * 0.5
}

/// What a picture is painted with, at x metres right of the street's middle
/// and y along it. It meets itself where the period ends.
struct Canvas {
    period: f32,
    seed: u32,
}

impl Canvas {
    /// The picture that has `color` and `alpha` at each place, `half` metres to
    /// either side.
    fn paint(&self, half: f32, color: impl Fn(f32, f32) -> Vec3, alpha: impl Fn(f32, f32) -> f32) -> Vec<u8> {
        let [width, length] = SIZE;
        let mut pixels = Vec::with_capacity(width * length * 4);
        for row in 0..length {
            for column in 0..width {
                let x = ((column as f32 + 0.5) / width as f32 * 2.0 - 1.0) * half;
                let y = (row as f32 + 0.5) / length as f32 * self.period;
                let grain = hash(column as i32, row as i32, self.seed) - 0.5;
                let color = color(x, y) + Vec3::splat(grain * 0.07);
                pixels.extend(color.clamp(Vec3::ZERO, Vec3::ONE).to_array().map(|v| (v * 255.0).round() as u8));
                pixels.push((alpha(x, y) * 255.0).round() as u8);
            }
        }
        pixels
    }

    /// Smooth noise in -1..1, with bumps about `size` metres wide and `long`
    /// times that along the street.
    fn noise(&self, x: f32, y: f32, size: f32, long: f32, seed: u32) -> f32 {
        let rows = (self.period / (size * long)).round().max(1.0);
        let (u, v) = (x / size, y / self.period * rows);
        let (iu, iv) = (u.floor(), v.floor());
        let ease = |t: f32| t * t * (3.0 - 2.0 * t);
        let (fu, fv) = (ease(u - iu), ease(v - iv));
        let corner = |du: i32, dv: i32| hash(iu as i32 + du, (iv as i32 + dv).rem_euclid(rows as i32), self.seed + seed) * 2.0 - 1.0;
        let near = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * fu;
        let far = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * fu;
        near + (far - near) * fv
    }

    /// Asphalt, its lanes' middles at `lanes`: fresh and dark, worn pale and
    /// cracked, or patched and sealed.
    fn asphalt(&self, x: f32, y: f32, variant: usize, lanes: &[f32]) -> Vec3 {
        let mut tone = [0.22, 0.36, 0.31][variant] + 0.02 * self.noise(x, y, 2.5, 2.0, 1) + 0.015 * self.noise(x, y, 0.4, 1.0, 2);
        // Tyres polish two tracks, and oil drips between them.
        for lane in lanes {
            let off = (x - lane).abs();
            tone += [0.015, -0.03, -0.025][variant] * (-((off - 0.75) / 0.28).powi(2)).exp();
            tone -= 0.02 * (-(off / 0.25).powi(2)).exp();
        }
        // Cracks run where the noise passes through nothing.
        let crack = (self.noise(x, y, 1.7, 2.6, 3) + 0.35 * self.noise(x, y, 0.35, 1.0, 4)).abs();
        match variant {
            1 if crack < 0.018 => tone -= 0.13,
            2 => {
                // A sealed crack is a broad black line; a patch, a darker
                // rectangle with a sealed edge.
                if crack < 0.03 {
                    tone = 0.13;
                }
                let cell = self.period / 6.0;
                let (row, column) = ((y / cell).floor(), (x / 2.2).floor());
                let lot = |seed| hash(column as i32, row as i32, self.seed + seed);
                if lot(5) < 0.3 {
                    let (across, along) = (x - (column + 0.5) * 2.2, y - (row + 0.5) * cell);
                    let edge = (0.5 + 0.5 * lot(6) - across.abs()).min(0.7 + 0.9 * lot(7) - along.abs());
                    if edge > 0.0 {
                        tone = if edge < 0.05 { 0.12 } else { 0.24 + 0.04 * lot(8) };
                    }
                }
            }
            _ => {}
        }
        Vec3::new(tone, tone, tone * 1.02)
    }

    /// `under` with a white line on it, worn through in places on old roads.
    fn painted(&self, x: f32, y: f32, variant: usize, under: Vec3) -> Vec3 {
        let gone = [-1.0, 0.15, 0.0][variant];
        if self.noise(x, y, 0.12, 1.5, 9) < gone - 0.35 {
            return under;
        }
        under.lerp(WHITE, [0.95, 0.72, 0.8][variant])
    }

    /// Whether a dash `long` metres, with gaps of `apart`, covers `y`.
    fn dash(&self, y: f32, long: f32, apart: f32) -> bool {
        y.rem_euclid(long + apart) < long
    }

    /// The height there of one of `detail`'s materials.
    fn height(&self, x: f32, y: f32, heights: &[f32]) -> f32 {
        let size = detail::SIZE as i32;
        let [column, row] = [x, y].map(|v| (v / detail::TILE * size as f32).floor() as i32);
        // As many texels as one of a picture's is long.
        (0..8).map(|i| heights[((row + i / 2).rem_euclid(size) * size + (column + i % 2).rem_euclid(size)) as usize]).sum::<f32>() / 8.0
    }

    /// `color` lying as `heights` does, dark where that is low.
    fn loose(&self, x: f32, y: f32, heights: &[f32], color: Vec3) -> Vec3 {
        color * (0.45 + 1.1 * self.height(x, y, heights)) * (0.95 + 0.08 * self.noise(x, y, 1.6, 2.0, 11))
    }

    fn gravel(&self, x: f32, y: f32) -> Vec3 {
        self.loose(x, y, &PEBBLES, GRAVEL)
    }

    fn dirt(&self, x: f32, y: f32) -> Vec3 {
        self.loose(x, y, &CLODS, DIRT)
    }

    /// How deep `off` lies in a track's rut, up to 1. Its edges wander.
    fn rut(&self, x: f32, y: f32) -> f32 {
        1.0 - ((x.abs() - 0.85).abs() / (0.42 + 0.1 * self.noise(x.signum(), y, 0.8, 1.0, 15))).powi(4).min(1.0)
    }

    /// How much of the ground a street covers there, 0 to 1: all of it where it
    /// is driven on, and less and less past that.
    fn solid(&self, kind: Kind, x: f32, y: f32, variant: usize) -> f32 {
        let off = x.abs();
        let ends = |from: f32, to: f32| 1.0 - (off - from) / (to - from);
        match (kind, variant) {
            (Kind::Track, 0) => ends(1.2, 2.5),
            // Little grows between the ruts either.
            (Kind::Track, 1) => self.rut(x, y).max(0.45 * ends(1.0, 1.9).min(1.0)),
            (Kind::Track, _) => if band(off, 0.85, 0.8) { 1.0 } else { 0.4 * ends(1.2, 1.7).min(1.0) },
            (Kind::Village, _) => ends(kind.half(), reach(kind)),
            // Its edge of setts.
            (Kind::Lane, 0) => ends(kind.half() - 0.15, reach(kind)),
            _ => ends(kind.carriage() + 0.1, reach(kind)),
        }
    }

    /// The alpha of what covers the ground so much, pebble by pebble rather than thinly.
    fn crumbles(&self, x: f32, y: f32, solid: f32) -> f32 {
        let lot = 1.1 - self.height(x, y, &PEBBLES) * 1.2 + 0.2 * self.noise(x, y, 0.6, 1.4, 20) + 0.1 * self.noise(x, y, 0.13, 1.0, 21);
        (0.5 + (solid * 1.3 - 0.15 - lot) * 3.0).clamp(0.0, 1.0)
    }

    fn highway(&self, x: f32, y: f32, variant: usize) -> Vec3 {
        let off = x.abs();
        if off > Kind::Highway.carriage() {
            return self.gravel(x, y);
        }
        // Between the carriageways: concrete, grass, or gravel.
        if off < 1.0 {
            return [CONCRETE, GRASS, GRAVEL][variant] * (0.92 + 0.08 * self.noise(x, y, 0.5, 2.0, 12));
        }
        let road = self.asphalt(x, y, variant, &[-6.85, -3.35, 3.35, 6.85]);
        let marked = band(off, 1.5, 0.2) || band(off, 8.7, 0.2) || (band(off, 5.1, 0.15) && self.dash(y, 6.0, 12.0));
        if marked { self.painted(x, y, variant, road) } else { road }
    }

    /// One way: a margin, two lanes, and the shoulder on the right.
    fn motorway(&self, x: f32, y: f32, variant: usize) -> Vec3 {
        let carriage = Kind::Motorway.carriage();
        if x.abs() > carriage {
            return self.gravel(x, y);
        }
        let road = self.asphalt(x, y, variant, &[-2.75, 0.85]);
        let marked = band(x, -4.6, 0.2) || band(x, 2.7, 0.2) || (band(x, -0.95, 0.15) && self.dash(y, 6.0, 12.0));
        if marked { self.painted(x, y, variant, road) } else { road }
    }

    fn country(&self, x: f32, y: f32, variant: usize) -> Vec3 {
        let edge = Kind::Country.carriage() + 0.08 * self.noise(x.signum(), y, 0.5, 1.0, 13);
        if x.abs() > edge {
            return self.gravel(x, y);
        }
        let road = self.asphalt(x, y, variant, &[-1.6, 1.6]);
        // The oldest never had its edges marked.
        let marked = (band(x, 0.0, 0.12) && self.dash(y, 6.0, 6.0)) || (variant != 2 && band(x.abs(), 3.0, 0.12));
        if marked { self.painted(x, y, variant, road) } else { road }
    }

    fn village(&self, x: f32, y: f32, variant: usize) -> Vec3 {
        let off = x.abs();
        let kerb = Kind::Village.carriage();
        if off > Kind::Village.half() {
            return self.gravel(x, y);
        }
        if off > kerb + 0.15 {
            // The pavement: slabs, asphalt, or bricks.
            return match variant {
                0 => self.paving(off - kerb, y, [0.5, 0.5], Vec3::new(0.60, 0.59, 0.56)),
                1 => self.asphalt(x, y, 1, &[]) * 1.12,
                _ => self.paving(off - kerb, y, [0.25, 0.125], Vec3::new(0.52, 0.40, 0.35)),
            };
        }
        if off > kerb {
            return self.paving(0.075, y, [1.0, 1.0], CONCRETE);
        }
        // A gutter of setts, along the old street's whole width.
        if off > kerb - 0.3 || variant == 2 {
            return self.paving(x, y, [0.16, 0.125], Vec3::new(0.40, 0.39, 0.38));
        }
        let road = self.manhole(x - 1.5, y - self.period * 0.31, self.asphalt(x, y, variant, &[-1.45, 1.45]));
        // Its middle in short dashes, or on the older one places to park.
        let marked = match variant {
            0 => band(x, 0.0, 0.1) && self.dash(y, 3.0, 3.0),
            _ => band(x, 0.8, 0.1) || (x > 0.8 && band(y.rem_euclid(6.0), 3.0, 0.1)),
        };
        if marked { self.painted(x, y, variant, road) } else { road }
    }

    fn lane(&self, x: f32, y: f32, variant: usize) -> Vec3 {
        let off = x.abs();
        let carriage = Kind::Lane.carriage();
        if off > carriage {
            // Setts or gravel beside it.
            return if variant == 0 && off < Kind::Lane.half() { self.paving(off, y, [0.16, 0.125], Vec3::new(0.44, 0.42, 0.40)) } else { self.gravel(x, y) };
        }
        self.manhole(x + 0.6, y - self.period * 0.7, self.asphalt(x, y, variant, &[0.0]))
    }

    fn track(&self, x: f32, y: f32, variant: usize) -> Vec3 {
        let off = x.abs();
        match variant {
            // Gravel all over.
            0 => self.gravel(x, y) * (1.0 - 0.07 * self.rut(x, y)),
            // Two strips of concrete slabs.
            2 if band(off, 0.85, 0.8) => self.paving(off - 0.45, y, [0.8, 2.0], CONCRETE),
            _ => self.dirt(x, y),
        }
    }

    /// Paving of `size` pieces, each course offset by half of one, `color`
    /// but each a shade of its own.
    fn paving(&self, x: f32, y: f32, [across, along]: [f32; 2], color: Vec3) -> Vec3 {
        let row = (y / along).floor();
        let x = x / across + if row as i32 % 2 == 0 { 0.5 } else { 0.0 };
        let (u, v) = ((x - x.floor()) * across, y - row * along);
        let joint = u.min(across - u).min(v).min(along - v);
        if joint < 0.012 {
            return color * 0.62;
        }
        color * (0.9 + 0.16 * hash(x.floor() as i32, row as i32, self.seed + 18))
    }

    /// `under`, or the iron cover that lies about there.
    fn manhole(&self, x: f32, y: f32, under: Vec3) -> Vec3 {
        let off = (x * x + y * y).sqrt();
        match off {
            _ if off > 0.36 => under,
            _ if off > 0.31 => Vec3::splat(0.12),
            _ if (x * 14.0).sin() * (y * 14.0).sin() > 0.0 => Vec3::new(0.27, 0.25, 0.24),
            _ => Vec3::new(0.20, 0.19, 0.18),
        }
    }
}
