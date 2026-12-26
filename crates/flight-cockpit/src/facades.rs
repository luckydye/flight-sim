//! What buildings are covered with, painted here: walls with a window to each
//! cell and a floor to each row, the lowest on the ground, and what repeats over
//! boards, plaster and roofs. Each is a map of its colour, nearly white where a
//! building's own is to show, of its relief, of how it shines, and of the light in
//! its windows. Further off they blur as the renderer's mip levels do.
use crate::detail;
use cheet_renderer::{Material, TextureData};
use flight_core::terrain::{hash, smoothstep};
use glam::{Vec2, Vec3};
use std::sync::LazyLock;

/// What the maps show; walls are in the order of `flight_core::scenery::Use`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cover {
    House,
    Apartment,
    OldTown,
    Office,
    Hall,
    Boards,
    Plaster,
    Tiles,
    Metal,
    Gravel,
}

impl Cover {
    pub const ALL: [Self; 10] =
        [Self::House, Self::Apartment, Self::OldTown, Self::Office, Self::Hall, Self::Boards, Self::Plaster, Self::Tiles, Self::Metal, Self::Gravel];

    /// A window's cell on such a wall: how wide and how high it is, metres. None
    /// on what has no windows.
    pub fn cell(self) -> Option<[f32; 2]> {
        match self {
            Self::House => Some([3.0, 2.8]),
            Self::Apartment => Some([3.2, 2.9]),
            Self::OldTown => Some([2.5, 3.5]),
            Self::Office => Some([3.2, 3.4]),
            Self::Hall => Some([5.0, 5.0]),
            _ => None,
        }
    }

    /// How much a map shows, metres.
    pub fn size(self) -> [f32; 2] {
        match (self, self.cell()) {
            (_, Some([wide, high])) => [wide * COLUMNS as f32, high * ROWS as f32],
            (Self::Tiles | Self::Metal, None) => [12.0, 6.0],
            _ => [2.0 * detail::TILE, detail::TILE],
        }
    }
}

/// How many windows a wall's map has side by side, and how many floors.
pub const COLUMNS: usize = 8;
pub const ROWS: usize = 4;
/// Where an apartment block's balconies are: from these columns on, two wide.
pub const BALCONIES: [usize; 2] = [1, 5];

/// The maps' sizes, texels: the colour's, that of the relief and the shine, and
/// that of the light.
const COLOR: [usize; 2] = [2048, 1024];
const RELIEF: [usize; 2] = [1024, 512];
const LIGHT: [usize; 2] = [512, 256];
/// How bright a lit window is, next to what the street lamps are measured in.
const LIT: [f32; 3] = [0.012, 0.0085, 0.005];

const PLASTER: Vec3 = Vec3::new(0.95, 0.95, 0.94);
const FRAME: Vec3 = Vec3::new(0.92, 0.92, 0.90);
const STONE: Vec3 = Vec3::new(0.70, 0.69, 0.66);
const GLASS: Vec3 = Vec3::new(0.20, 0.23, 0.26);

/// A cover's maps, RGBA.
pub struct Maps {
    pub color: Vec<u8>,
    pub normal: Vec<u8>,
    /// Occlusion, roughness, metalness.
    pub shine: Vec<u8>,
    pub light: Vec<u8>,
}

/// Every cover's, each on a thread of its own.
pub fn maps() -> Vec<Maps> {
    std::thread::scope(|scope| {
        let painting = Cover::ALL.map(|cover| scope.spawn(move || cover.maps()));
        painting.into_iter().map(|maps| maps.join().expect("a cover is painted")).collect()
    })
}

/// The covers' materials, as in `Cover::ALL`: with their maps, or without for
/// what shares them.
pub fn materials(maps: Option<&[Maps]>) -> Vec<Material<'_>> {
    fn map(pixels: &[u8], [width, height]: [usize; 2]) -> Option<TextureData<'_>> {
        Some(TextureData { width: width as u32, height: height as u32, pixels })
    }
    (0..Cover::ALL.len())
        .map(|i| Material {
            // What the maps say is multiplied by these.
            roughness: 1.0,
            metallic: 1.0,
            emissive: LIT,
            double_sided: false,
            textures: maps.map_or([None; 5], |maps| {
                let Maps { color, normal, shine, light } = &maps[i];
                [map(color, COLOR), map(normal, RELIEF), None, map(shine, RELIEF), map(light, LIGHT)]
            }),
            ..Default::default()
        })
        .collect()
}

/// What is at a place of a wall.
#[derive(Clone, Copy)]
struct Spot {
    color: Vec3,
    /// How far it stands out from the wall, metres.
    height: f32,
    rough: f32,
    metal: f32,
    /// The share of the sky that reaches it.
    open: f32,
    lit: f32,
}

impl Spot {
    fn new(color: Vec3, height: f32) -> Self {
        Self { color, height, rough: 0.92, metal: 0.0, open: 1.0, lit: 0.0 }
    }

    /// In as little light as `open` says.
    fn shaded(self, open: f32) -> Self {
        Self { color: self.color * (0.55 + 0.45 * open), open: self.open * open, ..self }
    }
}

/// One window's place on a wall: its column and its floor, 0 on the ground,
/// what is random about it, and a place in it, metres right of its middle and
/// over its floor.
struct Cell {
    column: usize,
    floor: usize,
    /// Whether someone lives there, who hangs up curtains.
    lived: bool,
    seed: u32,
    x: f32,
    y: f32,
}

/// How far inside a rectangle of `size` about `middle` a place `at` lies.
fn within(at: [f32; 2], middle: [f32; 2], size: [f32; 2]) -> f32 {
    (size[0] * 0.5 - (at[0] - middle[0]).abs()).min(size[1] * 0.5 - (at[1] - middle[1]).abs())
}

impl Cell {
    fn lot(&self, n: u32) -> f32 {
        hash(self.column as i32, self.floor as i32, self.seed + n)
    }

    fn within(&self, middle: [f32; 2], size: [f32; 2]) -> f32 {
        within([self.x, self.y], middle, size)
    }

    /// A window of `size` standing on `sill`, set into the wall, its glass in
    /// `panes`; none past its edges.
    fn window(&self, x: f32, sill: f32, size: [f32; 2], panes: [usize; 2], frame: Vec3) -> Option<Spot> {
        let [wide, high] = size;
        let inside = self.within([x, sill + high * 0.5], size);
        if inside < 0.0 {
            return None;
        }
        let (across, up) = ((self.x - x) / wide + 0.5, (self.y - sill) / high);
        let bar = |at: f32, count: usize, long: f32| {
            let nearest = (at * count as f32).round();
            if nearest < 0.5 || nearest > count as f32 - 0.5 { f32::INFINITY } else { (at - nearest / count as f32).abs() * long }
        };
        // The wall over it keeps the sky off its upper part.
        let open = 0.45 + 0.55 * smoothstep(0.0, 0.35, (1.0 - up) * high);
        if inside < 0.06 || bar(across, panes[0], wide) < 0.035 || bar(up, panes[1], high) < 0.025 {
            return Some(Spot { rough: 0.5, ..Spot::new(frame, -0.10) }.shaded(open));
        }
        // Behind it a dark room, or curtains, or a blind part of the way down.
        let curtain = 0.5 - (across - 0.5).abs();
        let behind = match self.lot(1) {
            lot if self.lived && lot < 0.45 && curtain < 0.12 + 0.22 * self.lot(2) => 0.40 + 0.06 * (across * 90.0).sin(),
            lot if self.lived && (0.45..0.6).contains(&lot) => 0.42,
            _ => 0.03 * (1.0 - up),
        };
        let lit = if self.lot(3) < 0.32 { 0.45 + 0.55 * behind / 0.46 } else { 0.0 };
        Some(Spot { rough: 0.07, lit, ..Spot::new(GLASS + Vec3::splat(behind), -0.13) }.shaded(open))
    }

    /// The board under a window, and how it keeps the rain off the wall.
    fn sill(&self, x: f32, sill: f32, wide: f32, wall: Spot) -> Spot {
        if self.within([x, sill - 0.03], [wide + 0.16, 0.06]) > 0.0 {
            return Spot { rough: 0.6, ..Spot::new(STONE * 1.12, 0.05) };
        }
        let under = sill - 0.06 - self.y;
        if under > 0.0 && (self.x - x).abs() < wide * 0.5 + 0.08 {
            return wall.shaded(0.7 + 0.3 * smoothstep(0.0, 0.16, under));
        }
        wall
    }

    /// A leaf of a door, of two or one, with `panels`.
    fn door(&self, x: f32, size: [f32; 2], leaves: usize, color: Vec3) -> Option<Spot> {
        let inside = self.within([x, size[1] * 0.5], size);
        if inside < 0.0 {
            return None;
        }
        let across = ((self.x - x) / size[0] + 0.5) * leaves as f32;
        let part = within([across.fract() * size[0] / leaves as f32, self.y], [size[0] / leaves as f32 * 0.5, size[1] * 0.5], [size[0] / leaves as f32, size[1]]);
        let panel = part > 0.14 && (self.y - 0.9).abs() > 0.07;
        let open = 0.5 + 0.5 * smoothstep(0.0, 0.4, size[1] - self.y);
        Some(match () {
            _ if part < 0.012 => Spot::new(color * 0.3, -0.16),
            _ if panel => Spot { rough: 0.55, ..Spot::new(color * 0.86, -0.15) },
            _ => Spot { rough: 0.55, ..Spot::new(color, -0.12) },
        }
        .shaded(open))
    }

    /// Shutters folded open on both sides of a window.
    fn shutters(&self, sill: f32, [wide, high]: [f32; 2], color: Vec3) -> Option<Spot> {
        let leaf = wide * 0.5;
        let middle = (wide + leaf) * 0.5 + 0.09;
        let inside = within([self.x.abs(), self.y], [middle, sill + high * 0.5], [leaf, high]);
        if inside < 0.0 {
            return None;
        }
        let slat = (self.y / 0.07).fract();
        let framed = inside < 0.055 || (self.y - sill - high * 0.5).abs() < 0.035;
        Some(Spot { rough: 0.7, ..if framed { Spot::new(color, 0.05) } else { Spot::new(color * (0.6 + 0.35 * slat), 0.02 + 0.02 * slat) } })
    }

    fn house(&self, wall: Spot) -> Spot {
        const WOOD: Vec3 = Vec3::new(0.46, 0.31, 0.20);
        const GREEN: Vec3 = Vec3::new(0.24, 0.36, 0.27);
        let (sill, size) = (0.95, [1.15, 1.3]);
        match (self.floor, self.column) {
            (0, 3) => {
                if let Some(door) = self.door(-0.3, [1.05, 2.1], 1, WOOD).or_else(|| self.window(0.75, 1.0, [0.55, 1.1], [1, 1], FRAME)) {
                    return door;
                }
                surround(self.within([-0.3, 1.05], [1.05, 2.1]), 0.12, wall)
            }
            // The way to the garden.
            (0, 6) => self.window(0.0, 0.08, [2.0, 2.1], [2, 1], FRAME).unwrap_or(wall),
            (_, 5) => self.window(0.0, 1.3, [0.8, 0.9], [1, 1], FRAME).unwrap_or_else(|| self.sill(0.0, 1.3, 0.8, wall)),
            _ => {
                self.window(0.0, sill, size, [2, 1], FRAME)
                    .or_else(|| (self.floor > 0 || self.column < 3).then(|| self.shutters(sill, size, GREEN)).flatten())
                    .unwrap_or_else(|| surround(self.within([0.0, sill + size[1] * 0.5], size), 0.09, self.sill(0.0, sill, size[0], wall)))
            }
        }
    }

    fn apartment(&self, wall: Spot) -> Spot {
        const DARK: Vec3 = Vec3::new(0.34, 0.36, 0.38);
        let balcony = BALCONIES.iter().any(|&from| self.column == from || self.column == from + 1);
        match (self.floor, self.column) {
            (0, 3) => self.window(0.0, 0.0, [2.2, 2.35], [2, 1], DARK).unwrap_or_else(|| surround(self.within([0.0, 1.17], [2.2, 2.35]), 0.15, wall)),
            (1.., _) if balcony => self.window(0.0, 0.05, [2.0, 2.2], [2, 1], FRAME).unwrap_or(wall),
            (_, 0 | 4) => self.window(0.0, 1.2, [0.9, 1.1], [1, 1], FRAME).unwrap_or_else(|| self.sill(0.0, 1.2, 0.9, wall)),
            _ => {
                let (sill, size) = (0.9, [1.75, 1.4]);
                // A roller blind, down as far as someone left it.
                let blind = if self.lot(5) < 0.35 { size[1] * self.lot(6) } else { 0.0 };
                if self.within([0.0, sill + size[1] - blind * 0.5], [size[0] - 0.08, blind]) > 0.0 {
                    return Spot { rough: 0.6, ..Spot::new(Vec3::splat(0.74 + 0.08 * (self.y / 0.05).fract()), -0.08) };
                }
                self.window(0.0, sill, size, [2, 1], FRAME).unwrap_or_else(|| self.sill(0.0, sill, size[0], wall))
            }
        }
    }

    fn old_town(&self, wall: Spot, [_, high]: [f32; 2]) -> Spot {
        const PAINTED: [Vec3; 3] = [Vec3::new(0.22, 0.30, 0.26), Vec3::new(0.33, 0.20, 0.16), Vec3::new(0.24, 0.25, 0.28)];
        if self.floor == 0 {
            // Shops, between piers of stone.
            let joint = (self.y / 0.45).fract().min(1.0 - (self.y / 0.45).fract()) * 0.45;
            let pier = Spot::new(STONE * if joint < 0.018 { 0.72 } else { 1.0 } * wall.color.x / PLASTER.x, if joint < 0.018 { 0.03 } else { 0.06 });
            let color = PAINTED[self.column % 3];
            if self.y > high - 0.3 {
                return course(self.y - (high - 0.3), wall);
            }
            return if self.column % 4 == 3 {
                self.door(0.0, [1.5, 2.7], 2, PAINTED[1]).unwrap_or(pier)
            } else if self.within([0.0, 2.75], [2.0, 0.4]) > 0.0 {
                Spot { rough: 0.6, ..Spot::new(color, 0.02) }
            } else {
                self.window(0.0, 0.35, [2.0, 2.2], [2, 1], color).unwrap_or(pier)
            };
        }
        let (sill, size) = (0.85, [1.1, 1.95]);
        // A moulding over it, on the first floor the broadest.
        let over = self.y - sill - size[1] - 0.16;
        let deep = if self.floor == 1 { 0.2 } else { 0.11 };
        if (0.0..deep).contains(&over) && self.x.abs() < size[0] * 0.5 + 0.12 + over * 0.6 {
            return Spot::new(PLASTER * if over < 0.03 { 0.7 } else { 1.0 }, 0.05 + over * 0.5);
        }
        if self.y > high - 0.14 && self.floor == 1 {
            return course(self.y - (high - 0.14), wall);
        }
        self.window(0.0, sill, size, [2, 3], FRAME)
            .unwrap_or_else(|| surround(self.within([0.0, sill + size[1] * 0.5], size), 0.15, self.sill(0.0, sill, size[0], wall)))
    }

    fn office(&self, wall: Spot, [wide, _]: [f32; 2]) -> Spot {
        const METAL: Vec3 = Vec3::new(0.50, 0.52, 0.54);
        let glazed = |sill, high| self.window(0.0, sill, [wide + 0.14, high], [3, 1], METAL);
        match (self.floor, self.column) {
            (0, 3) => self.window(0.0, 0.0, [2.4, 2.5], [2, 1], METAL).unwrap_or(wall),
            (0, _) => glazed(0.4, 2.5).unwrap_or(wall),
            _ => {
                // Panels between the bands, with a joint at every mullion.
                let joint = (wide * 0.5 - self.x.abs()).min((self.y - 0.45).abs());
                glazed(0.95, 1.85).unwrap_or(if joint < 0.012 { Spot::new(wall.color * 0.6, -0.02) } else { Spot { rough: 0.6, ..wall } })
            }
        }
    }

    /// Of ribbed sheets, with gates, and glass high up.
    fn hall(&self, [wide, _]: [f32; 2]) -> Spot {
        const GATE: Vec3 = Vec3::new(0.62, 0.65, 0.68);
        const DARK: Vec3 = Vec3::new(0.35, 0.37, 0.40);
        let rib = ((self.x + wide * 0.5) / 0.25).fract();
        let rise = smoothstep(0.0, 0.18, rib) * (1.0 - smoothstep(0.5, 0.68, rib));
        let sheet = Spot { rough: 0.5, ..Spot::new(PLASTER * (0.88 + 0.08 * rise), 0.035 * rise) };
        match (self.floor, self.column) {
            (0, 2 | 6) => {
                let inside = self.within([0.0, 2.0], [3.8, 4.0]);
                if inside > 0.0 {
                    let slat = (self.y / 0.5).fract();
                    return Spot { rough: 0.5, ..Spot::new(GATE * if slat < 0.05 { 0.6 } else { 1.0 }, -0.15) }.shaded(0.5 + 0.5 * smoothstep(0.0, 0.5, 4.0 - self.y));
                }
                if inside > -0.14 { Spot::new(DARK, 0.03) } else { sheet }
            }
            (0, 4) => self.door(0.0, [1.0, 2.1], 1, DARK).unwrap_or(sheet),
            (_, 1 | 3 | 5 | 7) => self.window(0.0, 3.2, [wide - 0.6, 1.1], [4, 1], DARK).unwrap_or(sheet),
            _ => sheet,
        }
    }
}

/// `wall`, or the raised frame around an opening whose edge is `-inside` away.
fn surround(inside: f32, wide: f32, wall: Spot) -> Spot {
    if inside > -wide { Spot::new(PLASTER * 1.02, 0.025) } else { wall.shaded(0.85 + 0.15 * smoothstep(0.0, 0.05, -inside - wide)) }
}

/// A moulding along the wall, `up` from its lower edge.
fn course(up: f32, wall: Spot) -> Spot {
    Spot::new(PLASTER * if up < 0.03 { 0.75 } else { 1.0 }, wall.height + 0.05 + up * 0.2)
}

static PEBBLES: LazyLock<Vec<f32>> = LazyLock::new(detail::gravel);

impl Cover {
    /// What is at `at`, metres from the maps' lower left corner.
    fn spot(self, at: Vec2) -> Spot {
        let seed = 1_500 + self as u32 * 50;
        // Smooth noise in -1..1 of so many bumps along each side, which meets itself.
        let noise = |cells: [i32; 2], n: u32| {
            let place = at / Vec2::from(self.size()) * Vec2::new(cells[0] as f32, cells[1] as f32);
            let (cell, part) = (place.floor().as_ivec2(), place - place.floor());
            let part = part * part * (3.0 - 2.0 * part);
            let corner = |dx: i32, dy: i32| hash((cell.x + dx).rem_euclid(cells[0]), (cell.y + dy).rem_euclid(cells[1]), seed + n);
            let along = |dy: i32| corner(0, dy) + (corner(1, dy) - corner(0, dy)) * part.x;
            (along(0) + (along(1) - along(0)) * part.y) * 2.0 - 1.0
        };
        let grain = noise([460, 230], 1);
        let plaster = Spot::new(PLASTER * (0.985 + 0.012 * noise([9, 5], 2) + 0.012 * noise([60, 11], 3) + 0.012 * grain), 0.0006 * grain);
        if let Some(size) = self.cell() {
            let place = at / Vec2::from(size);
            let (column, floor) = (place.x as usize % COLUMNS, place.y as usize % ROWS);
            let lived = matches!(self, Self::House | Self::Apartment) || self == Self::OldTown && floor > 0;
            let cell = Cell { column, floor, lived, seed: seed + 10, x: (place.x.fract() - 0.5) * size[0], y: place.y.fract() * size[1] };
            // Splashed by the rain, the foot of a wall is darker.
            let foot = if floor == 0 { 1.0 - smoothstep(0.1, 0.7, cell.y + 0.15 * noise([50, 20], 4)) } else { 0.0 };
            let wall = Spot { color: plaster.color * (1.0 - 0.16 * foot), ..plaster };
            return match self {
                Self::House => cell.house(wall),
                Self::Apartment => cell.apartment(wall),
                Self::OldTown => cell.old_town(wall, size),
                Self::Office => cell.office(wall, size),
                _ => cell.hall(size),
            };
        }
        match self {
            Self::Boards => {
                let board = (at.x / 0.16).floor();
                let part = at.x / 0.16 - board;
                let edge = part.min(1.0 - part) * 0.16;
                let tone = 0.80 + 0.17 * hash(board as i32, 0, seed) + 0.05 * noise([400, 8], 5) + 0.03 * noise([160, 3], 6);
                if edge < 0.007 { Spot::new(PLASTER * 0.35, -0.012) } else { Spot { rough: 0.8, ..Spot::new(PLASTER * tone, 0.0) } }
            }
            Self::Tiles => {
                // Pantiles: courses that lie on those below, each tile a wave.
                let (wide, high) = (0.3, 1.0 / 3.0);
                let [column, course] = [(at.x / wide).floor(), (at.y / high).floor()];
                let (x, y) = (at.x / wide - column, at.y / high - course);
                let own = hash(column as i32, course as i32, seed);
                let wave = (0.5 - 0.5 * (x * std::f32::consts::TAU).cos()).powf(0.7);
                let lap = smoothstep(0.0, 0.10, y);
                let moss = smoothstep(0.35, 0.9, noise([14, 8], 7) + 0.4 * noise([90, 45], 8));
                let tone = (0.86 + 0.14 * (own - 0.5) + 0.05 * noise([5, 3], 9)) * (0.62 + 0.38 * lap) * (0.72 + 0.28 * wave) * 1.13;
                let color = (Vec3::splat(tone)).lerp(Vec3::new(0.62, 0.64, 0.56) * tone, 0.22 * moss);
                Spot { rough: 0.8, open: 0.6 + 0.4 * lap * wave, ..Spot::new(color, 0.045 * wave + 0.03 * (1.0 - y)) }
            }
            Self::Metal => {
                let seam = (at.x / 0.5).fract();
                let edge = seam.min(1.0 - seam) * 0.5;
                let sheet = hash((at.x / 0.5).floor() as i32, 0, seed);
                let tone = 0.90 + 0.07 * (sheet - 0.5) + 0.03 * noise([24, 4], 10) + 0.03 * noise([120, 5], 11);
                let color = Vec3::splat(tone * if (0.014..0.03).contains(&edge) { 0.8 } else { 1.0 });
                Spot { rough: 0.42 + 0.06 * noise([20, 10], 12), metal: 0.25, ..Spot::new(color, if edge < 0.014 { 0.03 } else { 0.0 }) }
            }
            Self::Gravel => {
                let texel = |v: f32| (v / detail::TILE * detail::SIZE as f32) as usize % detail::SIZE;
                let height = PEBBLES[texel(at.y) * detail::SIZE + texel(at.x)];
                let tone = 0.62 + 0.5 * height + 0.06 * noise([7, 4], 13) + 0.05 * noise([22, 11], 14);
                Spot { rough: 0.95, ..Spot::new(Vec3::splat(tone), 0.02 * height) }
            }
            _ => plaster,
        }
    }

    fn maps(self) -> Maps {
        let [wide, high] = self.size();
        let each = |[columns, rows]: [usize; 2], texel: &dyn Fn(Vec2) -> [f32; 4]| {
            let mut pixels = Vec::with_capacity(columns * rows * 4);
            for i in 0..columns * rows {
                let at = Vec2::new(((i % columns) as f32 + 0.5) / columns as f32 * wide, (1.0 - ((i / columns) as f32 + 0.5) / rows as f32) * high);
                pixels.extend(texel(at).map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8));
            }
            pixels
        };
        // How far apart the relief is measured, metres.
        let step = Vec2::new(wide / RELIEF[0] as f32, high / RELIEF[1] as f32);
        let height = |x: f32, y: f32| self.spot(Vec2::new(x.rem_euclid(wide), y.rem_euclid(high))).height;
        Maps {
            color: each(COLOR, &|at| self.spot(at).color.extend(1.0).to_array()),
            normal: each(RELIEF, &|at| {
                let slope = |by: Vec2| (height(at.x - by.x, at.y - by.y) - height(at.x + by.x, at.y + by.y)) / (2.0 * by.length());
                let normal = Vec3::new(slope(Vec2::new(step.x, 0.0)), slope(Vec2::new(0.0, step.y)), 1.0).normalize();
                (normal * 0.5 + 0.5).extend(1.0).to_array()
            }),
            shine: each(RELIEF, &|at| {
                let Spot { open, rough, metal, .. } = self.spot(at);
                [open, rough, metal, 1.0]
            }),
            light: each(LIGHT, &|at| [self.spot(at).lit; 4]),
        }
    }
}
