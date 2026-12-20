//! On foot: the engine's player, outside the aircraft. cheet-core moves it
//! (its walk, run, jump and crouch, against what it collides with), and
//! steps it out of the seat to a door the way it steps a driver out of a
//! vehicle; here are only the colliders it walks among: the ground around
//! it, as a mesh brush, and the aircraft's fuselage and wing as boxes turned
//! with it.
use cheet_core::{move_player_among, Block, BlockGeometry, BlockShape, Input, Player, DT};
use flight_core::terrain::ground_height;
use glam::{Quat, Vec3};

/// The ground brush reaches this far around the player each way, metres,
/// in cells this wide, and is laid again once they wander half of it off.
const PATCH: f32 = 40.0;
const PATCH_CELL: f32 = 2.0;

/// The aircraft, in its body frame (metres from the centre of gravity, -Z
/// ahead): fuselage and wing as boxes, (centre, half extents).
const AIRFRAME: [(Vec3, Vec3); 2] = [
    (Vec3::new(0.0, -0.12, 1.45), Vec3::new(0.55, 0.77, 3.45)),
    // High enough to walk under, as one can a high wing.
    (Vec3::new(0.0, 0.72, 0.2), Vec3::new(5.5, 0.08, 0.8)),
];
/// The pilot's seat, where their feet are, and the doors either side they
/// step out to and get in by.
const SEAT: Vec3 = Vec3::new(-0.3, -0.75, 0.1);
const EXITS: [Vec3; 2] = [Vec3::new(-1.7, -0.75, 0.1), Vec3::new(1.7, -0.75, 0.1)];
/// How near a door the player's eye must be to climb in.
const DOOR_REACH: f32 = 2.2;

/// Where the aircraft is: its centre of gravity and attitude.
#[derive(Clone, Copy)]
pub struct Airframe {
    pub position: Vec3,
    pub orientation: Quat,
}

impl Airframe {
    fn world(&self, local: Vec3) -> Vec3 {
        self.position + self.orientation * local
    }

    /// The fuselage and wing as mesh brushes, turned as the aircraft is.
    fn blocks(&self) -> Vec<Block> {
        AIRFRAME
            .iter()
            .map(|&(centre, half)| {
                let corner = |i: usize| {
                    let sign = Vec3::new(
                        if i & 1 == 0 { -1.0 } else { 1.0 },
                        if i & 2 == 0 { -1.0 } else { 1.0 },
                        if i & 4 == 0 { -1.0 } else { 1.0 },
                    );
                    self.world(centre + half * sign).to_array()
                };
                // Outward, counter-clockwise: -x, +x, -y, +y, -z, +z.
                let triangles = vec![
                    [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5],
                    [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                    [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6],
                ];
                let geometry = BlockGeometry { vertices: (0..8).map(corner).collect(), triangles };
                Block { shape: BlockShape::mesh(geometry), color: [0.0; 3], material: 0, destructible: None }
            })
            .collect()
    }
}

/// What the keys and mouse ask of the player this frame.
#[derive(Clone, Copy, Default)]
pub struct Stride {
    pub forward: f32,
    pub strafe: f32,
    /// The view's yaw and pitch, as the app keeps them: yaw about +Y from -Z.
    pub yaw: f32,
    pub pitch: f32,
    pub jump: bool,
    pub walk: bool,
    pub crouch: bool,
}

pub struct Walker {
    pub player: Player,
    ground: Block,
    /// Where the ground brush is centred.
    patch: Vec3,
    seq: u32,
    /// Time not yet stepped, seconds.
    owed: f32,
}

impl Walker {
    /// Steps the pilot out of the aircraft to the first door they can reach,
    /// as the engine steps a driver out; `None` where neither is clear.
    pub fn step_out(aircraft: &Airframe, yaw: f32) -> Option<Self> {
        let from = aircraft.world(SEAT);
        let ground = ground_patch(from);
        let mut player = Player::on_foot(0, from.to_array());
        let exits = EXITS.map(|exit| aircraft.world(exit).to_array());
        let walls = [ground.clone()];
        if !cheet_core::vehicle::leave_to(&mut player, from.to_array(), &exits, &walls, &[]) {
            return None;
        }
        player.yaw = -yaw;
        Some(Self { player, ground, patch: from, seq: 0, owed: 0.0 })
    }

    /// Moves the player `dt` seconds on, in the engine's fixed ticks.
    pub fn step(&mut self, dt: f32, stride: Stride, aircraft: &Airframe) {
        let feet = Vec3::from_array(self.player.pos);
        if (feet - self.patch).with_y(0.0).length() > PATCH * 0.5 {
            self.ground = ground_patch(feet);
            self.patch = feet;
        }
        let bodies = aircraft.blocks();
        self.owed = (self.owed + dt).min(0.25);
        while self.owed >= DT {
            self.owed -= DT;
            self.seq = self.seq.wrapping_add(1);
            let input = Input {
                seq: self.seq,
                forward: stride.forward,
                strafe: stride.strafe,
                // The engine's yaw turns the other way: forward is
                // (sin yaw, 0, -cos yaw).
                yaw: -stride.yaw,
                pitch: stride.pitch,
                jump: stride.jump,
                walk: stride.walk,
                crouch: stride.crouch,
                ..Input::default()
            };
            move_player_among(&mut self.player, input, std::slice::from_ref(&self.ground), &bodies, &[]);
            // Off the edge of the world, or through it: back onto it.
            let p = self.player.pos;
            let floor = ground_height(p[0], p[2]);
            if p[1] < floor - 2.0 {
                self.player.pos[1] = floor;
                self.player.vel = [0.0; 3];
            }
        }
    }

    pub fn eye(&self) -> Vec3 {
        Vec3::from_array(self.player.eye())
    }

    /// Whether the player stands at a door, near enough to climb in.
    pub fn at_door(&self, aircraft: &Airframe) -> bool {
        let eye = self.eye();
        EXITS.iter().any(|&exit| {
            let door = aircraft.world(Vec3::new(exit.x * 0.5, SEAT.y + 0.9, exit.z));
            door.distance(eye) < DOOR_REACH
        })
    }
}

/// The ground around `at` as one mesh brush.
fn ground_patch(at: Vec3) -> Block {
    let n = (2.0 * PATCH / PATCH_CELL) as u32;
    let (x0, z0) = ((at.x / PATCH_CELL).round() * PATCH_CELL - PATCH, (at.z / PATCH_CELL).round() * PATCH_CELL - PATCH);
    let mut vertices = Vec::with_capacity(((n + 1) * (n + 1)) as usize);
    for r in 0..=n {
        for c in 0..=n {
            let (x, z) = (x0 + c as f32 * PATCH_CELL, z0 + r as f32 * PATCH_CELL);
            vertices.push([x, ground_height(x, z), z]);
        }
    }
    let mut triangles = Vec::with_capacity((n * n * 2) as usize);
    for r in 0..n {
        for c in 0..n {
            let i = r * (n + 1) + c;
            // Counter-clockwise from above: facing up.
            triangles.push([i, i + n + 1, i + n + 2]);
            triangles.push([i, i + n + 2, i + 1]);
        }
    }
    Block { shape: BlockShape::mesh(BlockGeometry { vertices, triangles }), color: [0.0; 3], material: 0, destructible: None }
}
