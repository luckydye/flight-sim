//! What presses the grass: the wheels of every aircraft, and everyone on foot.
use cheet_renderer::{Press, GRASS_REACH, MAX_PRESSES};
use flight_core::{terrain, FlightSim};
use glam::Vec3;
use std::collections::BTreeMap;

/// How wide someone on foot pushes through, and a wheel's tread, metres.
const STRIDE: f32 = 0.28;
const TREAD: f32 = 0.16;
/// Whatever got further than this since the last frame was put there.
const PLACED: f32 = 5.0;

/// A wheel by its place among all, or someone on foot by their id.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Body {
    Wheel(usize),
    Feet(u32),
}

/// Where everything in the grass was the frame before.
#[derive(Default)]
pub struct Trample {
    before: BTreeMap<Body, Vec3>,
}

impl Trample {
    /// Whether grass can show to an `eye` in the world.
    pub fn grows(eye: Vec3) -> bool {
        eye.y - terrain::ground_height(eye.x, eye.z) < GRASS_REACH
    }

    /// What presses the grass around `eye`, `share` of the way from the last
    /// tick to this one, about `origin`, the renderer's place in the world. The
    /// nearest count where there are more than the renderer takes.
    pub fn presses(&mut self, sim: &FlightSim, share: f32, eye: Vec3, origin: Vec3) -> Vec<Press> {
        let wheels = sim.wheels(share).into_iter().enumerate().map(|(index, at)| (Body::Wheel(index), at, TREAD));
        let people = sim.people(share).into_iter().filter(|person| person.aboard.is_none());
        let feet = people.map(|person| (Body::Feet(person.player.id), person.feet, STRIDE));
        let mut bodies: Vec<_> = wheels.chain(feet).filter(|(_, at, _)| at.distance(eye) < GRASS_REACH).collect();
        bodies.sort_by(|a, b| a.1.distance_squared(eye).total_cmp(&b.1.distance_squared(eye)));
        bodies.truncate(MAX_PRESSES);
        let before = std::mem::replace(&mut self.before, bodies.iter().map(|(body, at, _)| (*body, *at)).collect());
        let press = |(body, at, radius): (Body, Vec3, f32)| {
            let from = before.get(&body).filter(|from| from.distance(at) < PLACED).unwrap_or(&at);
            Press::new((*from - origin).to_array(), (at - origin).to_array(), radius)
        };
        bodies.into_iter().map(press).collect()
    }
}
