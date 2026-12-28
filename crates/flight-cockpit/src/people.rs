//! The people in the game, drawn as cheet's soldier until there is a pilot's
//! model: seated in their aircraft or on their feet, their hands empty.
use crate::assets::next_mesh_id;
use crate::geometry::SEAT_EYES;
use cheet_renderer::Renderer;
use cheet_scene::soldiers::{Pose, Seated, Soldiers};
use cheet_scene::Assets;
use flight_core::{files, Person};
use glam::Vec3;
use std::path::Path;
use std::rc::Rc;

/// Where a seated body's origin lies from its seat's eye, which puts its head
/// there.
const SEAT: Vec3 = Vec3::new(0.0, -0.87, 0.05);

/// Where this screen's own pilot is seen from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum View {
    /// Their seat: nothing of them is drawn.
    Seat,
    /// Their own eyes, on foot and looking `yaw`: their legs are drawn, and
    /// their shadow.
    Foot { yaw: f32 },
    /// Outside, by the free camera: they are drawn like anyone.
    Outside,
}

pub struct People {
    soldiers: Soldiers,
}

impl People {
    pub fn load_from_dir(dir: &Path, renderer: &mut Renderer) -> Result<Self, String> {
        let mesh = Assets::with_reader(dir, Rc::new(files::read)).mesh("soldier")?;
        let file = dir.join("soldier.animation.json");
        let graph = files::read(&file)?;
        let graph = serde_json::from_slice(&graph).map_err(|e| format!("{}: {e}", file.display()))?;
        let model = mesh.model.as_ref().ok_or("the soldier is not articulated")?;
        let mut parts = Vec::new();
        for (node, skin, part) in mesh.parts()? {
            let id = next_mesh_id();
            renderer.set_instance_mesh(id, part.upload(renderer)?)?;
            if let Some(skin) = skin {
                renderer.set_mesh_skin(id, &part.skin, model.skins[skin].joints.len())?;
            }
            parts.push([node as u32, id, skin.map_or(0, |skin| skin as u32 + 1)]);
        }
        Ok(Self { soldiers: Soldiers::new(&mesh, graph, &parts)? })
    }

    /// Draws `people` at `time`, `share` of a tick past the last, about
    /// `origin`, the renderer's place in the world. `own` is this screen's
    /// pilot, seen as `view` has them.
    pub fn draw(&mut self, renderer: &mut Renderer, people: &[Person], own: u32, view: View, origin: Vec3, time: f32, share: f32) -> Result<(), String> {
        let poses: Vec<Pose> = people
            .iter()
            .filter(|person| person.player.id != own || view != View::Seat)
            .map(|person| {
                let looking = match view {
                    View::Foot { yaw } if person.player.id == own => Some(yaw),
                    _ => None,
                };
                let seat = person.aboard.map(|(seat, position, orientation)| Seated {
                    pos: (position + orientation * (SEAT_EYES[seat] + SEAT)).to_array(),
                    rot: orientation.to_array(),
                    driving: seat == 0,
                });
                Pose {
                    player: &person.player,
                    pos: seat.map_or(person.feet.to_array(), |seat| seat.pos),
                    yaw: looking.unwrap_or(person.player.yaw),
                    pitch: person.player.pitch,
                    time,
                    fraction: share,
                    first_person: looking.is_some(),
                    seat,
                    hidden: false,
                    armed: false,
                    emit: false,
                }
            })
            .collect();
        self.soldiers.draw(renderer, &poses, &[], origin.to_array()).map(|_| ())
    }
}
