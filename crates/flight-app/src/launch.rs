//! What a flight starts with: chosen in the menu and kept for the next time,
//! or given as arguments.
use crate::photo;
use flight_core::files;
use serde_json::{json, Value};
use std::path::Path;

/// Where the menu's choices are kept, beside `assets`.
const SETTINGS: &str = "settings.json";
const PLACES: &str = "assets/terrain";
/// The room server everyone meets on unless told otherwise.
const SERVER: &str = "wss://flight-sim.tim-h4vlicek.workers.dev";

#[derive(Clone, Debug, PartialEq)]
pub struct Flight {
    /// A folder of assets/terrain.
    pub place: String,
    /// In a room of `server`'s rather than alone.
    pub together: bool,
    pub name: String,
    pub room: String,
    pub server: String,
    /// The engine idles already. Online it never does.
    pub running: bool,
    /// Local solar time, hours.
    pub hour: f32,
    pub headset: bool,
}

/// Somewhere to fly.
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub folder: String,
    pub name: String,
}

/// What follows the program's name on the command line.
#[cfg(not(target_arch = "wasm32"))]
pub fn arguments() -> Vec<String> {
    std::env::args().skip(1).collect()
}

/// What the program kept under `name`, if it did.
#[cfg(not(target_arch = "wasm32"))]
fn kept(name: &str) -> Result<Option<String>, String> {
    if !Path::new(name).exists() {
        return Ok(None);
    }
    std::fs::read_to_string(name).map(Some).map_err(|e| format!("{name}: {e}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn keep(name: &str, text: &str) -> Result<(), String> {
    std::fs::write(name, text).map_err(|e| format!("{name}: {e}"))
}

#[cfg(target_arch = "wasm32")]
pub use crate::web::{arguments, keep, kept};

/// The flight to start with, and whether the menu is to ask about it: it is
/// where no arguments say.
pub fn chosen() -> Result<(Flight, bool), String> {
    let ask = arguments().is_empty();
    Ok((if ask { Flight::load(&places()?)? } else { Flight::from_args()? }, ask))
}

/// The value after `flag` on the command line.
pub fn argument(flag: &str) -> Option<String> {
    arguments().into_iter().skip_while(|a| a != flag).nth(1)
}

pub fn has_argument(flag: &str) -> bool {
    arguments().iter().any(|a| a == flag)
}

/// The places there is terrain for.
pub fn places() -> Result<Vec<Place>, String> {
    let mut places = Vec::new();
    for folder in files::list(Path::new(PLACES))? {
        let file = folder.join("place.json");
        if !files::exists(&file) {
            continue;
        }
        let info: Value = serde_json::from_slice(&files::read(&file)?).map_err(|e| format!("{}: {e}", file.display()))?;
        let name = info["name"].as_str().ok_or(format!("{}: no name", file.display()))?.to_owned();
        let folder = file.parent().and_then(|dir| dir.file_name()).and_then(|dir| dir.to_str()).ok_or("a place's folder has no name")?;
        places.push(Place { folder: folder.to_owned(), name });
    }
    places.sort_by(|a, b| a.name.cmp(&b.name));
    if places.is_empty() {
        return Err(format!("{PLACES}: there is no place to fly (run tools/fetch_terrain.py)"));
    }
    Ok(places)
}

impl Flight {
    pub fn from_args() -> Result<Self, String> {
        let server = argument("--join");
        Ok(Self {
            place: argument("--place").ok_or(format!("--place takes a folder of {PLACES} to fly over"))?,
            together: server.is_some(),
            name: argument("--name").unwrap_or("Pilot".into()),
            room: argument("--room").unwrap_or("flight".into()),
            server: server.unwrap_or(SERVER.into()),
            // Cold and dark unless asked otherwise: the engine is started from
            // the cockpit. Shots and the bench want it turning.
            running: arguments().iter().any(|a| a == "--running" || a == "--shot" || a.starts_with("--bench")),
            hour: match argument("--time") {
                Some(hour) => hour.parse().map_err(|_| "--time takes an hour of the day")?,
                None => photo::World::default().hour,
            },
            headset: has_argument("--xr"),
        })
    }

    /// What was chosen last, or for the first time a flight alone at the first
    /// of `places`.
    pub fn load(places: &[Place]) -> Result<Self, String> {
        let Some(text) = kept(SETTINGS)? else {
            return Ok(Self {
                place: places[0].folder.clone(),
                together: false,
                name: "Pilot".into(),
                room: "flight".into(),
                server: SERVER.into(),
                running: false,
                hour: photo::World::default().hour,
                headset: false,
            });
        };
        let saved: Value = serde_json::from_str(&text).map_err(|e| format!("{SETTINGS}: {e}"))?;
        let text = |key: &str| saved[key].as_str().map(str::to_owned).ok_or(format!("{SETTINGS}: no {key}"));
        let flag = |key: &str| saved[key].as_bool().ok_or(format!("{SETTINGS}: no {key}"));
        let place = text("place")?;
        if !places.iter().any(|known| known.folder == place) {
            return Err(format!("{SETTINGS}: there is no terrain for {place}"));
        }
        Ok(Self {
            place,
            together: flag("together")?,
            name: text("name")?,
            room: text("room")?,
            server: text("server")?,
            running: false,
            hour: photo::World::default().hour,
            headset: cfg!(xr) && flag("headset")?,
        })
    }

    pub fn save(&self) -> Result<(), String> {
        let saved = json!({
            "place": self.place, "together": self.together, "name": self.name, "room": self.room, "server": self.server,
            "headset": self.headset,
        });
        keep(SETTINGS, &format!("{saved:#}\n"))
    }
}
