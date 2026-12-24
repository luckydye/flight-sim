//! What a flight starts with: chosen in the menu and kept for the next time,
//! or given as arguments.
use crate::photo;
use serde_json::{json, Value};
use std::path::Path;

/// Where the menu's choices are kept, beside `assets`.
const SETTINGS: &str = "settings.json";
const PLACES: &str = "assets/terrain";
/// The room server everyone meets on unless told otherwise.
const SERVER: &str = "wss://flight-sim.tim-h4vlicek.workers.dev";

#[derive(Clone, Debug, PartialEq)]
pub struct Flight {
    /// A folder of assets/terrain; `None` for the generated world.
    pub place: Option<String>,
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
    pub folder: Option<String>,
    pub name: String,
}

/// The value after `flag` on the command line.
pub fn argument(flag: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != flag).nth(1)
}

pub fn has_argument(flag: &str) -> bool {
    std::env::args().any(|a| a == flag)
}

/// The real places there is terrain for, then the generated world.
pub fn places() -> Result<Vec<Place>, String> {
    let mut places = Vec::new();
    for entry in std::fs::read_dir(PLACES).map_err(|e| format!("{PLACES}: {e}"))? {
        let file = entry.map_err(|e| format!("{PLACES}: {e}"))?.path().join("place.json");
        if !file.is_file() {
            continue;
        }
        let text = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let info: Value = serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", file.display()))?;
        let name = info["name"].as_str().ok_or(format!("{}: no name", file.display()))?.to_owned();
        let folder = file.parent().and_then(|dir| dir.file_name()).and_then(|dir| dir.to_str()).ok_or("a place's folder has no name")?;
        places.push(Place { folder: Some(folder.to_owned()), name });
    }
    places.sort_by(|a, b| a.name.cmp(&b.name));
    places.push(Place { folder: None, name: "The valley".into() });
    Ok(places)
}

impl Flight {
    pub fn from_args() -> Result<Self, String> {
        let server = argument("--join");
        Ok(Self {
            place: argument("--place"),
            together: server.is_some(),
            name: argument("--name").unwrap_or("Pilot".into()),
            room: argument("--room").unwrap_or("flight".into()),
            server: server.unwrap_or(SERVER.into()),
            // Cold and dark unless asked otherwise: the engine is started from
            // the cockpit. Shots and the bench want it turning.
            running: std::env::args().any(|a| a == "--running" || a == "--shot" || a.starts_with("--bench")),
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
        if !Path::new(SETTINGS).exists() {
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
        }
        let text = std::fs::read(SETTINGS).map_err(|e| format!("{SETTINGS}: {e}"))?;
        let saved: Value = serde_json::from_slice(&text).map_err(|e| format!("{SETTINGS}: {e}"))?;
        let text = |key: &str| saved[key].as_str().map(str::to_owned).ok_or(format!("{SETTINGS}: no {key}"));
        let flag = |key: &str| saved[key].as_bool().ok_or(format!("{SETTINGS}: no {key}"));
        let place = if saved["place"].is_null() { None } else { Some(text("place")?) };
        if !places.iter().any(|known| known.folder == place) {
            return Err(format!("{SETTINGS}: there is no terrain for {}", saved["place"]));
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
        std::fs::write(SETTINGS, format!("{saved:#}\n")).map_err(|e| format!("{SETTINGS}: {e}"))
    }
}
