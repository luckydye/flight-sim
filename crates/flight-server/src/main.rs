//! Hosts rooms of up to eight Cessnas, on cheet's server.
//!
//! `cargo run -p flight-server -- --place innsbruck` serves the ground pilots
//! must have open too; without `--place`, the generated one. `CHEET_ADDR`
//! says where to listen: 127.0.0.1:3000 unless told, 0.0.0.0:3000 for others
//! on the network to reach.
use flight_core::{level, terrain};
use std::path::Path;
use std::sync::Arc;

fn main() -> Result<(), String> {
    // Terrain is read relative to the workspace root, wherever cargo runs from.
    std::env::set_current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).map_err(|e| e.to_string())?;
    if let Some(place) = std::env::args().skip_while(|a| a != "--place").nth(1) {
        terrain::open_place(&Path::new("assets/terrain").join(place))?;
    }
    println!("Flying over {}", terrain::place());
    cheet_server::serve(Arc::new(|id: &str| {
        let level = level::online();
        if level.id != id {
            return Err(format!("This server flies over {}, not {id}", level.id));
        }
        level.validate()?;
        Ok(level)
    }));
    Ok(())
}
