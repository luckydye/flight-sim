//! Hosts rooms of up to eight Cessnas, on cheet's server.
//!
//! `cargo run -p flight-server -- --place innsbruck` serves the ground pilots
//! must have open too. `CHEET_ADDR` says where to listen: 127.0.0.1:3000 unless
//! told, 0.0.0.0:3000 for others on the network to reach.
//!
//! `--export <folder>` writes the level there as `<id>.json` and stops: what
//! tools/build-worker.sh gives the Cloudflare worker to host instead.
use flight_core::{level, terrain};
use std::path::Path;
use std::sync::Arc;

fn main() -> Result<(), String> {
    // Terrain is read relative to the workspace root, wherever cargo runs from.
    std::env::set_current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).map_err(|e| e.to_string())?;
    let place = std::env::args().skip_while(|a| a != "--place").nth(1).ok_or("--place takes a folder of assets/terrain to fly over")?;
    terrain::open_place(&Path::new("assets/terrain").join(place))?;
    if let Some(folder) = std::env::args().skip_while(|a| a != "--export").nth(1) {
        let level = level::online();
        let file = Path::new(&folder).join(format!("{}.json", level.id));
        std::fs::create_dir_all(&folder).map_err(|e| format!("{folder}: {e}"))?;
        std::fs::write(&file, level::export(&level)?).map_err(|e| format!("{}: {e}", file.display()))?;
        println!("{} is level {:08x}", file.display(), level.hash());
        return Ok(());
    }
    println!("Flying over {}", terrain::place().name);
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
