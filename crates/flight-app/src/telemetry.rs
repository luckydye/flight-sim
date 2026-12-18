//! Lightweight CSV flight telemetry recorder for debugging flight feel and
//! ground contact. Toggle with F9 in `flight-app`, or pass `--record`.

use flight_core::{AircraftState, ControlInput, Instruments};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

/// Records flight telemetry at a fixed cadence (~20 Hz) to a CSV file.
pub struct TelemetryRecorder {
    writer: Option<BufWriter<File>>,
    path: Option<PathBuf>,
    elapsed_since_sample: f32,
    sample_interval: f32,
}

impl TelemetryRecorder {
    pub fn new(sample_hz: f32) -> Self {
        Self {
            writer: None,
            path: None,
            elapsed_since_sample: 0.0,
            sample_interval: 1.0 / sample_hz.max(1.0),
        }
    }

    pub fn is_recording(&self) -> bool {
        self.writer.is_some()
    }

    pub fn toggle(&mut self) -> Result<bool, String> {
        if self.is_recording() {
            self.stop();
            Ok(false)
        } else {
            self.start()?;
            Ok(true)
        }
    }

    pub fn start(&mut self) -> Result<(), String> {
        if self.is_recording() {
            return Ok(());
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = PathBuf::from(format!("telemetry-{stamp}.csv"));
        let file = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "t_s,x_m,y_m,z_m,ias_kt,alt_ft,vsi_fpm,pitch_deg,roll_deg,hdg_deg,aoa_deg,rpm,throttle,pitch_in,roll_in,yaw_in,trim,flaps,on_ground"
        )
        .map_err(|e| e.to_string())?;
        self.writer = Some(writer);
        self.path = Some(path);
        self.elapsed_since_sample = self.sample_interval;
        Ok(())
    }

    pub fn stop(&mut self) {
        if let Some(mut writer) = self.writer.take() {
            let _ = writer.flush();
        }
        if let Some(path) = self.path.take() {
            eprintln!("Telemetry saved to {}", path.display());
        }
    }

    pub fn record(
        &mut self,
        dt: f32,
        t_s: f32,
        state: &AircraftState,
        controls: &ControlInput,
        instruments: &Instruments,
    ) {
        let Some(writer) = self.writer.as_mut() else {
            return;
        };
        self.elapsed_since_sample += dt;
        if self.elapsed_since_sample < self.sample_interval {
            return;
        }
        self.elapsed_since_sample = 0.0;

        let _ = writeln!(
            writer,
            "{:.3},{:.2},{:.2},{:.2},{:.2},{:.1},{:.1},{:.2},{:.2},{:.2},{:.2},{:.0},{:.3},{:.3},{:.3},{:.3},{:.3},{},{}",
            t_s,
            state.position.x,
            state.position.y,
            state.position.z,
            instruments.airspeed_kts,
            instruments.altitude_ft,
            instruments.vsi_fpm,
            instruments.pitch_rad.to_degrees(),
            instruments.roll_rad.to_degrees(),
            instruments.heading_rad.to_degrees(),
            state.aoa_rad.to_degrees(),
            state.rpm,
            controls.throttle,
            controls.pitch,
            controls.roll,
            controls.yaw,
            controls.trim,
            controls.flaps,
            u8::from(state.on_ground),
        );
    }
}

impl Drop for TelemetryRecorder {
    fn drop(&mut self) {
        self.stop();
    }
}
