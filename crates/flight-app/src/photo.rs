//! Photo mode, a camera flown freely about the paused world, and the world's
//! few settings: the time of day, which sets the sun, and the exposure and
//! gamma the picture is made with.
use cheet_renderer::Options;
use glam::Vec3;

/// A free camera.
pub struct Photo {
    /// World position, metres.
    pub position: Vec3,
    /// Whether the aircraft flies on meanwhile; paused, it holds the moment.
    pub running: bool,
}

/// Metres a second, and how many times that with Shift, and a tenth of it
/// with Ctrl.
const SPEED: f32 = 20.0;
const FAST: f32 = 8.0;

impl Photo {
    pub fn at(position: Vec3) -> Self {
        Self { position, running: false }
    }

    /// Flies `forward`, `right` and `up` (each -1 to 1) along the view.
    pub fn fly(&mut self, dt: f32, look: Vec3, forward: f32, right: f32, up: f32, fast: bool, slow: bool) {
        let side = look.cross(Vec3::Y).normalize_or(Vec3::X);
        let wish = look * forward + side * right + Vec3::Y * up;
        let speed = SPEED * if fast { FAST } else if slow { 0.1 } else { 1.0 };
        self.position += wish.normalize_or_zero() * speed * dt;
        // Not under the ground.
        let floor = flight_core::terrain::ground_height(self.position.x, self.position.z) + 0.3;
        self.position.y = self.position.y.max(floor);
    }
}

/// The world's settings.
#[derive(Clone, Copy)]
pub struct World {
    /// Local solar time, hours.
    pub hour: f32,
    /// Stops over the authored exposure.
    pub exposure: f32,
    /// The picture's gamma: 1 leaves it as the renderer made it.
    pub gamma: f32,
}

/// The place's latitude, degrees, and the true heading the world's -Z runs
/// along (tools/places.json): Innsbruck's runway 08.
const LATITUDE: f32 = 47.26;
const HEADING: f32 = 81.0;
/// The sun's declination: an equinox, a day of middling length.
const DECLINATION: f32 = 0.0;

impl Default for World {
    fn default() -> Self {
        // Late afternoon, the sun low in the south-west behind the runway.
        Self { hour: 15.9, exposure: 0.0, gamma: 1.0 }
    }
}

impl World {
    /// The sun's direction in the world, toward it.
    pub fn sun(&self) -> Vec3 {
        let (lat, dec) = (LATITUDE.to_radians(), DECLINATION.to_radians());
        let hour_angle = ((self.hour - 12.0) * 15.0).to_radians();
        let elevation = (lat.sin() * dec.sin() + lat.cos() * dec.cos() * hour_angle.cos()).asin();
        // From north, clockwise.
        let azimuth = hour_angle.sin().atan2(hour_angle.cos() * lat.sin() - dec.tan() * lat.cos()) + std::f32::consts::PI;
        let bearing = azimuth - HEADING.to_radians();
        Vec3::new(bearing.sin() * elevation.cos(), elevation.sin(), -bearing.cos() * elevation.cos())
    }

    /// Writes the sun, exposure and gamma into `options`, from the authored
    /// `base`.
    pub fn apply(&self, base: &Options, options: &mut Options) {
        let sun = self.sun();
        let elevation = sun.y.asin().to_degrees();
        // Day fades into dusk as the sun sets: its light first, then the sky's,
        // down to a night's, eleven stops under the day's, which the eye opens
        // up to.
        let day = smoothstep(-1.0, 6.0, elevation);
        let sky = NIGHT_SKY + (1.0 - NIGHT_SKY) * smoothstep(-12.0, 10.0, elevation);
        // Below the horizon the shadow-casting light would come up through
        // the ground: hold it just over the horizon, dimmed away.
        let held = Vec3::new(sun.x, sun.y.max(0.02), sun.z).normalize();
        options.sun.direction = held.to_array();
        options.sun.intensity = base.sun.intensity * day;
        options.ambient = base.ambient.map(|v| v * sky);
        options.background = base.background.map(|v| dimmed_background(v, sky));
        // The haze is lit by the sky as everything else is: left at its
        // daylight grey it glows along the horizon all night.
        options.fog.color = base.fog.color.map(|v| v * sky);
        options.exposure = base.exposure + self.exposure;
        let mut lgg = base.grade.lift_gamma_gain;
        if (self.gamma - 1.0).abs() > 1e-3 {
            lgg.lift = [0.0; 3];
            lgg.gamma = [self.gamma; 3];
            lgg.gain = [1.0; 3];
            lgg.factor = 1.0;
        }
        options.grade.lift_gamma_gain = lgg;
    }

    pub fn clock(&self) -> String {
        let minutes = (self.hour.rem_euclid(24.0) * 60.0).round() as u32;
        format!("{:02}:{:02}", minutes / 60 % 24, minutes % 60)
    }
}

/// The night sky's light, as a share of the day's.
const NIGHT_SKY: f32 = 0.0005;

/// A background colour `c` whose light is `share` of its own. The renderer
/// takes the background as the display shows it, its light c^2.2 / (1 - c^2.2):
/// scaled as it stands, a night's sky would go out entirely while its haze
/// still glows along the horizon.
fn dimmed_background(c: f32, share: f32) -> f32 {
    let shown = c.powf(2.2);
    let light = share * shown / (1.0 - shown);
    (light / (1.0 + light)).powf(1.0 / 2.2)
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
