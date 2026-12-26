//! Flying with others: the connection to a cheet room server. The server is
//! the authority; this end sends each tick's input as it plays it, and brings
//! the simulation back to every snapshot that arrives, playing the inputs the
//! server had not seen yet over it.
use cheet_core::wire::{self, Decoder, Message as Packet};
use cheet_core::{Game, Input, PROTOCOL};
use flight_core::{level, FlightSim};
use std::collections::VecDeque;
use std::io::ErrorKind;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Error, Message, WebSocket};

/// A server unheard from for this long is gone. As patient as it is with us.
const SILENCE: Duration = Duration::from_secs(5);

pub struct Link {
    socket: WebSocket<MaybeTlsStream<TcpStream>>,
    decoder: Decoder,
    round: u64,
    /// Inputs played here that no snapshot has answered, oldest first.
    unseen: VecDeque<Input>,
    heard: Instant,
}

impl Link {
    /// Joins `room` on the server at `address`, on the ground this program has
    /// open, and takes a seat there. The address is `host:port` for a plain
    /// connection, or `wss://host` for an encrypted one.
    pub fn join(address: &str, room: &str, name: &str) -> Result<(Self, FlightSim), String> {
        let level = Arc::new(level::online());
        let server = if address.contains("://") { address.to_owned() } else { format!("ws://{address}") };
        let url = format!("{server}/ws?room={room}&level={}", level.id);
        let (mut socket, _) = tungstenite::connect(&url).map_err(|e| format!("{url}: {e}"))?;
        stream(&mut socket)?.set_nodelay(true).map_err(|e| e.to_string())?;
        stream(&mut socket)?.set_read_timeout(Some(SILENCE)).map_err(|e| e.to_string())?;
        let hello = serde_json::json!({ "type": "hello", "version": PROTOCOL, "name": name });
        socket.send(Message::Text(hello.to_string().into())).map_err(|e| format!("{url}: {e}"))?;
        let mut decoder = Decoder::new(level.clone())?;
        let (round, id, state) = loop {
            match socket.read().map_err(|e| format!("{url}: no welcome: {e}"))? {
                Message::Binary(bytes) => match decoder.decode(&bytes)? {
                    Packet::Welcome { round, id, state } => break (round, id, state),
                    Packet::Snapshot { .. } => return Err("The server sent a snapshot before its welcome".into()),
                },
                Message::Text(refusal) => return Err(format!("The server refused: {refusal}")),
                Message::Close(_) => return Err("The server closed the connection".into()),
                _ => {}
            }
        };
        stream(&mut socket)?.set_nonblocking(true).map_err(|e| e.to_string())?;
        let sim = FlightSim::joined(Game::from_snapshot(level, state), id);
        Ok((Self { socket, decoder, round, unseen: VecDeque::new(), heard: Instant::now() }, sim))
    }

    /// Sends the input just played, and keeps it until the server has too.
    pub fn send(&mut self, input: Input) -> Result<(), String> {
        self.unseen.push_back(input);
        let packet = wire::write_inputs(self.round, &[input]);
        waited(self.socket.send(Message::Binary(packet.into()))).map(|_| ())
    }

    /// Takes every snapshot that has arrived, and brings `sim` to the newest.
    pub fn receive(&mut self, sim: &mut FlightSim) -> Result<(), String> {
        let mut newest = None;
        while let Some(message) = waited(self.socket.read())? {
            self.heard = Instant::now();
            match message {
                // Each builds on the one before, so none can be skipped.
                Message::Binary(bytes) => match self.decoder.decode(&bytes)? {
                    Packet::Snapshot { round, state } => newest = Some((round, state)),
                    Packet::Welcome { .. } => return Err("The server welcomed us twice".into()),
                },
                Message::Text(text) => return Err(format!("The server says: {text}")),
                Message::Close(_) => return Err("The server closed the connection".into()),
                _ => {}
            }
        }
        if self.heard.elapsed() > SILENCE {
            return Err("The server has gone silent".into());
        }
        if let Some((round, state)) = newest {
            self.round = round;
            let seen = FlightSim::acknowledged(&state, sim.id);
            self.unseen.retain(|input| input.seq > seen);
            sim.reconcile(state, self.unseen.iter());
        }
        Ok(())
    }
}

fn stream(socket: &mut WebSocket<MaybeTlsStream<TcpStream>>) -> Result<&mut TcpStream, String> {
    match socket.get_mut() {
        MaybeTlsStream::Plain(stream) => Ok(stream),
        MaybeTlsStream::NativeTls(stream) => Ok(stream.get_mut()),
        _ => Err("the connection is neither plain nor the system's TLS".into()),
    }
}

/// What a call on the nonblocking socket came to: `None` where it has to wait.
/// The socket keeps a message it could not finish sending, and goes on with it
/// at the next call.
fn waited<T>(result: Result<T, Error>) -> Result<Option<T>, String> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(Error::Io(error)) if error.kind() == ErrorKind::WouldBlock => Ok(None),
        Err(error) => Err(format!("Lost the server: {error}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flight_core::{terrain, MagnetoSwitch, Stride, FIXED_DT};
    use glam::Vec3;
    use std::path::Path;

    const ADDRESS: &str = "127.0.0.1:39172";

    struct Pilot {
        link: Link,
        sim: FlightSim,
        /// Ticks played, and those a snapshot moved this pilot's own aircraft
        /// after: only an input that came late to the server should.
        ticks: u32,
        corrected: u32,
    }

    fn position(sim: &FlightSim, aircraft: usize) -> Vec3 {
        Vec3::from_array(sim.game.state.props[aircraft].pos)
    }

    /// Plays `seconds` in real time, as the app does every tick; the last
    /// pilot's stride is `stride` on the first of them.
    fn fly(pilots: &mut [Pilot], seconds: f32, mut stride: Stride) {
        let start = Instant::now();
        for tick in 0..(seconds / FIXED_DT) as u32 {
            let last = pilots.len() - 1;
            for (index, pilot) in pilots.iter_mut().enumerate() {
                let input = pilot.sim.input(if index == last { std::mem::take(&mut stride) } else { Stride::default() });
                pilot.sim.predict(input);
                pilot.link.send(input).unwrap();
                let predicted = position(&pilot.sim, pilot.sim.aircraft);
                pilot.link.receive(&mut pilot.sim).unwrap();
                pilot.ticks += 1;
                pilot.corrected += u32::from(predicted.distance(position(&pilot.sim, pilot.sim.aircraft)) > 0.01);
                pilot.sim.observe(1.0);
            }
            let due = Duration::from_secs_f32((tick + 1) as f32 * FIXED_DT);
            std::thread::sleep(due.saturating_sub(start.elapsed()));
        }
    }

    #[test]
    fn a_full_room_flies_together() {
        terrain::open_place(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/terrain/innsbruck"))).unwrap();
        std::env::set_var("CHEET_ADDR", ADDRESS);
        let recordings = std::env::temp_dir().join(format!("flight-online-{}", std::process::id()));
        std::env::set_var("CHEET_RECORDINGS_DIR", &recordings);
        std::thread::spawn(|| cheet_server::serve(Arc::new(|_: &str| Ok(level::online()))));
        let opened = Instant::now();
        while TcpStream::connect(ADDRESS).is_err() {
            assert!(opened.elapsed() < Duration::from_secs(10), "the server never listened");
            std::thread::sleep(Duration::from_millis(20));
        }

        let mut pilots: Vec<Pilot> = Vec::new();
        for index in 0..8 {
            let (link, sim) = Link::join(ADDRESS, "test", &format!("Pilot {index}")).unwrap();
            pilots.push(Pilot { link, sim, ticks: 0, corrected: 0 });
            fly(&mut pilots, 0.1, Stride::default());
        }
        let refusal = Link::join(ADDRESS, "test", "Late").err().expect("a ninth pilot has no aircraft");
        assert!(refusal.contains("full"), "{refusal}");
        let mut seats: Vec<usize> = pilots.iter().map(|p| p.sim.aircraft).collect();
        seats.dedup();
        assert_eq!(seats.len(), 8, "every pilot has an aircraft of their own");

        // Parked aircraft stay where they stand.
        let leader = pilots[7].sim.aircraft;
        fly(&mut pilots, 2.0, Stride::default());
        let stand = position(&pilots[0].sim, leader);

        // The leader, with nobody parked ahead, starts up and takes off.
        let controls = &mut pilots[7].sim.controls;
        (controls.master_switch, controls.ignition, controls.mixture) = (true, true, 1.0);
        (controls.throttle, controls.magnetos) = (0.2, MagnetoSwitch::Start);
        fly(&mut pilots, 2.0, Stride::default());
        pilots[7].sim.controls.magnetos = MagnetoSwitch::Both;
        fly(&mut pilots, 1.0, Stride::default());
        assert!(pilots[7].sim.state.rpm > 500.0, "the engine runs: {} rpm", pilots[7].sim.state.rpm);
        pilots[7].sim.controls.throttle = 1.0;
        fly(&mut pilots, 18.0, Stride::default());
        pilots[7].sim.controls.pitch = 0.25;
        fly(&mut pilots, 8.0, Stride::default());

        let own = position(&pilots[7].sim, leader);
        let seen = position(&pilots[0].sim, leader);
        let speed = pilots[7].sim.state.velocity.length();
        assert!(!pilots[7].sim.state.on_ground && own.y > stand.y + 5.0, "the leader is flying, at {own}");
        assert!(own.distance(seen) < speed * 0.25, "the others see the leader where it is: {seen}, not {own}");
        for pilot in &pilots {
            assert!(pilot.corrected * 100 < pilot.ticks, "prediction agrees with the server: {} of {} ticks did not", pilot.corrected, pilot.ticks);
        }
        for pilot in &pilots[..7] {
            let parked = position(&pilot.sim, pilot.sim.aircraft);
            assert!(parked.distance(Vec3::new(32.0, parked.y, -16.0 * pilot.sim.aircraft as f32)) < 0.05, "still parked: {parked}");
        }

        // Back on the stand by reset, then again for the next pilot by leaving.
        pilots[7].sim.controls = Default::default();
        fly(&mut pilots, 1.0, Stride { reset: true, ..Stride::default() });
        assert!(position(&pilots[0].sim, leader).distance(stand) < 0.2);

        // The leader walks from their own aircraft around the next one's nose
        // to its left door, and rides in it as the co-pilot.
        let host = pilots[6].sim.aircraft;
        let door = position(&pilots[7].sim, host);
        fly(&mut pilots, FIXED_DT, Stride { board: true, ..Stride::default() });
        fly(&mut pilots, 0.5, Stride::default());
        assert!(pilots[7].sim.on_foot(), "the leader got out");
        for goal in [Vec3::new(door.x - 5.0, 0.0, stand.z), Vec3::new(door.x - 5.0, 0.0, door.z), Vec3::new(door.x - 1.9, 0.0, door.z)] {
            let mut ticks = 0;
            loop {
                let sim = &pilots[7].sim;
                let way = (goal - Vec3::from_array(sim.game.state.players[&sim.id].pos)).with_y(0.0);
                if way.length() < 0.3 {
                    break;
                }
                ticks += 1;
                assert!(ticks < 1200, "the leader is stuck {way} short of {goal}");
                fly(&mut pilots, FIXED_DT, Stride { forward: 1.0, walk: true, yaw: (-way.x).atan2(-way.z), ..Stride::default() });
            }
        }
        let facing = Stride { yaw: -std::f32::consts::FRAC_PI_2, ..Stride::default() };
        fly(&mut pilots, FIXED_DT, Stride { board: true, ..facing });
        fly(&mut pilots, 0.5, Stride::default());
        assert_eq!((pilots[7].sim.aircraft, pilots[7].sim.seat), (host, Some(1)), "the leader is the co-pilot");
        assert!(pilots[6].sim.flying(), "the pilot kept their seat");

        // The pilot's controls move the co-pilot's, and take both along.
        let controls = &mut pilots[6].sim.controls;
        (controls.master_switch, controls.ignition, controls.mixture) = (true, true, 1.0);
        (controls.throttle, controls.flaps, controls.magnetos) = (0.2, 1, MagnetoSwitch::Start);
        fly(&mut pilots, 2.0, Stride::default());
        pilots[6].sim.controls.magnetos = MagnetoSwitch::Both;
        pilots[6].sim.controls.throttle = 1.0;
        fly(&mut pilots, 2.5, Stride::default());
        assert_eq!((pilots[7].sim.controls.flaps, pilots[7].sim.controls.throttle), (1, 1.0));
        let (flown, ridden) = (position(&pilots[6].sim, host), position(&pilots[7].sim, host));
        assert!(flown.distance(door) > 1.0, "the aircraft rolls: {flown}");
        assert!(flown.distance(ridden) < 0.5, "the co-pilot rides along: {ridden}, not {flown}");
        // Stopped, short of the leader's empty aircraft ahead.
        pilots[6].sim.controls = Default::default();
        pilots[6].sim.controls.brakes = 1.0;
        drop(pilots.pop());
        fly(&mut pilots, 1.0, Stride::default());
        assert_eq!(pilots[0].sim.game.state.players.len(), 7);
        let (late, sim) = Link::join(ADDRESS, "test", "Late").expect("the seat is free again");
        assert_eq!(sim.aircraft, leader);

        // The empty room seals its recording, which the engine's own verifier
        // flies again: every take-off, reset, leave and join of it.
        drop((late, pilots));
        let recording = std::fs::read_dir(&recordings).unwrap().next().unwrap().unwrap().path();
        let left = Instant::now();
        while !std::fs::read_to_string(&recording).unwrap().contains("\"type\":\"footer\"") {
            assert!(left.elapsed() < Duration::from_secs(5), "the recording was never sealed");
            std::thread::sleep(Duration::from_millis(100));
        }
        let round = cheet_server::replay::verify(&recording).unwrap();
        assert!(round.steps > 30 * 60 && round.checks > 30, "{round:?}");
        std::fs::remove_dir_all(recordings).unwrap();
    }
}
