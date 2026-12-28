//! The WebSocket to a room server, which never holds the window up once open.
use std::io::ErrorKind;
use std::net::TcpStream;
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Error, Message, WebSocket};

/// What came from the server.
pub enum Heard {
    Bytes(Vec<u8>),
    Text(String),
    Closed,
}

pub struct Socket {
    pub socket: WebSocket<MaybeTlsStream<TcpStream>>,
}

impl Socket {
    /// Connects to `url`, and says `hello` first.
    pub fn open(url: &str, hello: String) -> Result<Self, String> {
        let (mut socket, _) = tungstenite::connect(url).map_err(|e| format!("{url}: {e}"))?;
        stream(&mut socket)?.set_nodelay(true).map_err(|e| e.to_string())?;
        socket.send(Message::Text(hello.into())).map_err(|e| format!("{url}: {e}"))?;
        stream(&mut socket)?.set_nonblocking(true).map_err(|e| e.to_string())?;
        Ok(Self { socket })
    }

    pub fn send(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        waited(self.socket.send(Message::Binary(bytes.into()))).map(|_| ())
    }

    /// The next message, if one has arrived.
    pub fn read(&mut self) -> Result<Option<Heard>, String> {
        while let Some(message) = waited(self.socket.read())? {
            match message {
                Message::Binary(bytes) => return Ok(Some(Heard::Bytes(bytes.into()))),
                Message::Text(text) => return Ok(Some(Heard::Text(text.to_string()))),
                Message::Close(_) => return Ok(Some(Heard::Closed)),
                _ => {}
            }
        }
        Ok(None)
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
