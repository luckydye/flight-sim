//! The WebSocket to a room server, the browser's.
use std::sync::mpsc::{self, Receiver};
use wasm_bindgen::prelude::*;
use web_sys::{js_sys, BinaryType, CloseEvent, MessageEvent, WebSocket};

/// What came from the server.
pub enum Heard {
    Bytes(Vec<u8>),
    Text(String),
    Closed,
}

pub struct Socket {
    pub socket: WebSocket,
    pub arrived: Receiver<Heard>,
    /// What the socket calls, for as long as it is there.
    #[expect(dead_code, reason = "kept for the socket to call")]
    pub calls: (Closure<dyn FnMut()>, Closure<dyn FnMut(MessageEvent)>, Closure<dyn FnMut(CloseEvent)>),
}

impl Socket {
    /// Connects to `url`, and says `hello` first.
    pub fn open(url: &str, hello: String) -> Result<Self, String> {
        let socket = WebSocket::new(url).map_err(|e| format!("{url}: {e:?}"))?;
        socket.set_binary_type(BinaryType::Arraybuffer);
        let (arrive, arrived) = mpsc::channel();
        let open = socket.clone();
        let opened = Closure::<dyn FnMut()>::new(move || open.send_with_str(&hello).expect("an open socket sends"));
        let close = arrive.clone();
        // The receiver goes with the socket, whose drop takes these off it.
        let message = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
            let data = event.data();
            let heard = match data.as_string() {
                Some(text) => Heard::Text(text),
                None => Heard::Bytes(js_sys::Uint8Array::new(&data).to_vec()),
            };
            arrive.send(heard).expect("the socket listens");
        });
        let closed = Closure::<dyn FnMut(CloseEvent)>::new(move |_| close.send(Heard::Closed).expect("the socket listens"));
        socket.set_onopen(Some(opened.as_ref().unchecked_ref()));
        socket.set_onmessage(Some(message.as_ref().unchecked_ref()));
        socket.set_onclose(Some(closed.as_ref().unchecked_ref()));
        Ok(Self { socket, arrived, calls: (opened, message, closed) })
    }

    pub fn send(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        self.socket.send_with_u8_array(&bytes).map_err(|e| format!("Lost the server: {e:?}"))
    }

    /// The next message, if one has arrived.
    pub fn read(&mut self) -> Result<Option<Heard>, String> {
        Ok(self.arrived.try_iter().next())
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        self.socket.set_onopen(None);
        self.socket.set_onmessage(None);
        self.socket.set_onclose(None);
        self.socket.close().expect("a socket closes without a reason");
    }
}
