//! Who builds the tiles: threads of their own. In a browser the GPU's objects
//! stay on the thread that made them: workers make the tiles' pictures and what
//! they are painted with, which is most of the work, and the caller the rest, one
//! tile at a time.
use crate::land::Source;
use crate::paint::Paint;
use crate::tiles::{Built, Tile};
use std::sync::Arc;
use std::time::Duration;

/// What they are asked for.
pub(crate) enum Order {
    /// And what it is built from, for a thread that has the GPU's objects.
    #[cfg_attr(target_arch = "wasm32", expect(dead_code, reason = "the page builds from its own"))]
    Tile(Arc<Source>, Tile),
    Paint(Paint),
}

pub(crate) enum Delivery {
    Tile(Tile, Result<Built, String>),
    Paint(Paint, Result<Vec<Vec<u8>>, String>),
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use threads::Builders;
#[cfg(target_arch = "wasm32")]
pub(crate) use workers::Builders;

/// Runs all of `jobs`, each on a thread of its own where there are any.
pub(crate) fn together<T: Send>(jobs: impl Iterator<Item = impl FnOnce() -> T + Send>) -> Vec<T> {
    if cfg!(target_arch = "wasm32") {
        return jobs.map(|job| job()).collect();
    }
    std::thread::scope(|scope| {
        let running: Vec<_> = jobs.map(|job| scope.spawn(job)).collect();
        running.into_iter().map(|job| job.join().expect("the job does not panic")).collect()
    })
}

#[cfg(not(target_arch = "wasm32"))]
mod threads {
    use super::*;
    use crate::imagery::Photographs;
    use flight_core::{files, terrain};
    use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
    use std::sync::Mutex;
    use std::thread::JoinHandle;

    pub(crate) struct Builders {
        /// To and from the threads, which end once nobody orders any more.
        pub orders: Sender<Order>,
        pub deliveries: Receiver<Delivery>,
        pub threads: Vec<JoinHandle<()>>,
    }

    impl Builders {
        pub fn new(count: usize) -> Result<Self, String> {
            let (orders, ordered) = mpsc::channel::<Order>();
            let (deliver, deliveries) = mpsc::channel();
            let ordered = Arc::new(Mutex::new(ordered));
            let photographs = Arc::new(Photographs::new(&crate::world::info(&terrain::place().name)?)?);
            let threads = (0..count)
                .map(|_| {
                    let (photographs, ordered, deliver) = (photographs.clone(), ordered.clone(), deliver.clone());
                    std::thread::spawn(move || loop {
                        // The lock is held only until there is an order.
                        let order = ordered.lock().expect("no builder panics while it waits").recv();
                        let delivery = match order {
                            Err(_) => return,
                            Ok(Order::Tile(source, tile)) => Delivery::Tile(tile, photographs.tile(tile).picture().and_then(|picture| source.build(tile, picture))),
                            Ok(Order::Paint(paint)) => Delivery::Paint(paint, paint.file().map(|file| files::read(&file)).transpose().and_then(|file| paint.make(file))),
                        };
                        // Nobody waits for it once the world is gone.
                        if deliver.send(delivery).is_err() {
                            return;
                        }
                    })
                })
                .collect();
            Ok(Self { orders, deliveries, threads })
        }

        pub fn order(&mut self, order: Order) -> Result<(), String> {
            self.orders.send(order).map_err(|_| "The threads that build the world stopped".into())
        }

        /// What was built, after waiting up to `patience` for some.
        pub fn deliveries(&mut self, _: &Source, patience: Duration) -> Result<Vec<Delivery>, String> {
            // They end only with the orders: one that ended before that panicked,
            // and what it was building will never come.
            if self.threads.iter().any(JoinHandle::is_finished) {
                return Err("A thread that builds the world stopped".into());
            }
            let first = if patience.is_zero() {
                None
            } else {
                match self.deliveries.recv_timeout(patience) {
                    Ok(delivery) => Some(delivery),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return Err("The threads that build the world stopped".into()),
                }
            };
            Ok(first.into_iter().chain(self.deliveries.try_iter()).collect())
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod workers {
    use super::*;
    use crate::imagery::Picture;
    use flight_core::terrain;
    use std::sync::mpsc::{self, Receiver};
    use wasm_bindgen::prelude::*;
    use web_sys::{js_sys, MessageEvent, Worker, WorkerOptions, WorkerType};
    use web_time::Instant;

    /// See web/worker.js. It answers a tile, `[size, x, z]`, or a paint, its
    /// `[place]` among all, with that and the pixels of its pictures, or a string
    /// that says why there are none.
    const SCRIPT: &str = "worker.js";

    pub(crate) struct Builders {
        pub workers: Vec<Worker>,
        /// Whose turn it is.
        pub next: usize,
        pub pictures: Receiver<(Vec<usize>, Result<Vec<Vec<u8>>, String>)>,
        #[expect(dead_code, reason = "kept for the workers to call")]
        pub answered: Closure<dyn FnMut(MessageEvent)>,
    }

    impl Builders {
        /// They ready themselves while the page goes on.
        pub fn new(count: usize) -> Result<Self, String> {
            let (send, pictures) = mpsc::channel();
            let answered = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
                let answer: js_sys::Array = event.data().unchecked_into();
                let order = answer.get(0).unchecked_into::<js_sys::Array>().iter().map(|v| v.as_f64().expect("a worker names its order") as usize).collect();
                let pictures = match answer.get(1).as_string() {
                    Some(error) => Err(error),
                    None => Ok(answer.get(1).unchecked_into::<js_sys::Array>().iter().map(|pixels| js_sys::Uint8Array::new(&pixels).to_vec()).collect()),
                };
                send.send((order, pictures)).expect("the workers end with who listens");
            });
            let options = WorkerOptions::new();
            options.set_type(WorkerType::Module);
            options.set_name(&terrain::place().name);
            let workers = (0..count)
                .map(|_| {
                    let worker = Worker::new_with_options(SCRIPT, &options).map_err(|e| format!("{SCRIPT}: {e:?}"))?;
                    worker.set_onmessage(Some(answered.as_ref().unchecked_ref()));
                    Ok(worker)
                })
                .collect::<Result<_, String>>()?;
            Ok(Self { workers, next: 0, pictures, answered })
        }

        pub fn order(&mut self, order: Order) -> Result<(), String> {
            let order = match order {
                Order::Tile(_, Tile { size, x, z }) => vec![size, x, z],
                Order::Paint(paint) => vec![Paint::all().position(|other| other == paint).expect("it is one of all")],
            };
            let order: js_sys::Array = order.into_iter().map(|v| JsValue::from_f64(v as f64)).collect();
            self.workers[self.next].post_message(&order).map_err(|e| format!("{SCRIPT}: {e:?}"))?;
            self.next = (self.next + 1) % self.workers.len();
            Ok(())
        }

        /// Those there are pictures for, built now: one, and more until `patience`
        /// is over. More pictures only come once the page is left to itself.
        pub fn deliveries(&mut self, source: &Source, patience: Duration) -> Result<Vec<Delivery>, String> {
            let start = Instant::now();
            let mut built = Vec::new();
            while built.is_empty() || start.elapsed() < patience {
                let Ok((order, pictures)) = self.pictures.try_recv() else { break };
                built.push(match order[..] {
                    [size, x, z] => {
                        let tile = Tile { size, x, z };
                        Delivery::Tile(tile, pictures.and_then(|mut pictures| {
                            let pixels = pictures.pop().ok_or("The worker sent no picture")?;
                            let side = (pixels.len() / 3).isqrt();
                            source.build(tile, Picture { width: side, height: side, pixels })
                        }))
                    }
                    [paint] => Delivery::Paint(Paint::all().nth(paint).ok_or("The worker made what there is not")?, pictures),
                    _ => return Err("The worker answered no order".into()),
                });
            }
            Ok(built)
        }
    }

    impl Drop for Builders {
        fn drop(&mut self) {
            for worker in &self.workers {
                worker.set_onmessage(None);
                worker.terminate();
            }
        }
    }
}
