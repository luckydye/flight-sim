//! What a browser does otherwise than a desktop: the files are fetched, the GPU
//! and the network answer later, and the settings are the page's.
use crate::{fit_out, launch, App, News};
use flight_core::{files, terrain};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use flight_cockpit::imagery::{Photographs, Shot};
use flight_cockpit::paint::Paint;
use flight_cockpit::Tile;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc::Sender;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use cheet_renderer::wgpu;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::js_sys;
use winit::event_loop::EventLoop;
use winit::platform::web::EventLoopExtWebSys;

/// Every file under `assets`, a line each: see tools/build-web.sh.
const FILES: &str = "files.txt";
/// How long to wait, seconds, before each time what did not come is asked for
/// again: imagery is fetched in flight too, and the network may drop.
const RETRIES: [i32; 3] = [1, 4, 15];
/// How many files are asked for at once.
const BATCH: usize = 64;

thread_local! {
    /// Whether the browser took the mouse back, as it does at Escape.
    static RELEASED: Cell<bool> = const { Cell::new(false) };
}

fn window() -> web_sys::Window {
    web_sys::window().expect("a page has a window")
}

fn document() -> web_sys::Document {
    window().document().expect("a window has a page")
}

fn said(error: JsValue) -> String {
    format!("{error:?}")
}

fn element(id: &str) -> web_sys::HtmlElement {
    document().get_element_by_id(id).unwrap_or_else(|| panic!("index.html has no {id}")).unchecked_into()
}

/// The canvas everything is drawn to.
pub fn canvas() -> web_sys::HtmlCanvasElement {
    element("scene").unchecked_into()
}

/// Says on the loading card what goes on, `share` of all of it being done, unless
/// it says what failed.
fn say(text: &str, share: f64) {
    if element("loading").class_name() == "failed" {
        return;
    }
    element("status").set_text_content(Some(text));
    element("done").style().set_property("transform", &format!("scaleX({share})")).expect("the meter takes its share");
}

/// The same for what holds the page up, once the browser has drawn that.
async fn announce(text: &str, share: f64) {
    say(text, share);
    pause().await;
}

/// Lets the browser draw, and do what else waits for it.
async fn pause() {
    wait(50).await;
}

async fn wait(milliseconds: i32) {
    let over = js_sys::Promise::new(&mut |resolve, _| set_timeout(&resolve, milliseconds));
    JsFuture::from(over).await.expect("a timer only ever ends");
}

/// Waits until the GPU has done all that was asked of it, without holding the
/// page up. wgpu always answers, even for a GPU that is lost.
pub async fn caught_up(queue: &wgpu::Queue) {
    let done = Arc::new(AtomicBool::new(false));
    let answer = done.clone();
    queue.on_submitted_work_done(move || answer.store(true, Ordering::Relaxed));
    while !done.load(Ordering::Relaxed) {
        pause().await;
    }
}

/// Says what stopped the game, over whatever is on the page.
pub fn fail(error: &str) {
    element("status").set_text_content(Some(error));
    let card = element("loading");
    card.set_class_name("failed");
    card.set_hidden(false);
}

/// Takes the loading card off the scene, unless it says what failed.
pub fn reveal() {
    let card = element("loading");
    if card.class_name().is_empty() && !card.hidden() {
        card.set_hidden(true);
    }
}

/// The words after `?` in the page's address, as a command line has them:
/// `?--place+innsbruck+--running`.
pub fn arguments() -> Vec<String> {
    let search = window().location().search().expect("a page has an address").replace('+', " ");
    let words = js_sys::decode_uri_component(search.trim_start_matches('?')).expect("the address is well formed");
    String::from(words).split_whitespace().map(str::to_owned).collect()
}

fn storage() -> Result<web_sys::Storage, String> {
    window().local_storage().map_err(said)?.ok_or("The browser keeps no settings".into())
}

pub fn kept(name: &str) -> Result<Option<String>, String> {
    storage()?.get_item(name).map_err(said)
}

pub fn keep(name: &str, text: &str) -> Result<(), String> {
    storage()?.set_item(name, text).map_err(said)
}

/// Whether the browser has taken the mouse back since this was last asked.
pub fn released() -> bool {
    RELEASED.take()
}

#[wasm_bindgen]
extern "C" {
    // The page's as well as a worker's, which has no window.
    #[wasm_bindgen(js_name = fetch)]
    fn ask(url: &str) -> js_sys::Promise;
    #[wasm_bindgen(js_name = setTimeout)]
    fn set_timeout(then: &js_sys::Function, milliseconds: i32);
}

async fn fetch(url: &str) -> Result<Vec<u8>, String> {
    for seconds in RETRIES {
        match received(url).await {
            Err(Failure { lasting: false, .. }) => wait(seconds * 1000).await,
            settled => return settled.map_err(|failure| failure.why),
        }
    }
    received(url).await.map_err(|failure| failure.why)
}

struct Failure {
    /// Whether the server would only say the same again.
    lasting: bool,
    why: String,
}

/// What `url` has, asked for once.
async fn received(url: &str) -> Result<Vec<u8>, Failure> {
    let fail = |e: JsValue| Failure { lasting: false, why: format!("{url}: {e:?}") };
    let response: web_sys::Response = JsFuture::from(ask(url)).await.map_err(fail)?.unchecked_into();
    if !response.ok() {
        return Err(Failure { lasting: (400..500).contains(&response.status()), why: format!("{url}: {} {}", response.status(), response.status_text()) });
    }
    let buffer = JsFuture::from(response.array_buffer().map_err(fail)?).await.map_err(fail)?;
    Ok(js_sys::Uint8Array::new(&buffer).to_vec())
}

/// A file to fetch: where from, what it is read as, and its share of the work.
#[derive(Clone)]
struct Wanted {
    url: String,
    file: PathBuf,
    weight: usize,
}

/// Fetches all of `wanted` for `keep` to have. `progress` hears of every file what
/// has been fetched by then, of how much.
async fn fetch_all(wanted: Vec<Wanted>, keep: impl Fn(PathBuf, Vec<u8>) + 'static, progress: impl Fn(usize, usize) + 'static) -> Result<(), String> {
    let all = wanted.iter().map(|wanted| wanted.weight).sum();
    let (done, keep, progress) = (Rc::new(Cell::new(0)), Rc::new(keep), Rc::new(progress));
    progress(0, all);
    for batch in wanted.chunks(BATCH) {
        let fetching: js_sys::Array = batch
            .iter()
            .cloned()
            .map(|Wanted { url, file, weight }| {
                let (done, keep, progress) = (done.clone(), keep.clone(), progress.clone());
                wasm_bindgen_futures::future_to_promise(async move {
                    keep(file, fetch(&url).await.map_err(|e| JsValue::from_str(&e))?);
                    done.set(done.get() + weight);
                    progress(done.get(), all);
                    Ok(JsValue::UNDEFINED)
                })
            })
            .collect();
        JsFuture::from(js_sys::Promise::all(&fetching)).await.map_err(|e| e.as_string().unwrap_or_else(|| said(e)))?;
    }
    Ok(())
}

/// Those of the open place.
fn photographs() -> Result<Photographs, String> {
    Photographs::new(&flight_cockpit::world::info(&terrain::place().name)?)
}

/// The map's tiles `shot` is made from.
fn tiles(shot: &Shot) -> Vec<Wanted> {
    shot.tiles().map(|(url, file)| Wanted { url, file, weight: 1 }).collect()
}

/// Fetches the imagery the page itself draws of the open place, telling
/// `news` how it goes. The workers fetch the rest as the ground is laid out.
pub fn download(_: PathBuf, news: Sender<News>) {
    wasm_bindgen_futures::spawn_local(async move {
        let progress = news.clone();
        let fetched = match photographs() {
            // Nobody listens once the page has failed, which is fine.
            Ok(photographs) => {
                fetch_all(tiles(&photographs.reflected()), files::put, move |done, all| drop(progress.send(News::Progress([done, all])))).await
            }
            Err(error) => Err(error),
        };
        drop(news.send(News::Done(fetched)));
    });
}

/// The files under `folder`, each weighing its bytes.
async fn listed(folder: &Path) -> Result<Vec<Wanted>, String> {
    let list = String::from_utf8(fetch(FILES).await?).map_err(|e| format!("{FILES}: {e}"))?;
    let mut wanted = Vec::new();
    for line in list.lines() {
        let (bytes, file) = line.split_once(' ').ok_or(format!("{FILES}: no size in {line}"))?;
        if Path::new(file).starts_with(folder) {
            let weight = bytes.parse().map_err(|e| format!("{FILES}: {line}: {e}"))?;
            wanted.push(Wanted { url: file.into(), file: file.into(), weight });
        }
    }
    Ok(wanted)
}

static PHOTOGRAPHS: OnceLock<Photographs> = OnceLock::new();

/// Readies a worker to [`photograph`] the ground of `place`. The page has fetched
/// the same files before, so they come from the browser's cache.
#[wasm_bindgen]
pub async fn prepare(place: String) -> Result<(), String> {
    let dir = Path::new("assets/terrain").join(&place);
    fetch_all(listed(&dir).await?, files::put, |_, _| {}).await?;
    terrain::open_place(&dir)?;
    PHOTOGRAPHS.set(photographs()?).map_err(|_| "a worker is prepared once".into())
}

/// The pixels of a tile's picture, RGB.
#[wasm_bindgen]
pub async fn photograph(size: usize, x: usize, z: usize) -> Result<Vec<u8>, String> {
    let shot = PHOTOGRAPHS.get().ok_or("The worker is not prepared")?.tile(Tile { size, x, z });
    // Kept no longer than this: the browser's cache has them for the next.
    let fetched = Rc::new(RefCell::new(BTreeMap::new()));
    let keep = fetched.clone();
    fetch_all(tiles(&shot), move |file, bytes| drop(keep.borrow_mut().insert(file, bytes)), |_, _| {}).await?;
    let fetched = fetched.borrow();
    Ok(shot.develop(|file| fetched.get(file).cloned().ok_or(format!("{}: not fetched", file.display())))?.pixels)
}

/// The pixels of the maps of a [`Paint`], by its place among all.
#[wasm_bindgen]
pub async fn paint(place: usize) -> Result<js_sys::Array, String> {
    let paint = Paint::all().nth(place).ok_or("There is no such paint")?;
    let file = match paint.file() {
        Some(file) => Some(fetch(file.to_str().ok_or("A file's name is no text")?).await?),
        None => None,
    };
    Ok(paint.make(file)?.iter().map(|pixels| js_sys::Uint8Array::from(&pixels[..])).collect())
}

/// How much of the loading card's meter the downloads take; the steps after
/// them share the rest.
const DOWNLOADS: f64 = 0.6;
const STEPS: f64 = 5.0;

async fn start() -> Result<(), String> {
    // The workers fetch what they alone need.
    let later: Vec<PathBuf> = Paint::all().filter_map(Paint::file).collect();
    let first = listed(Path::new("assets")).await?.into_iter().filter(|wanted| !later.contains(&wanted.file)).collect();
    fetch_all(first, files::put, |done, all| {
        say(&format!("Downloading the aircraft and the ground: {} of {} MB", done / 1_000_000, all / 1_000_000), DOWNLOADS * done as f64 / all as f64);
    })
    .await?;
    let steps = Cell::new(0.0);
    let step = async |text: &'static str| {
        announce(text, DOWNLOADS + (1.0 - DOWNLOADS) * steps.get() / STEPS).await;
        steps.set(steps.get() + 1.0);
    };
    step("Surveying the ground").await;
    let (flight, ask) = launch::chosen()?;
    terrain::open_place(&Path::new("assets/terrain").join(&flight.place))?;
    let (canvas, scale_factor) = (canvas(), window().device_pixel_ratio());
    let size = [canvas.client_width(), canvas.client_height()].map(|side| (f64::from(side) * scale_factor) as u32);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(|e| e.to_string())?;
    let mut app = App::new(flight, ask);
    app.screen = Some(fit_out(&instance, surface, size, scale_factor, &step).await?);
    let released = Closure::<dyn FnMut()>::new(|| {
        if document().pointer_lock_element().is_none() {
            RELEASED.set(true);
        }
    });
    // Refused is as good as taken back.
    for event in ["pointerlockchange", "pointerlockerror"] {
        document().add_event_listener_with_callback(event, released.as_ref().unchecked_ref()).map_err(said)?;
    }
    // The page listens for as long as it is open.
    released.forget();
    let events = EventLoop::new().map_err(|e| e.to_string())?;
    // Until the first picture, which `reveal`s it.
    step("Switching on the lights").await;
    events.spawn_app(app);
    Ok(())
}

/// Starts the game on the page, which calls this: the module's own start is
/// cheet-renderer's, and wasm-bindgen runs `main` only where there is no other.
#[wasm_bindgen]
pub fn fly() {
    // The console's hook is cheet-renderer's.
    let console = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        console(info);
        fail(&format!("The game crashed. {info}"));
    }));
    wasm_bindgen_futures::spawn_local(async {
        if let Err(error) = start().await {
            fail(&error);
        }
    });
}
