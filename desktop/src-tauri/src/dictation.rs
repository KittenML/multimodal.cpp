//! Dictation: hold a key, speak, let go, and the words are typed into the app you are in.
//! The sound is kept in memory, goes to the server on this computer and is dropped, and so is the text. Neither is
//! written to a file, a log or the statistics.

use std::cell::RefCell;
use std::error::Error;
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use global_hotkey::{hotkey::HotKey, GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use serde_json::{json, Value};
use tauri::webview::PageLoadEvent;
use tauri::{AppHandle, Manager, PhysicalPosition, State, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use unicode_segmentation::UnicodeSegmentation;

use crate::keyboard::Front;
use crate::{engine, Shared};

pub const KEY: &str = if cfg!(target_os = "macos") { "Alt+Space" } else { "Control+Shift+Space" };
pub const MODEL: &str = "kitten-asr-tiny";
const LONGEST: Duration = Duration::from_secs(5 * 60);
/// The size of the sign.
const SIGN: (f64, f64) = (320.0, 44.0);

pub enum Order {
    Press,
    Release,
    /// `multimodal-desktop --dictate`: once to start, once more to stop.
    Toggle,
    Cancel,
    /// The answer to the recording with this number.
    Answer(u64, Result<String, String>),
}

thread_local! {
    /// What takes keys from the system. On the app's main thread, as macOS and Windows want it, and there only while
    /// dictation is on: on X11 it wakes up 20 times a second.
    static KEYS: RefCell<Option<GlobalHotKeyManager>> = const { RefCell::new(None) };
}

/// Does this with it. No answer comes when the app is about to quit.
fn keys<T: Send + 'static>(app: &AppHandle, act: impl FnOnce(&mut Option<GlobalHotKeyManager>) -> T + Send + 'static) -> Option<T> {
    let (done, answer) = mpsc::channel();
    let act = move || {
        let _ = done.send(KEYS.with_borrow_mut(act));
    };
    app.run_on_main_thread(act).ok()?;
    answer.recv().ok()
}

/// Gives these back. On X11 the library only notes that, and tells the system with its next question to it. Without one,
/// no other program would get the last key any more. The second round asks one.
fn give_back(manager: &GlobalHotKeyManager, keys: &[HotKey]) {
    for key in keys.iter().chain(keys) {
        let _ = manager.unregister(*key);
    }
}

pub struct Dictation {
    orders: mpsc::Sender<Order>,
    /// The key that it has now, and whether it is down.
    key: Arc<Mutex<Option<(HotKey, bool)>>>,
    /// One change of the key at a time.
    change: Mutex<()>,
    /// Why it cannot be used, for its window.
    problem: Mutex<Option<String>>,
    sign: Mutex<Sign>,
    /// On X11 the text is there for the other apps only as long as this is.
    clipboard: Mutex<Option<arboard::Clipboard>>,
}

/// The small sign on the screen. Its page needs a moment the first time; it then says the newest message.
#[derive(Default)]
struct Sign {
    ready: bool,
    says: String,
    #[cfg(target_os = "linux")]
    notice: Option<crate::notice::Notice>,
}

impl Dictation {
    pub fn start(app: &AppHandle) -> Self {
        let (orders, received) = mpsc::channel();
        let app = app.clone();
        let answers = orders.clone();
        std::thread::spawn(move || {
            let mut pressed = false;
            for number in 0.. {
                while !pressed {
                    pressed = matches!(received.recv(), Ok(Order::Press | Order::Toggle));
                }
                pressed = false;
                let (state, says) = match dictate(&app, &received, &answers, number) {
                    Ok(done) => ("done", done.to_string()),
                    Err(why) => ("problem", why),
                };
                if !says.is_empty() {
                    bar(&app, state, &says);
                    let until = Instant::now() + Duration::from_secs(4);
                    // The next press does not wait for the sign to go.
                    while !pressed {
                        let Ok(order) = received.recv_timeout(until.saturating_duration_since(Instant::now())) else { break };
                        pressed = matches!(order, Order::Press | Order::Toggle);
                    }
                }
                if !pressed {
                    bar(&app, "", "");
                }
            }
        });
        let key = Arc::new(Mutex::new(None::<(HotKey, bool)>));
        let (own, pressed) = (key.clone(), orders.clone());
        GlobalHotKeyEvent::set_event_handler(Some(move |event: GlobalHotKeyEvent| {
            let mut own = own.lock().unwrap();
            let own = own.as_mut().filter(|(key, _)| key.id() == event.id).map(|(_, down)| *down = event.state == HotKeyState::Pressed);
            let _ = pressed.send(match event.state {
                _ if own.is_none() => Order::Cancel, // Escape
                HotKeyState::Pressed => Order::Press,
                HotKeyState::Released => Order::Release,
            });
        }));
        Dictation { orders, key, change: Mutex::default(), problem: Mutex::default(), sign: Mutex::default(), clipboard: Mutex::default() }
    }

    pub fn toggle(&self) {
        let _ = self.orders.send(Order::Toggle);
    }

    /// At the app's start. Whether something is wrong with the key.
    pub fn begin(&self, app: &AppHandle) -> bool {
        self.apply(app);
        self.problem.lock().unwrap().is_some()
    }

    /// Its window was closed. If that was while the person chose a key, none is taken.
    pub fn closed(&self, app: &AppHandle) {
        let _one = self.change.lock().unwrap();
        let on = app.state::<Arc<Shared>>().settings.lock().unwrap().dictation && !wayland();
        if on && self.key.lock().unwrap().is_none() {
            self.apply(app);
        }
    }

    /// Takes the key, or gives it back. A key that cannot be taken turns dictation off.
    fn apply(&self, app: &AppHandle) {
        let shared = app.state::<Arc<Shared>>();
        let (on, key) = {
            let settings = shared.settings.lock().unwrap();
            (settings.dictation, settings.dictation_key.clone())
        };
        self.free(app);
        let taken = if on && !wayland() { self.take(app, &key) } else { Ok(()) };
        let mut settings = shared.settings.lock().unwrap();
        settings.dictation &= taken.is_ok();
        settings.save();
        *self.problem.lock().unwrap() = taken.err();
    }

    fn take(&self, app: &AppHandle, key: &str) -> Result<(), String> {
        let key: HotKey = key.parse().map_err(|_| "This key cannot be used. Choose another.")?;
        *self.key.lock().unwrap() = Some((key, false)); // it can be pressed as soon as it is taken
        let taken = keys(app, move |keys| {
            let new = GlobalHotKeyManager::new()?;
            new.register(key)?;
            *keys = Some(new);
            Ok::<_, global_hotkey::Error>(())
        });
        if let Some(Err(_)) = taken {
            *self.key.lock().unwrap() = None;
            return Err("Another program already uses this key. Choose another, then turn dictation on.".into());
        }
        Ok(())
    }

    /// Without its key a recording would not end: it is dropped, and so is a text that is not typed yet.
    fn free(&self, app: &AppHandle) {
        let _ = self.orders.send(Order::Cancel);
        // A key that is given back while it is down goes on in the window in front: Space there turns the switch on again.
        let key = loop {
            let mut key = self.key.lock().unwrap();
            if !key.is_some_and(|(_, down)| down) {
                break key.take();
            }
            drop(key);
            std::thread::sleep(Duration::from_millis(10));
        };
        keys(app, move |keys| {
            // On X11 its end comes a moment later, and the key is wanted at once: by the window, or again.
            if let (Some(old), Some((key, _))) = (keys.take(), key) {
                give_back(&old, &[key]);
            }
        });
    }
}

/// Escape is this app's own only while it dictates. With the dictation key still held, it comes as Ctrl+Shift+Escape.
struct Escape<'a> {
    app: &'a AppHandle,
    keys: Vec<HotKey>,
}

impl<'a> Escape<'a> {
    fn take(app: &'a AppHandle) -> Self {
        let key = app.state::<Arc<Shared>>().settings.lock().unwrap().dictation_key.clone();
        let held = key.rsplit_once('+').map(|(held, _)| format!("{held}+Escape"));
        let wanted: Vec<HotKey> = ["Escape".to_string()].into_iter().chain(held).filter_map(|key| key.parse().ok()).collect();
        let these = wanted.clone();
        keys(app, move |keys| keys.iter().for_each(|keys| these.iter().for_each(|key| drop(keys.register(*key)))));
        Escape { app, keys: wanted }
    }
}

impl Drop for Escape<'_> {
    fn drop(&mut self) {
        let these = std::mem::take(&mut self.keys);
        keys(self.app, move |keys| keys.iter().for_each(|keys| give_back(keys, &these)));
    }
}

/// Windows keeps Ctrl+Shift+Escape for itself, so there the key is looked at.
fn escape_is_down() -> bool {
    #[cfg(windows)]
    return crate::keyboard::is_down(0x1b);
    #[cfg(not(windows))]
    false
}

/// There a program cannot take a key or type into another: `--dictate` starts and stops, and the text is copied. Only
/// there, as on macOS a program that may not use the microphone could otherwise use this app's.
pub fn wayland() -> bool {
    cfg!(target_os = "linux") && std::env::var_os("WAYLAND_DISPLAY").is_some_and(|display| !display.is_empty())
}

/// One recording, from the key to the typed text. What the sign says at the end, or why there is no text.
fn dictate(app: &AppHandle, orders: &mpsc::Receiver<Order>, answers: &mpsc::Sender<Order>, number: u64) -> Result<&'static str, String> {
    let model = {
        let shared = app.state::<Arc<Shared>>();
        let settings = shared.settings.lock().unwrap();
        settings.dictation.then(|| settings.dictation_model.clone())
    };
    let Some(model) = model else {
        open(app);
        return Ok("");
    };
    if !may_type(false) {
        open(app);
        return Err("macOS does not let Multimodal type yet.".into());
    }
    let mut front = if wayland() { None } else { Some(Front::here().map_err(|_| "The text could not be typed here.")?) };
    base(app)?;
    // A sleeping or wireless microphone can take seconds to start. "Listening…" waits for its first sound.
    #[cfg(feature = "e2e")]
    let pressed = Instant::now();
    if !bar(app, "starting", "One moment…") {
        return Err(no_sign(app));
    }
    if app.state::<Dictation>().problem.lock().unwrap().take().is_some() {
        // There was none before.
        if let Some(window) = app.get_webview_window("dictation") {
            let _ = window.eval("draw()");
        }
    }
    let microphone = Microphone::open()?;
    let _escape = Escape::take(app);
    let base = base(app)?;
    let Some(model) = on_disk(&get(&base, "/v1/models"), &model) else {
        open(app); // it offers the download
        return Err("Download a speech model first.".into());
    };
    load(&base, &model);

    let (started, mut looked) = (Instant::now(), None::<Instant>);
    let mut listening = false;
    let mut ended = "Writing…";
    loop {
        if !listening && microphone.hears() {
            listening = true;
            #[cfg(feature = "e2e")]
            eprintln!("dictation: listening {:.3} s after the press", pressed.elapsed().as_secs_f32());
            if !bar(app, "listening", "Listening…") {
                return Err(no_sign(app));
            }
        }
        match orders.recv_timeout(Duration::from_millis(if listening { 50 } else { 5 })) {
            Ok(Order::Release | Order::Toggle) => break,
            Ok(Order::Cancel) => return Ok(""),
            _ if escape_is_down() => return Ok(""),
            _ if microphone.gone() => ended = "The microphone stopped. Writing…",
            _ if started.elapsed() > LONGEST => ended = "Stopped after 5 minutes. Writing…",
            _ if looked.is_none_or(|at| at.elapsed() > Duration::from_millis(500)) => {
                looked = Some(Instant::now());
                let dictation = app.state::<Dictation>();
                if started.elapsed() > Duration::from_secs(5) && !dictation.sign.lock().unwrap().ready {
                    return Err(no_sign(app));
                }
                #[cfg(target_os = "linux")] // elsewhere a recording lasts only as long as its key is held
                if dictation.sign.lock().unwrap().notice.as_ref().is_some_and(|notice| notice.locked()) {
                    return Err("The screen was locked, so nothing was written.".into());
                }
                continue;
            }
            _ => continue,
        }
        break;
    }
    #[cfg(feature = "e2e")]
    let released = Instant::now();
    bar(app, "writing", ended);
    let (samples, rate) = microphone.stop();
    if samples.len() < rate as usize / 3 {
        return Err("That was too short. Speak while the sign says “Listening”.".into());
    }
    if samples.iter().all(|sample| sample.unsigned_abs() < 30) {
        return Err(if cfg!(target_os = "macos") {
            "The microphone gave no sound. Allow it in System Settings.".into()
        } else {
            "The microphone gave no sound.".into()
        });
    }
    #[cfg(feature = "e2e")]
    eprintln!("dictation: {model} with {:.2} s of sound", samples.len() as f32 / rate as f32);
    let base = self::base(app)?;
    let answers = answers.clone();
    std::thread::spawn(move || {
        let _ = answers.send(Order::Answer(number, transcribe(&base, &model, &wav(&samples, rate))));
    });
    let busy = || {
        bar(app, "writing", "Still writing the last one…");
    };
    let text = loop {
        match orders.recv() {
            Ok(Order::Answer(this, text)) if this == number => break text?,
            Ok(Order::Press | Order::Toggle) => busy(),
            Ok(Order::Cancel) | Err(_) => return Ok(""),
            _ => {}
        }
    };
    #[cfg(feature = "e2e")]
    eprintln!("dictation: answered {:.3} s after the release", released.elapsed().as_secs_f32());
    let text = one_line(&text);
    if text.is_empty() {
        return Err("No words were heard.".into());
    }
    let Some(front) = &mut front else {
        copy_on_wayland(&text)?;
        return Ok("Copied. Press Ctrl+V to paste.");
    };
    let (mut free, mut told) = (Instant::now(), false);
    let goes = |now: Now| {
        match orders.try_recv() {
            Ok(Order::Cancel) => return false,
            Ok(Order::Press) => busy(),
            _ => {}
        }
        if now != Now::Held {
            free = Instant::now();
        } else if !told && free.elapsed() > Duration::from_secs(1) {
            told = true;
            bar(app, "writing", "Let go of all keys to get the text.");
        }
        !escape_is_down()
    };
    let typed = type_text(front, &text, goes).map_err(|_| "The text could not be typed here.")?;
    #[cfg(feature = "e2e")]
    eprintln!("dictation: typed {:.3} s after the release", released.elapsed().as_secs_f32());
    let Typed::UpTo(at) = typed else { return Ok("") };
    let copied = copy(&text[at..]).map_err(|_| "Another window came to the front, so the text was dropped.")?;
    *app.state::<Dictation>().clipboard.lock().unwrap() = Some(copied);
    Ok(match (at, cfg!(target_os = "macos")) {
        (0, false) => "Another window is in front. Press Ctrl+V to paste the text.",
        (0, true) => "Another app is in front. Press Command+V to paste the text.",
        (_, false) => "Another window is in front. Press Ctrl+V to paste the rest.",
        (_, true) => "Another app is in front. Press Command+V to paste the rest.",
    })
}

/// Where this user's own engine answers. Asked each time: once it has ended, another program can take its port.
fn base(app: &AppHandle) -> Result<String, String> {
    own(app.state::<Arc<Shared>>().port.load(Ordering::Relaxed))
}

fn own(port: u16) -> Result<String, String> {
    (port != 0 && engine::ours(port)).then(|| format!("http://127.0.0.1:{port}")).ok_or("The engine is not running.".into())
}

/// No recording without a sign.
fn no_sign(app: &AppHandle) -> String {
    let why = if wayland() {
        "No recording is made without a sign on the screen, and this desktop shows no notifications."
    } else {
        "No recording is made without a sign on the screen, and it could not be shown."
    };
    *app.state::<Dictation>().problem.lock().unwrap() = Some(why.into());
    open(app);
    why.into()
}

/// On one line, as a line break would send a message in a chat, and without the signs that control a terminal.
fn one_line(text: &str) -> String {
    let text = text.replace(|sign: char| sign.is_control() || sign == '\u{feff}', " ");
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whether text can be typed now into the window that was in front at the key press.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Now {
    Free,
    /// With Ctrl, Shift, Alt or the Windows or Command key down a letter could be a command.
    Held,
    /// Another window is in front.
    Away,
}

pub trait Keyboard {
    /// How much goes without another look at the keys and the window, in UTF-16 units. See `block`.
    const STEP: usize;
    fn now(&mut self) -> Result<Now, Box<dyn Error>>;
    /// Whether it went to that window. Otherwise it went nowhere.
    fn write(&mut self, part: &str) -> Result<bool, Box<dyn Error>>;
}

#[derive(Debug, PartialEq)]
pub enum Typed {
    All,
    Cancelled,
    /// Then another window was in front.
    UpTo(usize),
}

/// Long text takes some seconds: `goes` is asked on the way whether to go on.
pub fn type_text<K: Keyboard>(keyboard: &mut K, text: &str, mut goes: impl FnMut(Now) -> bool) -> Result<Typed, Box<dyn Error>> {
    let mut at = 0;
    while at < text.len() {
        let now = keyboard.now()?;
        if !goes(now) {
            return Ok(Typed::Cancelled);
        }
        match now {
            Now::Held => std::thread::sleep(Duration::from_millis(10)),
            Now::Away => return Ok(Typed::UpTo(at)),
            Now::Free => {
                let block = block(&text[at..], K::STEP);
                if keyboard.write(block)? {
                    at += block.len();
                }
            }
        }
    }
    Ok(Typed::All)
}

/// The start of the text: as many whole characters as fit into so many UTF-16 units. An accent belongs to its letter,
/// and a family emoji is one character. If not even one fits, as many of its code points as do, and at least one.
fn block(text: &str, most: usize) -> &str {
    let fits = |end: &usize| text[..*end].encode_utf16().count() <= most;
    let whole = text.grapheme_indices(true).map(|(at, one)| at + one.len()).take_while(fits).last();
    let points = || text.char_indices().map(|(at, one)| at + one.len_utf8());
    let end = whole.or_else(|| points().take_while(fits).last()).or_else(|| points().next());
    &text[..end.unwrap_or_default()]
}

/// Whether the system lets this app type. macOS asks for it once, when `ask`.
#[cfg(target_os = "macos")]
fn may_type(ask: bool) -> bool {
    enigo::Enigo::new(&enigo::Settings { open_prompt_to_get_permissions: ask, ..Default::default() }).is_ok()
}

#[cfg(not(target_os = "macos"))]
fn may_type(_ask: bool) -> bool {
    true
}

/// Programs that keep a history of the clipboard are asked to leave the text out, and Windows also its cloud.
fn copy(text: &str) -> Result<arboard::Clipboard, arboard::Error> {
    #[cfg(target_os = "macos")]
    use arboard::SetExtApple;
    #[cfg(target_os = "linux")]
    use arboard::SetExtLinux;
    #[cfg(windows)]
    use arboard::SetExtWindows;
    let mut clipboard = arboard::Clipboard::new()?;
    let set = clipboard.set().exclude_from_history();
    #[cfg(windows)]
    let set = set.exclude_from_cloud();
    set.text(text)?;
    Ok(clipboard)
}

/// wl-copy keeps the text for the other apps; a window without the keyboard may not. Before 2.3 it cannot ask histories
/// to leave the text out, and refuses to be told.
fn copy_on_wayland(text: &str) -> Result<(), String> {
    let copy = |args: &[&str]| {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut child = Command::new("wl-copy").args(args).stdin(Stdio::piped()).stderr(Stdio::null()).spawn()?;
        let written = child.stdin.take().is_some_and(|mut pipe| pipe.write_all(text.as_bytes()).is_ok());
        Ok::<_, std::io::Error>(child.wait()?.success() && written)
    };
    match copy(&["--sensitive"]).and_then(|copied| if copied { Ok(true) } else { copy(&[]) }) {
        Ok(true) => Ok(()),
        Ok(false) => Err("The text could not be copied.".into()),
        Err(_) => Err("Install wl-clipboard, so that the text can be copied.".into()),
    }
}

fn get(base: &str, path: &str) -> Value {
    crate::track::get_json(base, path)
}

/// The model with a precision that is on the disk: its default one, if that is there.
fn on_disk(models: &Value, id: &str) -> Option<String> {
    let model = models["data"].as_array()?.iter().find(|model| model["id"] == id)?;
    let there = model["pulled_precisions"].as_array()?;
    let precision = there.iter().find(|one| **one == model["default_precision"]).or(there.first())?;
    Some(format!("{id}:{}", precision.as_str()?))
}

/// Loads it while the person speaks: a model loads on its first request.
fn load(base: &str, model: &str) {
    let loaded = get(base, "/v1/models/loaded");
    if !loaded["data"].as_array().is_some_and(|all| all.iter().any(|one| one["id"] == model)) {
        let (base, model) = (base.to_string(), model.to_string());
        std::thread::spawn(move || transcribe(&base, &model, &wav(&[0; 1600], 16000)));
    }
}

fn transcribe(base: &str, model: &str, sound: &[u8]) -> Result<String, String> {
    const EDGE: &str = "multimodal-desktop-dictation";
    let mut body = Vec::with_capacity(sound.len() + 1024);
    // vad: a recording without speech gets no text, where a model alone can make some up.
    for (name, value) in [("model", model), ("vad", "true")] {
        body.extend(format!("--{EDGE}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").bytes());
    }
    body.extend(format!("--{EDGE}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"dictation.wav\"\r\nContent-Type: audio/wav\r\n\r\n").bytes());
    body.extend(sound);
    body.extend(format!("\r\n--{EDGE}--\r\n").bytes());
    // What went wrong is not named in detail: an answer could repeat what was said.
    let failed = "The text could not be written. Try the model under Transcribe.";
    let mut reply = engine::local_agent(None)
        .post(format!("{base}/v1/audio/transcriptions"))
        .header("Content-Type", format!("multipart/form-data; boundary={EDGE}"))
        .send(&body[..])
        .map_err(|error| if matches!(error, ureq::Error::StatusCode(_)) { failed } else { "The engine does not answer." })?;
    let text = reply.body_mut().read_to_string().map_err(|_| failed)?;
    let said: Value = serde_json::from_str(&text).map_err(|_| failed)?;
    said["text"].as_str().map(str::to_string).ok_or(failed.into())
}

/// What the default microphone hears, from `open` to `stop`, as one channel.
struct Microphone {
    stream: cpal::Stream,
    rate: u32,
    heard: Arc<Mutex<Heard>>,
}

struct Heard {
    samples: Vec<i16>,
    last: Instant,
    failed: bool,
}

impl Microphone {
    fn open() -> Result<Self, String> {
        // Without a microphone macOS names a device that does not exist, and Linux what the computer plays.
        let hears = |device: &cpal::Device| device.supports_input() && !device.id().is_ok_and(|id| id.to_string().ends_with(".monitor"));
        let device = cpal::default_host().default_input_device().filter(hears).ok_or("No microphone was found.")?;
        let config = device.default_input_config().map_err(|_| "The microphone cannot be used.")?;
        let heard = Arc::new(Mutex::new(Heard { samples: Vec::new(), last: Instant::now(), failed: false }));
        let stream = match config.sample_format() {
            cpal::SampleFormat::F32 => Self::stream::<f32>(&device, &config, &heard),
            cpal::SampleFormat::I16 => Self::stream::<i16>(&device, &config, &heard),
            cpal::SampleFormat::I32 => Self::stream::<i32>(&device, &config, &heard),
            cpal::SampleFormat::U8 => Self::stream::<u8>(&device, &config, &heard),
            _ => return Err("The microphone cannot be used.".into()),
        };
        let stream = stream.and_then(|stream| stream.play().map(|()| stream)).map_err(|error| match error.kind() {
            cpal::ErrorKind::PermissionDenied => "Allow the microphone in the system's settings first.",
            _ => "The microphone cannot be used.",
        })?;
        Ok(Microphone { stream, rate: config.sample_rate(), heard })
    }

    fn stream<T>(device: &cpal::Device, config: &cpal::SupportedStreamConfig, heard: &Arc<Mutex<Heard>>) -> Result<cpal::Stream, cpal::Error>
    where
        T: cpal::SizedSample,
        i16: cpal::FromSample<T>,
    {
        use cpal::Sample;
        let channels = config.channels().max(1) as usize;
        let (hears, fails) = (heard.clone(), heard.clone());
        let hear = move |data: &[T], _: &cpal::InputCallbackInfo| {
            let mut heard = hears.lock().unwrap();
            let one = |frame: &[T]| (frame.iter().map(|sample| i32::from(i16::from_sample(*sample))).sum::<i32>() / channels as i32) as i16;
            heard.samples.extend(data.chunks(channels).map(one));
            heard.last = Instant::now();
        };
        let fail = move |error: cpal::Error| {
            use cpal::ErrorKind::{DeviceChanged, RealtimeDenied, Xrun};
            if !matches!(error.kind(), DeviceChanged | RealtimeDenied | Xrun) {
                fails.lock().unwrap().failed = true;
            }
        };
        // PulseAudio else hands over the sound in blocks of up to 2 seconds. With shorter ones than this, a busy
        // computer is late for some, and they are lost.
        let buffer_size = match *config.buffer_size() {
            cpal::SupportedBufferSize::Range { min, max } if cfg!(target_os = "linux") => {
                cpal::BufferSize::Fixed((config.sample_rate() / 10).clamp(min, max))
            }
            _ => cpal::BufferSize::Default,
        };
        device.build_input_stream(cpal::StreamConfig { buffer_size, ..config.clone().into() }, hear, fail, None)
    }

    fn hears(&self) -> bool {
        !self.heard.lock().unwrap().samples.is_empty()
    }

    /// Unplugged, or silent for so long that it must be.
    fn gone(&self) -> bool {
        let heard = self.heard.lock().unwrap();
        heard.failed || heard.last.elapsed() > Duration::from_secs(3)
    }

    /// The end of the last word comes with the next block of sound.
    fn stop(self) -> (Vec<i16>, u32) {
        let now = Instant::now();
        while self.heard.lock().unwrap().last < now && now.elapsed() < Duration::from_millis(250) {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(self.stream);
        let samples = std::mem::take(&mut self.heard.lock().unwrap().samples);
        (samples, self.rate)
    }
}

fn wav(samples: &[i16], rate: u32) -> Vec<u8> {
    let bytes = samples.len() as u32 * 2;
    let mut wav = Vec::with_capacity(44 + bytes as usize);
    wav.extend(b"RIFF");
    wav.extend((36 + bytes).to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0"); // 16 bytes that say: PCM, one channel
    wav.extend(rate.to_le_bytes());
    wav.extend((rate * 2).to_le_bytes());
    wav.extend(b"\x02\0\x10\0data"); // 2 bytes a sample, 16 bits
    wav.extend(bytes.to_le_bytes());
    wav.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
    wav
}

/// What the sign at the bottom of the screen says. It never takes the keyboard. Without a `state` it goes.
/// Whether there is a sign; the first time its page is still on the way.
fn bar(app: &AppHandle, state: &str, text: &str) -> bool {
    #[cfg(feature = "e2e")]
    eprintln!("bar: {state} {text}");
    let sign = &app.state::<Dictation>().sign;
    #[cfg(target_os = "linux")]
    if wayland() {
        // A window would take the keyboard there.
        let mut sign = sign.lock().unwrap();
        if sign.notice.is_none() {
            sign.notice = crate::notice::Notice::new(app.state::<Dictation>().orders.clone()).ok();
        }
        sign.ready = sign.notice.as_mut().is_some_and(|notice| notice.show(state, text).is_ok());
        return sign.ready;
    }
    let ready = {
        let mut sign = sign.lock().unwrap();
        sign.says = if state.is_empty() { String::new() } else { format!("show({}, {})", json!(state), json!(text)) };
        sign.ready
    };
    match app.get_webview_window("bar") {
        Some(window) if ready => show(&window),
        None if !state.is_empty() => return make_bar(app),
        _ => {} // its page is on the way
    }
    true
}

fn show(bar: &WebviewWindow) {
    let app = bar.app_handle();
    let says = app.state::<Dictation>().sign.lock().unwrap().says.clone();
    if says.is_empty() {
        let _ = bar.hide();
        return;
    }
    let _ = bar.eval(says);
    let at = app.cursor_position().ok().and_then(|at| app.monitor_from_point(at.x, at.y).ok().flatten());
    if let Some(screen) = at {
        let area = screen.work_area();
        let pixels = |size: f64| (size * screen.scale_factor()) as i32;
        let x = area.position.x + (area.size.width as i32 - pixels(SIGN.0)) / 2;
        let y = area.position.y + area.size.height as i32 - pixels(SIGN.1 + 24.0);
        let _ = bar.set_position(PhysicalPosition::new(x, y));
    }
    let _ = bar.show();
}

fn make_bar(app: &AppHandle) -> bool {
    let window = WebviewWindowBuilder::new(app, "bar", WebviewUrl::App("bar.html".into()))
        .title("Dictation")
        .on_page_load(|window, page| {
            if page.event() == PageLoadEvent::Finished {
                window.state::<Dictation>().sign.lock().unwrap().ready = true;
                show(&window);
            }
        })
        .inner_size(SIGN.0, SIGN.1)
        .min_inner_size(SIGN.0, SIGN.1) // GTK makes a window that cannot be resized 200 high
        .max_inner_size(SIGN.0, SIGN.1)
        .decorations(false)
        .always_on_top(true)
        .visible_on_all_workspaces(true)
        .skip_taskbar(true)
        .focusable(false)
        .focused(false)
        .visible(false);
    let Ok(_window) = window.build() else { return false };
    #[cfg(not(target_os = "macos"))]
    let _ = _window.remove_menu();
    true
}

pub fn open(app: &AppHandle) {
    crate::open(app, "dictation", "Dictation", (560.0, 560.0));
}

/// What the Dictation window shows.
#[tauri::command]
pub async fn dictation(app: AppHandle) -> Value {
    let models = base(&app).map_or(vec![], |base| models(&base));
    let shared = app.state::<Arc<Shared>>();
    let settings = shared.settings.lock().unwrap();
    let problem = app.state::<Dictation>().problem.lock().unwrap().clone();
    let command = std::env::var("APPIMAGE").unwrap_or("multimodal-desktop".into());
    json!({"on": settings.dictation, "key": settings.dictation_key, "models": models, "model": settings.dictation_model, "problem": problem,
           "wayland": wayland().then_some(command), "mac": cfg!(target_os = "macos"), "may_type": may_type(false)})
}

/// The models that write what is said, with the languages of those that have a list of them.
fn models(base: &str) -> Vec<Value> {
    let mut models = get(base, "/v1/models")["data"].take();
    let write = |model: &mut Value| {
        let about = if model["kind"] == "transcription" { get(base, &format!("/v1/models/{}", model["id"].as_str()?)) } else { Value::Null };
        model["languages"] = about["params"]["language"]["values"].clone();
        about["features"]["transcription"].is_string().then(|| model.take())
    };
    models.as_array_mut().into_iter().flatten().filter_map(write).collect()
}

/// The person turned it on or off, or chose a key. While they choose one, `key` is empty and no key is taken.
#[tauri::command]
pub async fn dictation_set(app: AppHandle, on: bool, key: String) {
    let dictation = app.state::<Dictation>();
    let one = dictation.change.lock().unwrap();
    if key.is_empty() {
        return dictation.free(&app);
    }
    {
        let shared = app.state::<Arc<Shared>>();
        let mut settings = shared.settings.lock().unwrap();
        (settings.dictation, settings.dictation_key) = (on, key);
        settings.save(); // the rest may wait for the person to let go of the key
    }
    dictation.apply(&app);
    drop(one);
    if on {
        may_type(true);
        // macOS asks for the microphone now, not during the first sentence. A slow one does not hold up the next click.
        std::thread::spawn(|| drop(Microphone::open()));
    }
}

/// The list of the apps that may type into others. Its name in System Settings differs between the versions of macOS.
#[tauri::command]
pub fn dictation_permit() {
    engine::browse("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility");
}

#[tauri::command]
pub fn dictation_model(shared: State<Arc<Shared>>, id: String) {
    let mut settings = shared.settings.lock().unwrap();
    settings.dictation_model = id;
    settings.save();
}

/// Starts the download of a model, and shows the page's list of models: there it can be followed and stopped.
#[tauri::command]
pub async fn dictation_download(app: AppHandle, model: String) {
    let Ok(base) = base(&app) else { return };
    let wanted = json!({"model": model}).to_string();
    let _ = engine::local_agent(None).post(format!("{base}/v1/models/pull")).header("Content-Type", "application/json").send(wanted);
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.eval("location.hash = 'models'");
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_model_has_a_precision_that_is_on_the_disk() {
        let model = |id: &str, there: &[&str]| json!({"id": id, "default_precision": "bf16", "pulled_precisions": there});
        let models = json!({"data": [model("tiny", &["int4", "bf16"]), model("small", &["int8", "int4"]), model("medium", &[])]});
        let found = ["tiny", "small", "medium", "large"].map(|id| on_disk(&models, id));
        assert_eq!(found, [Some("tiny:bf16".into()), Some("small:int8".into()), None, None]);
        assert_eq!(on_disk(&Value::Null, "tiny"), None);
    }

    #[test]
    fn nothing_is_sent_to_a_port_without_our_engine() {
        let other = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        assert!(own(other.local_addr().unwrap().port()).is_err());
        assert!(own(0).is_err());
    }

    #[test]
    fn the_text_is_one_line_without_control_signs() {
        assert_eq!(one_line(" rm x\r\n\ty\u{1b}[2J\u{3}\u{8}\u{9b}a\u{2028}b\u{0} \u{feff}"), "rm x y [2J a b");
        assert_eq!(one_line("\u{feff}\n"), "");
        assert_eq!(one_line("Größe, 你好 नमस्ते 😀"), "Größe, 你好 नमस्ते 😀");
    }

    /// Says what comes next each time it is asked, and `Free` after that.
    struct Pretend(Vec<Now>, String);

    impl Keyboard for Pretend {
        const STEP: usize = 2;
        fn now(&mut self) -> Result<Now, Box<dyn Error>> {
            Ok(if self.0.is_empty() { Now::Free } else { self.0.remove(0) })
        }
        fn write(&mut self, part: &str) -> Result<bool, Box<dyn Error>> {
            self.1.push_str(part);
            self.1.push('|');
            Ok(true)
        }
    }

    #[test]
    fn nothing_is_typed_while_a_key_is_held_or_into_another_window() {
        use Now::{Away, Free, Held};
        let run = |script: &[Now], goes: &mut dyn FnMut(Now) -> bool| {
            let mut keyboard = Pretend(script.to_vec(), String::new());
            let typed = type_text(&mut keyboard, "größer", goes).unwrap();
            (typed, keyboard.1)
        };
        let mut asked = vec![];
        let held = run(&[Held, Held, Free, Held, Free, Free], &mut |now| {
            asked.push(now);
            true
        });
        assert_eq!((held, asked), ((Typed::All, "gr|öß|er|".into()), vec![Held, Held, Free, Held, Free, Free]));
        let away = run(&[Free, Free, Away], &mut |_| true);
        assert_eq!(away, (Typed::UpTo("größ".len()), "gr|öß|".into()));
        assert_eq!(run(&[Away], &mut |_| true), (Typed::UpTo(0), String::new()));
        assert_eq!(run(&[Free, Held], &mut |now| now != Held), (Typed::Cancelled, "gr|".into()));
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "needs an X server"]
    fn other_programs_get_the_keys_back_at_once() {
        std::mem::forget(Front::here()); // Xvfb begins anew when nobody is connected
        for keys in [&["Escape"][..], &["Escape", "Control+Shift+Escape"]] {
            let keys: Vec<HotKey> = keys.iter().map(|key| key.parse().unwrap()).collect();
            let (own, other) = (GlobalHotKeyManager::new().unwrap(), GlobalHotKeyManager::new().unwrap());
            for key in &keys {
                own.register(*key).unwrap();
                assert!(other.register(*key).is_err());
            }
            give_back(&own, &keys);
            for key in &keys {
                other.register(*key).unwrap();
            }
            give_back(&other, &keys);
        }
    }

    /// Writes down each block. Like macOS it takes only so many UTF-16 units of one.
    struct Blocks<const MOST: usize>(Vec<String>);

    impl<const MOST: usize> Keyboard for Blocks<MOST> {
        const STEP: usize = MOST;
        fn now(&mut self) -> Result<Now, Box<dyn Error>> {
            Ok(Now::Free)
        }
        fn write(&mut self, part: &str) -> Result<bool, Box<dyn Error>> {
            let units: Vec<u16> = part.encode_utf16().take(MOST).collect();
            self.0.push(String::from_utf16_lossy(&units));
            Ok(true)
        }
    }

    #[test]
    fn no_letter_is_lost_between_two_blocks() {
        let family = "👨🏽\u{200d}👩🏽\u{200d}👧🏽"; // one character of 14 units
        let large = "👨🏽\u{200d}👩🏽\u{200d}👧🏽\u{200d}👦🏽\u{200d}👶🏽"; // of 24
        let x = |count| "x".repeat(count);
        let blocks = |text: &str| {
            let mut keyboard = Blocks::<20>(vec![]);
            assert_eq!(type_text(&mut keyboard, text, |_| true).unwrap(), Typed::All);
            assert_eq!(keyboard.0.concat(), text);
            keyboard.0
        };
        assert_eq!(blocks(""), [""; 0]);
        assert_eq!(blocks(&x(45)), [x(20), x(20), x(5)]);
        assert_eq!(blocks(&(x(18) + "😀!")), [x(18) + "😀", "!".into()]);
        assert_eq!(blocks(&(x(19) + "😀!")), [x(19), "😀!".into()]);
        assert_eq!(blocks(&(x(17) + "👍🏽!")), [x(17), "👍🏽!".into()]);
        assert_eq!(blocks(&(x(10) + family + family)), [x(10), family.into(), family.into()]);
        assert_eq!(blocks(&(x(19) + "e\u{301}!")), [x(19), "e\u{301}!".into()]);
        assert_eq!(blocks("السلام عليكم ورحمة الله"), ["السلام عليكم ورحمة ا", "لله"]);
        assert_eq!(blocks(&("ا".repeat(19) + "بّ")), ["ا".repeat(19), "بّ".into()]);
        // Longer than a block: cut inside, but never inside a code point.
        assert_eq!(blocks(&(x(3) + large + "!")), [x(3), "👨🏽\u{200d}👩🏽\u{200d}👧🏽\u{200d}👦🏽\u{200d}".into(), "👶🏽!".into()]);
        // X11 types one code point at a time.
        let text = x(2) + "e\u{301}ب" + "ّ" + large;
        let mut rest = text.as_str();
        while !rest.is_empty() {
            assert_eq!(block(rest, 1).chars().count(), 1);
            rest = &rest[block(rest, 1).len()..];
        }
    }

    #[test]
    fn the_sound_is_a_wav_file() {
        let sound = wav(&[1, -2, 3], 48000);
        assert_eq!((&sound[..4], &sound[8..16], sound.len()), (&b"RIFF"[..], &b"WAVEfmt "[..], 44 + 6));
        assert_eq!(u32::from_le_bytes(sound[4..8].try_into().unwrap()), 36 + 6);
        assert_eq!(u32::from_le_bytes(sound[24..28].try_into().unwrap()), 48000);
        assert_eq!(&sound[44..], [1, 0, 254, 255, 3, 0]);
    }
}
