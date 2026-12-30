//! Dictation: hold a key, speak, let go, and the words are typed into the app you are in.
//! The sound is kept in memory, goes to the server on this computer and is dropped, and so is the text. Neither is
//! written to a file, a log or the statistics.

use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde_json::{json, Value};
use tauri::webview::PageLoadEvent;
use tauri::{AppHandle, Manager, PhysicalPosition, State, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};

use crate::{engine, Shared};

pub const KEY: &str = if cfg!(target_os = "macos") { "Alt+Space" } else { "Control+Shift+Space" };
const LONGEST: Duration = Duration::from_secs(5 * 60);
/// The page's own list of models that write no words, and the model it starts with.
const WORDLESS: [&str; 3] = ["ast-audioset", "nemotron-3-diarization", "wespeaker-resnet34-lm"];
const FIRST: &str = "kitten-asr-tiny";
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

pub struct Dictation {
    orders: mpsc::Sender<Order>,
    /// Why the key could not be used.
    problem: Mutex<Option<String>>,
    sign: Mutex<Sign>,
}

/// The small sign on the screen. Its page needs a moment the first time; it then says the newest message.
#[derive(Default)]
struct Sign {
    ready: bool,
    says: String,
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
                let ended = dictate(&app, &received, &answers, number);
                if let Err(why) = ended {
                    bar(&app, "problem", &why);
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
        Dictation { orders, problem: Mutex::default(), sign: Mutex::default() }
    }

    pub fn toggle(&self) {
        let _ = self.orders.send(Order::Toggle);
    }

    /// At the app's start. Whether something is wrong with the key.
    pub fn begin(&self, app: &AppHandle) -> bool {
        self.apply(app);
        self.problem.lock().unwrap().is_some()
    }

    /// Takes the key, or gives it back. A key that cannot be taken turns dictation off.
    pub fn apply(&self, app: &AppHandle) {
        let shared = app.state::<Arc<Shared>>();
        let (on, key) = {
            let settings = shared.settings.lock().unwrap();
            (settings.dictation, settings.dictation_key.clone())
        };
        let taken = if on && !wayland() { take(app, &key, &self.orders) } else { free(app) };
        let mut settings = shared.settings.lock().unwrap();
        settings.dictation &= taken.is_ok();
        settings.save();
        *self.problem.lock().unwrap() = taken.err();
    }
}

fn free(app: &AppHandle) -> Result<(), String> {
    let _ = app.global_shortcut().unregister_all();
    Ok(())
}

fn take(app: &AppHandle, key: &str, orders: &mpsc::Sender<Order>) -> Result<(), String> {
    free(app)?;
    let shortcut: Shortcut = key.parse().map_err(|_| "This key cannot be used. Choose another.")?;
    let orders = orders.clone();
    let pressed = move |_: &AppHandle, _: &Shortcut, event: tauri_plugin_global_shortcut::ShortcutEvent| {
        let _ = orders.send(if event.state == ShortcutState::Pressed { Order::Press } else { Order::Release });
    };
    app.global_shortcut()
        .on_shortcut(shortcut, pressed)
        .map_err(|_| "Another program already uses this key. Choose another, then turn dictation on.".to_string())
}

/// Escape is this app's own only while it dictates. With the dictation key still held, it comes as Ctrl+Shift+Escape.
struct Escape<'a> {
    app: &'a AppHandle,
    keys: Vec<String>,
}

impl<'a> Escape<'a> {
    fn take(app: &'a AppHandle, orders: &mpsc::Sender<Order>) -> Self {
        let key = app.state::<Arc<Shared>>().settings.lock().unwrap().dictation_key.clone();
        let mut keys = vec!["Escape".to_string()];
        keys.extend(key.rsplit_once('+').map(|(held, _)| format!("{held}+Escape")));
        for key in &keys {
            let cancel = orders.clone();
            let _ = app.global_shortcut().on_shortcut(key.as_str(), move |_, _, _| {
                let _ = cancel.send(Order::Cancel);
            });
        }
        Escape { app, keys }
    }
}

impl Drop for Escape<'_> {
    fn drop(&mut self) {
        for key in &self.keys {
            let _ = self.app.global_shortcut().unregister(key.as_str());
        }
    }
}

/// Windows keeps Ctrl+Shift+Escape for itself, so there the key is looked at.
fn escape_is_down() -> bool {
    #[cfg(windows)]
    return is_down(0x1b);
    #[cfg(not(windows))]
    false
}

/// There a program cannot take a key or type into another: `--dictate` starts and stops, and the text is copied.
fn wayland() -> bool {
    cfg!(target_os = "linux") && std::env::var_os("WAYLAND_DISPLAY").is_some_and(|display| !display.is_empty())
}

/// One recording, from the key to the typed text. An error is one short sentence for the bar.
fn dictate(app: &AppHandle, orders: &mpsc::Receiver<Order>, answers: &mpsc::Sender<Order>, number: u64) -> Result<(), String> {
    let shared = app.state::<Arc<Shared>>();
    if !shared.settings.lock().unwrap().dictation {
        open(app);
        return Ok(());
    }
    if !may_type(false) {
        open(app);
        return Err("macOS does not let Multimodal type yet.".into());
    }
    let port = shared.port.load(Ordering::Relaxed);
    if port == 0 {
        return Err("The engine is not running.".into());
    }
    // A sleeping or wireless microphone can take seconds to start. "Listening…" waits for its first sound.
    #[cfg(feature = "e2e")]
    let pressed = Instant::now();
    bar(app, "starting", "One moment…");
    let microphone = Microphone::open()?;
    let _escape = Escape::take(app, answers);
    let base = format!("http://127.0.0.1:{port}");
    let (models, at) = models(app, &base);
    let Some(model) = at.map(|at| &models[at]).filter(|model| model.here) else {
        open(app); // it offers the download
        return Err("Download a speech model first.".into());
    };
    model.load(&base);

    let started = Instant::now();
    let mut listening = false;
    let mut ended = "Writing…";
    loop {
        if !listening && microphone.hears() {
            listening = true;
            #[cfg(feature = "e2e")]
            eprintln!("dictation: listening {:.3} s after the press", pressed.elapsed().as_secs_f32());
            bar(app, "listening", "Listening…");
        }
        match orders.recv_timeout(Duration::from_millis(if listening { 50 } else { 5 })) {
            Ok(Order::Release | Order::Toggle) => break,
            Ok(Order::Cancel) => return Ok(()),
            _ if escape_is_down() => return Ok(()),
            _ if microphone.gone() => ended = "The microphone stopped. Writing…",
            _ if started.elapsed() > LONGEST => ended = "Stopped after 5 minutes. Writing…",
            _ => continue,
        }
        break;
    }
    #[cfg(feature = "e2e")]
    let released = Instant::now();
    bar(app, "writing", ended);
    let (samples, rate) = microphone.stop();
    if samples.len() < rate as usize / 3 {
        return Err("Hold the key while you speak.".into());
    }
    if samples.iter().all(|sample| sample.unsigned_abs() < 30) {
        return Err(if cfg!(target_os = "macos") {
            "The microphone gave no sound. Allow it in System Settings.".into()
        } else {
            "The microphone gave no sound.".into()
        });
    }
    #[cfg(feature = "e2e")]
    eprintln!("dictation: {} with {:.2} s of sound", model.key, samples.len() as f32 / rate as f32);
    let (answers, model) = (answers.clone(), model.clone());
    std::thread::spawn(move || {
        let _ = answers.send(Order::Answer(number, model.write(&base, &wav(&samples, rate))));
    });
    let text = loop {
        match orders.recv() {
            Ok(Order::Answer(this, text)) if this == number => break text?,
            Ok(Order::Cancel) | Err(_) => return Ok(()),
            _ => {}
        }
    };
    #[cfg(feature = "e2e")]
    eprintln!("dictation: answered {:.3} s after the release", released.elapsed().as_secs_f32());
    // On one line: a line break would send a message in a chat.
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return Err("No words were heard.".into());
    }
    if wayland() {
        copy(&text)?;
        bar(app, "done", "Copied. Press Ctrl+V to paste.");
        return Ok(());
    }
    // With Ctrl or Shift still down the letters would be commands.
    while held() {
        if let Ok(Order::Cancel) = orders.recv_timeout(Duration::from_millis(10)) {
            return Ok(());
        }
    }
    type_text(&text, || matches!(orders.try_recv(), Ok(Order::Cancel)))?;
    #[cfg(feature = "e2e")]
    eprintln!("dictation: typed {:.3} s after the release", released.elapsed().as_secs_f32());
    Ok(())
}

/// Long text takes some seconds: `cancelled` is asked on the way.
fn type_text(text: &str, cancelled: impl Fn() -> bool) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    let typed = crate::x11::type_text(text, cancelled).is_ok();
    #[cfg(not(target_os = "linux"))]
    let typed = enigo::Enigo::new(&enigo::Settings::default()).is_ok_and(|mut keyboard| {
        text.split_inclusive(' ').take_while(|_| !cancelled()).all(|word| enigo::Keyboard::text(&mut keyboard, word).is_ok())
    });
    typed.then_some(()).ok_or("The text could not be typed here.".into())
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

/// Whether Ctrl, Shift, Alt or the Windows or Command key is down.
#[cfg(target_os = "linux")]
use crate::x11::held;

#[cfg(windows)]
fn held() -> bool {
    [0x10, 0x11, 0x12, 0x5b, 0x5c].into_iter().any(is_down) // Shift, Ctrl, Alt, both Windows keys
}

#[cfg(windows)]
fn is_down(key: i32) -> bool {
    #[link(name = "user32")]
    extern "system" {
        fn GetAsyncKeyState(key: i32) -> i16;
    }
    unsafe { GetAsyncKeyState(key) < 0 }
}

#[cfg(target_os = "macos")]
fn held() -> bool {
    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn CGEventSourceFlagsState(state: i32) -> u64;
    }
    unsafe { CGEventSourceFlagsState(0) & 0x1e_0000 != 0 } // Shift, Control, Option, Command
}

/// wl-copy keeps the text for the other apps; a window without the keyboard may not.
fn copy(text: &str) -> Result<(), String> {
    use std::io::Write;
    let missing = |_| "Install wl-clipboard, so that the text can be copied.".to_string();
    let mut child = std::process::Command::new("wl-copy").stdin(std::process::Stdio::piped()).spawn().map_err(missing)?;
    let written = child.stdin.take().is_some_and(|mut pipe| pipe.write_all(text.as_bytes()).is_ok());
    let copied = child.wait().is_ok_and(|status| status.success());
    (written && copied).then_some(()).ok_or("The text could not be copied.".into())
}

/// A model that writes what is said.
#[derive(Clone)]
struct Model {
    id: String,
    /// The model and its precision, as a request names them.
    key: String,
    device: Option<String>,
    name: String,
    /// On the disk. Otherwise `bytes` is what it takes to download.
    here: bool,
    bytes: u64,
    /// The only languages it writes, if it has a list of them.
    languages: Vec<String>,
    /// The one it writes, if the person set it under Transcribe. Otherwise it finds out by itself.
    language: Option<String>,
}

impl Model {
    /// Loads it while the person speaks: a model loads on its first request.
    fn load(&self, base: &str) {
        let loaded = get(base, "/v1/models/loaded");
        if loaded["data"].as_array().is_some_and(|all| all.iter().any(|one| one["id"] == *self.key)) {
            return;
        }
        let (base, silence, model) = (base.to_string(), wav(&[0; 1600], 16000), self.clone());
        std::thread::spawn(move || model.write(&base, &silence));
    }

    fn write(&self, base: &str, sound: &[u8]) -> Result<String, String> {
        const EDGE: &str = "multimodal-desktop-dictation";
        let mut body = Vec::with_capacity(sound.len() + 1024);
        // vad: a recording without speech gets no text, where a model alone can make some up.
        let device = self.device.as_deref().map(|device| ("device", device));
        let language = self.language.as_deref().map(|language| ("language", language));
        for (name, value) in [("model", self.key.as_str()), ("vad", "true")].into_iter().chain(device).chain(language) {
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
}

fn get(base: &str, path: &str) -> Value {
    crate::track::get_json(base, path)
}

/// The models the person can choose from, and which of them writes: None only when none runs here.
fn models(app: &AppHandle, base: &str) -> (Vec<Model>, Option<usize>) {
    let own = app.state::<Arc<Shared>>().settings.lock().unwrap().dictation_model.clone();
    let (send, saved) = mpsc::channel();
    if let Some(page) = app.get_webview_window("main") {
        let read = "[localStorage.getItem('transcription-model'), JSON.parse(localStorage.getItem('settings')), navigator.language]";
        let _ = page.eval_with_callback(read, move |reply| {
            let _ = send.send(reply);
        });
    }
    let saved = saved.recv_timeout(Duration::from_secs(1)).unwrap_or_default();
    let page: Value = serde_json::from_str(&saved).unwrap_or_default();
    let languages = |id: &str| {
        let listed = &get(base, &format!("/v1/models/{id}"))["params"]["language"]["values"];
        listed.as_array().into_iter().flatten().filter_map(|one| Some(one.as_str()?.to_string())).collect()
    };
    let all = offered(&get(base, "/v1/models")["data"], &page, languages);
    let at = pick(&all, &own, &page);
    (all, at)
}

/// The language of the person's computer. A plain Linux system has "C" there, which is English.
fn spoken(page: &Value) -> &str {
    page[2].as_str().and_then(|code| code.split('-').next()).filter(|code| code.len() > 1).unwrap_or("en")
}

fn offered(models: &Value, page: &Value, languages: impl Fn(&str) -> Vec<String>) -> Vec<Model> {
    let settings = &page[1];
    let offer = |model: &Value| {
        let id = model["id"].as_str().filter(|id| model["kind"] == "transcription" && !WORDLESS.contains(id))?;
        let (precisions, there) = (model["precisions"].as_array()?, model["pulled_precisions"].as_array()?);
        let (picked, device) = (&settings[2][id], &settings[3][id]); // as the page saves its settings
        let mut wanted = [picked, &model["default_precision"]].into_iter();
        let found = |precision: &Value| precisions.iter().find(|one| one["id"] == *precision);
        let precision = match there.first() {
            Some(first) => wanted.find(|one| there.contains(one)).unwrap_or(first),
            None => wanted.find(|one| found(one).is_some_and(|one| one["available"] == true))?,
        };
        Some(Model {
            id: id.to_string(),
            key: format!("{id}:{}", precision.as_str()?),
            device: device.as_str().filter(|device| !device.is_empty()).map(str::to_string),
            name: model["name"].as_str().unwrap_or(id).to_string(),
            here: !there.is_empty(),
            bytes: found(precision).and_then(|one| one["download_bytes"].as_u64()).unwrap_or(0),
            languages: languages(id),
            language: settings[0][id]["language"].as_str().filter(|set| !set.is_empty()).map(str::to_string),
        })
    };
    models.as_array().into_iter().flatten().filter_map(offer).collect()
}

/// The one chosen in the Dictation window, else the one the page has under Transcribe, else the first that is there. One
/// that writes only other languages than the person's is used only when it was chosen in the window, which names them.
fn pick(models: &[Model], own: &str, page: &Value) -> Option<usize> {
    let language = spoken(page);
    let writes = |model: &Model| model.languages.is_empty() || model.language.is_some() || model.languages.iter().any(|one| one == language);
    let fits = |model: &Model| model.here && writes(model);
    let find = |test: &dyn Fn(&Model) -> bool| models.iter().position(test);
    find(&|model| model.id == own)
        .or_else(|| find(&|model| page[0] == *model.id && fits(model)))
        .or_else(|| find(&|model| model.id == FIRST && model.here))
        .or_else(|| find(&fits))
        .or_else(|| find(&|model| model.id == FIRST))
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
        // PulseAudio else hands over the sound in blocks of up to 2 seconds, and the last one would be lost.
        let buffer_size = match *config.buffer_size() {
            cpal::SupportedBufferSize::Range { min, max } if cfg!(target_os = "linux") => {
                cpal::BufferSize::Fixed((config.sample_rate() / 50).clamp(min, max))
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

    fn stop(self) -> (Vec<i16>, u32) {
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
fn bar(app: &AppHandle, state: &str, text: &str) {
    #[cfg(feature = "e2e")]
    eprintln!("bar: {state} {text}");
    if wayland() {
        return notify(text); // a window would take the keyboard there
    }
    let sign = &app.state::<Dictation>().sign;
    let ready = {
        let mut sign = sign.lock().unwrap();
        sign.says = if state.is_empty() { String::new() } else { format!("show({}, {})", json!(state), json!(text)) };
        sign.ready
    };
    match app.get_webview_window("bar") {
        Some(window) if ready => show(&window),
        None if !state.is_empty() => make_bar(app),
        _ => {} // its page is on the way
    }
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

fn make_bar(app: &AppHandle) {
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
    let _window = window.build();
    #[cfg(not(target_os = "macos"))]
    let _ = _window.map(|window| window.remove_menu());
}

#[cfg(target_os = "linux")]
fn notify(text: &str) {
    if !text.is_empty() {
        let _ = std::process::Command::new("notify-send")
            .args(["--app-name=Multimodal.cpp", "--hint=string:x-canonical-private-synchronous:dictation", text])
            .spawn()
            .and_then(|mut child| child.wait());
    }
}

#[cfg(not(target_os = "linux"))]
fn notify(_text: &str) {}

pub fn open(app: &AppHandle) {
    crate::open(app, "dictation", "Dictation", (520.0, 520.0));
}

/// What the Dictation window shows.
#[tauri::command]
pub async fn dictation(app: AppHandle) -> Value {
    let shared = app.state::<Arc<Shared>>();
    let port = shared.port.load(Ordering::Relaxed);
    let (models, at) = if port == 0 { Default::default() } else { models(&app, &format!("http://127.0.0.1:{port}")) };
    let offers = models.iter().map(|one| json!({"id": one.id, "name": one.name, "here": one.here, "bytes": one.bytes, "languages": one.languages}));
    let settings = shared.settings.lock().unwrap();
    let problem = app.state::<Dictation>().problem.lock().unwrap().clone();
    let command = std::env::var("APPIMAGE").unwrap_or("multimodal-desktop".into());
    json!({"on": settings.dictation, "key": settings.dictation_key, "models": offers.collect::<Vec<_>>(), "model": at, "problem": problem,
           "wayland": wayland().then_some(command), "mac": cfg!(target_os = "macos"), "may_type": may_type(false)})
}

/// The person turned it on or off, or chose a key. While they choose one, `key` is empty and no key is taken.
#[tauri::command]
pub async fn dictation_set(app: AppHandle, on: bool, key: String) {
    if key.is_empty() {
        let _ = free(&app);
        return;
    }
    {
        let shared = app.state::<Arc<Shared>>();
        let mut settings = shared.settings.lock().unwrap();
        (settings.dictation, settings.dictation_key) = (on, key);
    }
    app.state::<Dictation>().apply(&app);
    if on {
        may_type(true);
        let _ = Microphone::open(); // macOS asks for the microphone now, not during the first sentence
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

/// Starts the download of the chosen model, and shows the page's list of models: there it can be followed and stopped.
#[tauri::command]
pub async fn dictation_download(app: AppHandle) {
    let base = format!("http://127.0.0.1:{}", app.state::<Arc<Shared>>().port.load(Ordering::Relaxed));
    let (models, at) = models(&app, &base);
    let Some(model) = at.map(|at| &models[at]) else { return };
    let mut wanted = json!({"model": model.key});
    if let Some(device) = &model.device {
        wanted["device"] = json!(device);
    }
    let _ = engine::local_agent(None).post(format!("{base}/v1/models/pull")).header("Content-Type", "application/json").send(wanted.to_string());
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.eval("location.hash = 'models'");
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(id: &str, pulled: &[&str]) -> Value {
        let precisions = [("bf16", 200, true), ("int8", 100, true), ("q8_0", 90, false)];
        let precisions = precisions.map(|(id, bytes, available)| json!({"id": id, "download_bytes": bytes, "available": available}));
        json!({"id": id, "name": id.to_uppercase(), "kind": "transcription", "pulled_precisions": pulled,
               "default_precision": "bf16", "precisions": precisions})
    }

    /// The model that writes, with a `*` when it must be downloaded first.
    fn key(models: &Value, own: &str, page: Value) -> String {
        let languages = |id: &str| if id == "hindi" { vec!["hi".to_string()] } else { vec![] };
        let all = offered(models, &page, languages);
        pick(&all, own, &page).map_or("none".into(), |at| format!("{}{}", all[at].key, if all[at].here { "" } else { "*" }))
    }

    #[test]
    fn the_model_is_the_one_that_was_chosen() {
        let models = json!([model("ast-audioset", &["f32"]), model("hindi", &["bf16"]), model("whisper", &["q8_0"]),
                            model("kitten-asr-tiny", &["bf16", "int8"]), model("parakeet", &[]), {"id": "kokoro", "kind": "speech"}]);
        assert_eq!(key(&models, "", Value::Null), "kitten-asr-tiny:bf16");
        assert_eq!(key(&models, "", json!(["whisper", null, "en-GB"])), "whisper:q8_0"); // its default is not there
        assert_eq!(key(&models, "", json!(["parakeet", null, "en"])), "kitten-asr-tiny:bf16"); // it is not there
        assert_eq!(key(&models, "parakeet", json!(["whisper", null, "en"])), "parakeet:bf16*");
        // One that writes only Hindi: for a person who uses Hindi, or who chose it in the window.
        assert_eq!(key(&models, "", json!(["hindi", null, "en"])), "kitten-asr-tiny:bf16");
        assert_eq!(key(&models, "", json!(["hindi", null, "hi-IN"])), "hindi:bf16");
        assert_eq!(key(&models, "", json!(["hindi", [{"hindi": {"language": "hi"}}], "en"])), "hindi:bf16");
        assert_eq!(key(&models, "hindi", json!([null, null, "en"])), "hindi:bf16");
        let settings = json!([{}, {}, {"kitten-asr-tiny": "int8"}, {"kitten-asr-tiny": "cpu"}, {}]);
        let all = offered(&models, &json!([null, settings, "en"]), |_| vec![]);
        let tiny = all.iter().find(|model| model.id == FIRST).unwrap();
        assert_eq!((tiny.key.as_str(), tiny.device.as_deref(), tiny.name.as_str(), tiny.bytes), ("kitten-asr-tiny:int8", Some("cpu"), "KITTEN-ASR-TINY", 100));
    }

    #[test]
    fn the_language_is_the_one_set_in_the_page() {
        let models = json!([model("cohere", &["bf16"]), model("whisper", &["q8_0"]), model("parakeet", &["bf16"])]);
        let set = json!([{"cohere": {"language": "de"}, "whisper": {"language": ""}}]);
        let all = offered(&models, &json!([null, set, "en"]), |_| vec![]);
        assert_eq!(all.iter().map(|model| model.language.as_deref()).collect::<Vec<_>>(), [Some("de"), None, None]);
        assert_eq!([json!([null, null, "zh-CN"]), json!([null, null, "C"]), Value::Null].each_ref().map(spoken), ["zh", "en", "en"]);
    }

    #[test]
    fn only_models_that_write_words_are_offered() {
        assert_eq!(key(&json!([model("ast-audioset", &["f32"])]), "ast-audioset", Value::Null), "none");
        assert_eq!(key(&json!([model("hindi", &["bf16"]), model("kitten-asr-tiny", &[])]), "", Value::Null), "kitten-asr-tiny:bf16*");
        assert_eq!(key(&Value::Null, "", Value::Null), "none");
        let settings = json!([{}, {}, {"parakeet": "q8_0"}]); // that precision does not run here
        assert_eq!(key(&json!([model("parakeet", &[])]), "parakeet", json!([null, settings, "en"])), "parakeet:bf16*");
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
