//! Multimodal.cpp as a desktop app: one window that starts `multimodal serve` on this computer and shows its page.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")] // no console window behind the app

mod dictation;
mod engine;
#[cfg_attr(target_os = "linux", path = "x11.rs")]
mod keyboard;
#[cfg(target_os = "linux")]
mod notice;
mod track;

use std::collections::HashSet;
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tauri::menu::{CheckMenuItem, CheckMenuItemBuilder, MenuItem};
use tauri::webview::{DownloadEvent, NewWindowResponse, PermissionKind, PermissionResponse};
use tauri::{AppHandle, Manager, State, WebviewUrl, WebviewWindow, WebviewWindowBuilder, Wry};

/// What the app's own page shows until the server's page takes its place.
#[derive(Default)]
struct View {
    status: String,
    progress: Option<f64>,
    error: Option<String>,
    notice: bool,
    /// A newer engine to offer: the version here and the new one.
    update: Option<(String, String)>,
    /// The person took the offer.
    updating: bool,
}

enum Answer {
    Notice,
    Retry,
}

struct Shared {
    view: Mutex<View>,
    settings: Arc<Mutex<track::Settings>>,
    answers: mpsc::Sender<Answer>,
    engine: engine::Owned,
    /// For "Report a problem…": the last thing that failed, in the app or on the server's page.
    last_error: Mutex<Option<String>>,
    /// The port of the server whose page the window shows, else 0.
    port: AtomicU16,
}

/// Whether an address belongs in the window: the app's own pages, its server's, and what a page makes itself.
fn inside(url: &tauri::Url, port: u16) -> bool {
    match (url.scheme(), url.host_str()) {
        ("tauri" | "blob" | "data" | "about", _) | ("http", Some("tauri.localhost")) => true,
        ("http", Some("127.0.0.1")) => url.port_or_known_default() == Some(port),
        _ => false,
    }
}

#[tauri::command]
fn view(shared: State<Arc<Shared>>) -> Value {
    let view = shared.view.lock().unwrap();
    json!({"status": view.status, "progress": view.progress, "error": view.error, "notice": view.notice, "update": view.update})
}

/// The answer to the first-run notice.
#[tauri::command]
fn consent(app: AppHandle, shared: State<Arc<Shared>>, allow: bool) {
    let on = {
        let mut settings = shared.settings.lock().unwrap();
        settings.answer(allow);
        settings.telemetry
    };
    let _ = app.state::<CheckMenuItem<Wry>>().set_checked(on);
    shared.view.lock().unwrap().notice = false;
    let _ = shared.answers.send(Answer::Notice);
}

#[tauri::command]
fn retry(shared: State<Arc<Shared>>) {
    shared.view.lock().unwrap().error = None;
    let _ = shared.answers.send(Answer::Retry);
}

/// The answer to the offer of a newer engine. Not on the main thread: the engine takes a moment to end.
#[tauri::command(async)]
fn update(app: AppHandle, shared: State<Arc<Shared>>, now: bool) {
    if let Some(window) = app.get_webview_window("update") {
        let _ = window.destroy();
    }
    if now {
        shared.view.lock().unwrap().updating = true;
        shared.engine.kill(); // `run` goes on from there. Windows does not replace a program that runs.
    }
}

/// What "Report a problem…" would send, for its window to show.
#[tauri::command]
async fn report_draft(shared: State<'_, Arc<Shared>>) -> Result<Value, String> {
    let system = match engine::port() {
        engine::Port::Running(port) => track::get_json(&format!("http://127.0.0.1:{port}"), "/v1/system"),
        engine::Port::Free(_) => Value::Null,
    };
    let engine = engine::find().and_then(|engine| engine::version(&engine));
    let error = shared.last_error.lock().unwrap().clone();
    let settings = shared.settings.lock().unwrap();
    settings.report(track::token(), &system, engine, error.as_deref()).ok_or("This build sends nothing.".to_string())
}

/// The person pressed Send: exactly what their window showed. Only the app's own pages can call this.
#[tauri::command]
async fn report_send(report: Value) -> Result<(), String> {
    track::post(&report)
}

/// The test build's script, run in each page of `window`; the titles it sets are printed, and one asks for the report.
#[cfg(feature = "e2e")]
fn hooked<'a, M: Manager<Wry>>(window: WebviewWindowBuilder<'a, Wry, M>) -> WebviewWindowBuilder<'a, Wry, M> {
    let script = std::env::var("E2E_SCRIPT").ok().and_then(|path| std::fs::read_to_string(path).ok());
    let script = script.unwrap_or_default();
    window
        .on_page_load(move |window, page| {
            if page.event() == tauri::webview::PageLoadEvent::Finished {
                let _ = window.eval(script.clone());
            }
        })
        .on_document_title_changed(|window, title| {
            eprintln!("TITLE {title}");
            if title == "E2E open report" {
                open_report(window.app_handle()); // as the menu does
            }
        })
}

fn open_report(app: &AppHandle) {
    open(app, "report", "Report a problem", (640.0, 720.0));
}

/// Opens one of the app's own pages in a window beside the main one.
fn open(app: &AppHandle, page: &'static str, title: &'static str, (width, height): (f64, f64)) {
    if let Some(window) = app.get_webview_window(page) {
        let _ = window.set_focus();
        return;
    }
    let app = app.clone();
    // Not from inside a menu's handler: Windows would hang.
    std::thread::spawn(move || {
        let window = WebviewWindowBuilder::new(&app, page, WebviewUrl::App(format!("{page}.html").into()))
            .title(title)
            .inner_size(width, height);
        #[cfg(feature = "e2e")]
        let window = hooked(window);
        match window.build() {
            Ok(_window) => {
                #[cfg(not(target_os = "macos"))]
                let _ = _window.remove_menu();
            }
            Err(error) => eprintln!("could not open the {page} window: {error}"),
        }
    });
}

/// Run in the page when a saved file has reached the Downloads folder: the window has no list of downloads to show it.
const SAVED: &str = "{const note = document.getElementById('note'); const said = 'Saved to Downloads'; \
    if (note) { note.textContent = said; setTimeout(() => { if (note.textContent === said) note.textContent = ''; }, 3000); }}";

fn status(shared: &Shared, status: impl Into<String>, progress: Option<f64>) {
    let status = status.into();
    #[cfg(feature = "e2e")]
    eprintln!("status: {status}");
    let mut view = shared.view.lock().unwrap();
    (view.status, view.progress) = (status, progress);
}

/// A server that is there.
struct Ready {
    port: u16,
    /// The version and seconds of the engine install, if it took one.
    installed: Option<(Option<String>, u64)>,
    /// Will hear the engine's version and a newer one, if there is one.
    newer: Option<mpsc::Receiver<Option<(String, String)>>>,
}

fn prepare(shared: &Shared, folder: &std::path::Path, reinstall: bool) -> Result<Ready, engine::Failure> {
    status(shared, "Starting…", None);
    let port = match engine::port() {
        engine::Port::Running(port) => return Ok(Ready { port, installed: None, newer: None }),
        engine::Port::Free(port) => port,
    };
    let (mut installed, mut newer) = (None, None);
    let engine = match engine::find().filter(|_| !reinstall) {
        Some(engine) => {
            // Asked while the engine starts, and nothing waits for the answer.
            let (send, asked) = mpsc::channel();
            let file = engine.clone();
            std::thread::spawn(move || {
                let _ = send.send(engine::newer(&file));
            });
            newer = Some(asked);
            engine
        }
        None => {
            status(shared, "Installing the engine", None);
            let started = Instant::now();
            engine::install(&shared.engine, folder, &|line, progress| status(shared, line, progress))?;
            let engine = engine::find().ok_or("The installer finished, but multimodal was not found.".to_string())?;
            installed = Some((engine::version(&engine), started.elapsed().as_secs()));
            engine
        }
    };
    status(shared, "Starting the engine", None);
    engine::serve(&shared.engine, &engine, port, &folder.join("server.log"))?;
    Ok(Ready { port, installed, newer })
}

/// The app's own page, as Tauri serves it. The window cannot be asked: before that page has loaded it says about:blank.
const OWN_PAGE: &str = if cfg!(windows) { "http://tauri.localhost/" } else { "tauri://localhost/" };

/// Shows the server's page for as long as its server runs, and reports what the person does there. Returns why it
/// stopped.
fn show(window: &WebviewWindow, shared: &Shared, port: u16, tracker: &track::Tracker) -> String {
    let base = format!("http://127.0.0.1:{port}");
    shared.port.store(port, Ordering::Relaxed);
    if let Err(error) = window.navigate(tauri::Url::parse(&base).expect("a loopback address")) {
        return error.to_string();
    }
    // Beside the loop below, so that the page is left at once: whoever takes the port next must not get what is typed.
    let (gone, stopped) = mpsc::channel();
    let page = window.clone();
    std::thread::spawn(move || {
        engine::until_gone(port);
        let _ = page.navigate(tauri::Url::parse(OWN_PAGE).expect("an address"));
        let _ = gone.send(());
    });
    let (send, made) = mpsc::channel::<String>();
    while stopped.recv_timeout(Duration::from_secs(2)) == Err(mpsc::RecvTimeoutError::Timeout) {
        for reply in made.try_iter() {
            if let Some(error) = track::report(&base, &reply, tracker) {
                *shared.last_error.lock().unwrap() = Some(error);
            }
        }
        if track::token().is_some() {
            let send = send.clone();
            let _ = window.eval_with_callback(track::MADE, move |reply| {
                let _ = send.send(reply);
            });
        }
    }
    shared.port.store(0, Ordering::Relaxed);
    "The engine stopped.".to_string()
}

fn run(window: WebviewWindow, shared: Arc<Shared>, folder: std::path::PathBuf, answers: mpsc::Receiver<Answer>) {
    let tracker = track::Tracker::new(shared.settings.clone());
    let (mut reinstall, mut opened) = (false, false);
    loop {
        reinstall |= std::mem::take(&mut shared.view.lock().unwrap().updating);
        let ready = prepare(&shared, &folder, reinstall);
        let base = ready.as_ref().ok().map(|ready| format!("http://127.0.0.1:{}", ready.port));
        if !std::mem::replace(&mut opened, true) {
            let system = base.as_deref().map(|base| track::get_json(base, "/v1/system"));
            tracker.send("app_opened", system.as_ref().map_or_else(|| json!({}), track::hardware));
        }
        let failed = match ready {
            Ok(Ready { port, installed, newer }) => {
                reinstall = false;
                if let Some((version, seconds)) = installed {
                    let mut properties = track::hardware(&track::get_json(&base.unwrap_or_default(), "/v1/system"));
                    properties["engine_version"] = json!(version);
                    properties["duration_s"] = json!(seconds);
                    tracker.send("engine_installed", properties);
                }
                status(&shared, "Ready", None);
                // The first-run notice is answered before the page replaces it.
                while shared.view.lock().unwrap().notice {
                    let _ = answers.recv();
                }
                if let Some(newer) = newer {
                    let (app, shared) = (window.app_handle().clone(), shared.clone());
                    std::thread::spawn(move || {
                        if let Ok(Some(versions)) = newer.recv() {
                            shared.view.lock().unwrap().update = Some(versions);
                            open(&app, "update", "Update", (480.0, 300.0));
                        }
                    });
                }
                let ended = show(&window, &shared, port, &tracker);
                if shared.view.lock().unwrap().updating {
                    continue;
                }
                ended
            }
            Err(failure) => {
                reinstall = failure.reinstall;
                failure.message
            }
        };
        eprintln!("failed: {failed}");
        *shared.last_error.lock().unwrap() = Some(failed.clone());
        status(&shared, "Something went wrong", None);
        shared.view.lock().unwrap().error = Some(failed);
        while !matches!(answers.recv(), Ok(Answer::Retry)) {}
    }
}

/// Whether an X11 desktop has a compositor: it owns a selection with this name. Wayland always has one.
#[cfg(target_os = "linux")]
fn composited() -> Result<bool, Box<dyn std::error::Error>> {
    use x11rb::protocol::xproto::ConnectionExt;
    if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        return Ok(true);
    }
    let (display, screen) = x11rb::connect(None)?;
    let name = display.intern_atom(false, format!("_NET_WM_CM_S{screen}").as_bytes())?.reply()?.atom;
    let owner = display.get_selection_owner(name)?.reply()?.owner;
    Ok(owner != 0)
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    if args.next().is_some_and(|arg| arg == "--watch") {
        engine::watch(args);
    }
    // On NVIDIA, WebKitGTK's GL video sink shows broken frames from the nvh264dec and openh264dec decoders.
    #[cfg(target_os = "linux")]
    if std::path::Path::new("/proc/driver/nvidia").exists() && std::env::var_os("WEBKIT_GST_DISABLE_GL_SINK").is_none() {
        std::env::set_var("WEBKIT_GST_DISABLE_GL_SINK", "1");
    }
    // Without a compositor, this way of drawing leaves the place of a closed menu blank.
    #[cfg(target_os = "linux")]
    if !composited().unwrap_or(true) && std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
        std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
    }
    let app = tauri::Builder::default()
        // A second start shows the first window: two apps would share one server, and one quitting would end it.
        .plugin(tauri_plugin_single_instance::init(|app, args, _| {
            let test = cfg!(all(feature = "e2e", not(target_os = "linux"))); // e2e.py cannot press the key there
            if (dictation::wayland() || test) && args.iter().any(|arg| arg == "--dictate") {
                app.state::<dictation::Dictation>().toggle();
            } else if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
        }))
        .invoke_handler(tauri::generate_handler![view, consent, retry, update, report_draft, report_send,
            dictation::dictation, dictation::dictation_set, dictation::dictation_model, dictation::dictation_download,
            dictation::dictation_permit])
        .setup(|app| {
            let folder = app.path().app_data_dir()?;
            std::fs::create_dir_all(&folder)?;
            let settings = track::Settings::load(folder.join("settings.json"));
            let notice = track::token().is_some() && !settings.notice_seen;
            let telemetry = settings.telemetry;
            let (answers, received) = mpsc::channel();
            let shared = Arc::new(Shared {
                view: Mutex::new(View { notice, ..View::default() }),
                settings: Arc::new(Mutex::new(settings)),
                answers,
                engine: engine::Owned::default(),
                last_error: Mutex::default(),
                port: AtomicU16::new(0),
            });
            app.manage(shared.clone());

            let item = CheckMenuItemBuilder::with_id("telemetry", "Send anonymous usage statistics")
                .checked(telemetry)
                .build(app)?;
            // macOS needs its usual menus for copy and paste to work, and has a Help menu among them.
            #[cfg(target_os = "macos")]
            let (menu, help) = {
                let menu = tauri::menu::Menu::default(app.handle())?;
                let help = menu.get(tauri::menu::HELP_SUBMENU_ID).and_then(|help| help.as_submenu().cloned());
                (menu, help.ok_or("no Help menu")?)
            };
            #[cfg(not(target_os = "macos"))]
            let (menu, help) = {
                let menu = tauri::menu::Menu::new(app)?;
                let help = tauri::menu::Submenu::new(app, "Help", true)?;
                menu.append(&help)?;
                (menu, help)
            };
            if track::token().is_some() {
                help.append(&MenuItem::with_id(app, "report", "Report a problem…", true, None::<&str>)?)?;
            }
            help.append(&MenuItem::with_id(app, "licences", "Licences", true, None::<&str>)?)?;
            help.append(&item)?; // last
            #[cfg(feature = "e2e")]
            for entry in help.items()? {
                let text = entry.as_menuitem().map(|entry| entry.text());
                let text = text.or_else(|| entry.as_check_menuitem().map(|entry| entry.text()));
                eprintln!("MENU Help: {}", text.transpose()?.unwrap_or_default());
            }
            let tools = tauri::menu::Submenu::new(app, "Tools", true)?;
            tools.append(&MenuItem::with_id(app, "dictation", "Dictation…", true, None::<&str>)?)?;
            menu.insert(&tools, menu.items()?.len() - 1)?; // before Help
            app.set_menu(menu)?;
            app.manage(item);
            app.manage(dictation::Dictation::start(app.handle()));
            app.on_menu_event(|app, event| {
                if event.id() == "report" {
                    open_report(app);
                } else if event.id() == "licences" {
                    open(app, "licences", "Licences", (640.0, 720.0));
                } else if event.id() == "dictation" {
                    dictation::open(app);
                } else if event.id() == "telemetry" {
                    if let Ok(on) = app.state::<CheckMenuItem<Wry>>().is_checked() {
                        let shared = app.state::<Arc<Shared>>();
                        let mut settings = shared.settings.lock().unwrap();
                        settings.telemetry = on;
                        settings.save();
                    }
                }
            });

            // Links to other sites open in the person's browser, and mail in their mail program. Any other kind does nothing.
            let shown = shared.clone();
            let stays = move |url: &tauri::Url| {
                let inside = inside(url, shown.port.load(Ordering::Relaxed));
                if !inside && matches!(url.scheme(), "http" | "https" | "mailto") {
                    engine::browse(url.as_str());
                }
                inside
            };
            let also = stays.clone();
            // Named only where files do go there: without such a folder they land elsewhere, and nothing is said.
            let downloads = app.path().download_dir().ok();
            let saving = Mutex::new(HashSet::new()); // macOS does not say at the end where a file went
            let mut window = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("Multimodal.cpp")
                .inner_size(1200.0, 800.0)
                .min_inner_size(360.0, 480.0) // as narrow as the page goes
                .disable_drag_drop_handler() // the page takes dropped files itself
                .on_navigation(stays)
                .on_new_window(move |url, _| {
                    also(&url);
                    NewWindowResponse::Deny
                })
                .on_download(move |page, event| {
                    match event {
                        DownloadEvent::Requested { url, destination } => {
                            if downloads.is_some() && destination.parent() == downloads.as_deref() {
                                saving.lock().unwrap().insert(url);
                            }
                        }
                        DownloadEvent::Finished { url, success, .. } => {
                            if saving.lock().unwrap().remove(&url) && success {
                                let _ = page.eval(SAVED);
                            }
                        }
                        _ => {}
                    }
                    true
                })
                .on_permission_request(|_, kind| match kind {
                    PermissionKind::Microphone => PermissionResponse::Allow,
                    _ => PermissionResponse::Default,
                });
            if track::token().is_some() {
                window = window.initialization_script(include_str!("stats.js"));
            }
            #[cfg(feature = "e2e")]
            {
                window = hooked(window);
            }
            let window = window.build()?;
            // WebKitGTK leaves the microphone off unless asked.
            #[cfg(target_os = "linux")]
            window.with_webview(|webview| {
                use webkit2gtk::{SettingsExt, WebViewExt};
                if let Some(settings) = WebViewExt::settings(&webview.inner()) {
                    settings.set_enable_media_stream(true);
                }
            })?;

            std::thread::spawn(move || run(window, shared, folder, received));
            let dictation = app.state::<dictation::Dictation>();
            if dictation.begin(app.handle()) {
                dictation::open(app.handle()); // it says what is wrong
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("could not start the app");
    app.run(|app, event| match event {
        // The other windows do not keep the app open.
        tauri::RunEvent::WindowEvent { label, event: tauri::WindowEvent::Destroyed, .. } if label == "main" => {
            for (_, window) in app.webview_windows().into_iter().filter(|(label, _)| label != "main") {
                let _ = window.destroy();
            }
        }
        tauri::RunEvent::WindowEvent { label, event: tauri::WindowEvent::Destroyed, .. } if label == "dictation" => {
            let app = app.clone();
            std::thread::spawn(move || app.state::<dictation::Dictation>().closed(&app));
        }
        tauri::RunEvent::Exit => app.state::<Arc<Shared>>().engine.stop(),
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_window_shows_only_the_app_and_its_server() {
        let inside = |url: &str| super::inside(&tauri::Url::parse(url).unwrap(), 8001);
        for own in ["http://127.0.0.1:8001/#models", super::OWN_PAGE, "tauri://localhost/", "blob:http://127.0.0.1:8001/1", "about:blank"] {
            assert!(inside(own), "{own}");
        }
        for other in ["https://example.com", "http://127.0.0.1:8000/", "http://127.0.0.1/", "https://127.0.0.1:8001/", "http://localhost:8001/",
                      "http://127.0.0.1.example.com:8001/", "mailto:me@example.com", "file:///etc/passwd", "javascript:alert(1)"] {
            assert!(!inside(other), "{other}");
        }
    }
}
