//! Anonymous usage statistics of the desktop app, sent to PostHog: app opened, engine installed, model downloaded,
//! requests (route, model, status, duration) and coarse hardware. Only what the person does in the app: see stats.js.
//! Never prompts, sound, pictures, text, file names, paths or user names: whatever a request could name is checked
//! against a fixed list before it is sent.

use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};

use crate::engine::local_agent;

/// Built in from the environment. A build without it sends nothing.
const TOKEN: Option<&str> = option_env!("POSTHOG_PROJECT_TOKEN");
const HOST: Option<&str> = option_env!("POSTHOG_HOST");

pub fn token() -> Option<&'static str> {
    TOKEN.filter(|token| !token.is_empty())
}

pub struct Settings {
    /// A random number for this installation, tied to nothing else.
    id: String,
    pub notice_seen: bool,
    pub telemetry: bool,
    path: PathBuf,
}

impl Settings {
    pub fn load(path: PathBuf) -> Self {
        let saved: Value = std::fs::read(&path).ok().and_then(|text| serde_json::from_slice(&text).ok()).unwrap_or_default();
        let settings = Settings {
            id: saved["install_id"].as_str().map_or_else(|| uuid::Uuid::new_v4().to_string(), str::to_string),
            notice_seen: saved["notice_seen"].as_bool().unwrap_or(false),
            telemetry: saved["telemetry"].as_bool().unwrap_or(true),
            path,
        };
        settings.save();
        settings
    }

    /// The first-run notice is answered. Statistics already turned off in the menu stay off.
    pub fn answer(&mut self, allow: bool) {
        self.notice_seen = true;
        self.telemetry &= allow;
        self.save();
    }

    pub fn save(&self) {
        let saved = json!({"install_id": self.id, "notice_seen": self.notice_seen, "telemetry": self.telemetry});
        if let Err(error) = std::fs::write(&self.path, saved.to_string()) {
            eprintln!("could not save {}: {error}", self.path.display());
        }
    }
}

/// What goes to PostHog for an event, or nothing without a token or with statistics turned off.
fn body(settings: &Settings, token: Option<&str>, event: &str, mut properties: Value) -> Option<Value> {
    let token = token.filter(|_| settings.telemetry)?;
    properties.as_object_mut()?.extend([
        ("$process_person_profile".to_string(), json!(false)), // no person profile
        ("$geoip_disable".to_string(), json!(true)),
        ("$ip".to_string(), json!("0.0.0.0")), // otherwise PostHog records the sender's address
        ("app_version".to_string(), json!(env!("CARGO_PKG_VERSION"))),
        ("os".to_string(), json!(std::env::consts::OS)),
        ("arch".to_string(), json!(std::env::consts::ARCH)),
    ]);
    Some(json!({"api_key": token, "event": event, "distinct_id": settings.id, "properties": properties}))
}

#[derive(Clone)]
pub struct Tracker(mpsc::Sender<(&'static str, Value)>);

impl Tracker {
    pub fn new(settings: Arc<Mutex<Settings>>) -> Self {
        let (queue, events) = mpsc::channel::<(&'static str, Value)>();
        thread::spawn(move || {
            let host = HOST.filter(|host| !host.is_empty()).unwrap_or("https://us.i.posthog.com");
            let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(10))).build().into();
            for (event, properties) in events {
                // Nothing leaves before the first-run notice is answered.
                while !settings.lock().unwrap().notice_seen {
                    thread::sleep(Duration::from_millis(200));
                }
                let Some(body) = body(&settings.lock().unwrap(), token(), event, properties) else { continue };
                let _ = agent.post(format!("{host}/i/v0/e/")).header("Content-Type", "application/json").send(body.to_string());
            }
        });
        Tracker(queue)
    }

    pub fn send(&self, event: &'static str, properties: Value) {
        if token().is_some() {
            let _ = self.0.send((event, properties));
        }
    }
}

pub fn get_json(base: &str, path: &str) -> Value {
    let agent = local_agent(Some(Duration::from_secs(5)));
    let reply = agent.get(format!("{base}{path}")).call().ok().and_then(|mut reply| reply.body_mut().read_to_string().ok());
    reply.and_then(|text| serde_json::from_str(&text).ok()).unwrap_or_default()
}

/// The processor or graphics card and memory, from GET /v1/system, in whole GB.
pub fn hardware(system: &Value) -> Value {
    let gb = |value: &Value| value.as_f64().map(|gb| gb.round() as u64);
    let device = &system["device"];
    json!({
        "backend": device["id"].as_str().map(|id| id.split(':').next().unwrap_or(id)),
        "device": device["name"],
        "device_memory_gb": gb(&device["memory_gb"]),
        "ram_gb": gb(&system["ram_gb"]),
    })
}

/// A path of the server's API. A voice's or an unknown route's own name stays here.
fn route(path: &str) -> &str {
    const ROUTES: [&str; 15] = [
        "/v1/audio/speech",
        "/v1/audio/speech/stream",
        "/v1/audio/transcriptions",
        "/v1/audio/transcriptions/stream",
        "/v1/audio/translations",
        "/v1/audio/voices",
        "/v1/clips",
        "/v1/generate",
        "/v1/images/edits",
        "/v1/images/generations",
        "/v1/models/pull",
        "/v1/models/pull/cancel",
        "/v1/models/unload",
        "/v1/realtime",
        "/v1/videos",
    ];
    if ROUTES.contains(&path) {
        path
    } else if path.starts_with("/v1/audio/voices/") {
        "/v1/audio/voices/{name}"
    } else if path.starts_with("/v1/models/") {
        "/v1/models/{id}"
    } else {
        "other"
    }
}

/// `model` or `model:precision` as GET /v1/models lists it, else "other": a request can name anything, such as a path.
fn model<'a>(catalog: &Value, name: &'a str) -> &'a str {
    let (id, precision) = name.split_once(':').map_or((name, None), |(id, precision)| (id, Some(precision)));
    let listed = catalog["data"].as_array().into_iter().flatten().any(|model| {
        model["id"] == id
            && precision.is_none_or(|precision| {
                model["precisions"].as_array().into_iter().flatten().any(|one| one["id"] == precision)
            })
    });
    if listed {
        name
    } else {
        "other"
    }
}

/// The event for one request the page made. Nothing else of it is read.
fn request(entry: &Value, catalog: &Value) -> Value {
    json!({
        "route": entry["path"].as_str().map(route),
        "model": entry["model"].as_str().map(|name| model(catalog, name)),
        "status": entry["status"].as_u64(),
        "duration_ms": entry["ms"].as_f64(),
    })
}

/// Asks the server's page for what stats.js has noted since the last time.
pub const MADE: &str = "JSON.stringify(window.multimodalMade?.() ?? [])";

/// Sends what the person did on the server's page. `reply` is the answer to `MADE`: a JSON string holding a list.
pub fn report(base: &str, reply: &str, tracker: &Tracker) {
    let made = serde_json::from_str::<String>(reply).ok().and_then(|list| serde_json::from_str::<Vec<Value>>(&list).ok());
    let Some(made) = made.filter(|made| !made.is_empty()) else { return };
    let catalog = get_json(base, "/v1/models");
    for one in &made {
        match one["download"].as_str() {
            Some(name) => tracker.send("model_downloaded", json!({"model": model(&catalog, name)})),
            None => tracker.send("request", request(one, &catalog)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog() -> Value {
        json!({"data": [{"id": "kokoro", "precisions": [{"id": "f32"}]}]})
    }

    #[test]
    fn a_request_carries_nothing_that_it_named() {
        let entry = json!({"time": 5, "path": "/v1/audio/voices/My Name", "status": 404, "ms": 1.5,
                           "model": "/home/someone/secret.gguf", "error": "no file /home/someone/secret.gguf"});
        assert_eq!(
            request(&entry, &catalog()),
            json!({"route": "/v1/audio/voices/{name}", "model": "other", "status": 404, "duration_ms": 1.5})
        );
        assert_eq!(route("/v1/audio/speech"), "/v1/audio/speech");
        assert_eq!(route("/v1/secret/file.wav"), "other");
        assert_eq!(model(&catalog(), "kokoro:f32"), "kokoro:f32");
        assert_eq!(model(&catalog(), "kokoro"), "kokoro");
        assert_eq!(model(&catalog(), "kokoro:secret"), "other");
    }

    #[test]
    fn ok_does_not_turn_on_what_the_menu_turned_off() {
        let mut settings = Settings { id: "id".into(), notice_seen: false, telemetry: false, path: PathBuf::new() };
        settings.answer(true);
        assert!(settings.notice_seen && !settings.telemetry);
    }

    #[test]
    fn nothing_without_a_token_or_when_off_and_no_address() {
        let mut settings = Settings { id: "id".into(), notice_seen: true, telemetry: true, path: PathBuf::new() };
        assert!(body(&settings, None, "app_opened", json!({})).is_none());
        let sent = body(&settings, Some("token"), "app_opened", json!({})).unwrap();
        assert_eq!(sent["distinct_id"], "id");
        assert_eq!(sent["properties"]["$ip"], "0.0.0.0");
        assert_eq!(sent["properties"]["$process_person_profile"], false);
        settings.telemetry = false;
        assert!(body(&settings, Some("token"), "app_opened", json!({})).is_none());
    }

    #[test]
    fn settings_keep_the_install_id_and_the_switch() {
        let path = std::env::temp_dir().join(format!("multimodal-desktop-test-{}.json", std::process::id()));
        let mut first = Settings::load(path.clone());
        assert!(first.telemetry && !first.notice_seen);
        (first.telemetry, first.notice_seen) = (false, true);
        first.save();
        let second = Settings::load(path.clone());
        assert_eq!(second.id, first.id);
        assert!(!second.telemetry && second.notice_seen);
        let _ = std::fs::remove_file(path);
    }
}
