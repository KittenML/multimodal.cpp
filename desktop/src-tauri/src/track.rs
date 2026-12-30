//! What the desktop app sends to PostHog. Anonymous usage statistics: app opened, engine installed, model downloaded,
//! requests (route, model, status, duration, sizes, feature), country and coarse hardware, and only what the person does
//! in the app: see stats.js. Never prompts, sound, pictures, text, file names, paths, voice names or user names: whatever
//! a request could name is checked against a fixed list before it is sent, and of its sizes only numbers are taken.
//! And the report that a person writes, reads and sends with "Report a problem…".

use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex, OnceLock};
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
    pub dictation: bool,
    pub dictation_key: String,
    /// The model chosen for it, or empty.
    pub dictation_model: String,
    path: PathBuf,
}

impl Settings {
    pub fn load(path: PathBuf) -> Self {
        let saved: Value = std::fs::read(&path).ok().and_then(|text| serde_json::from_slice(&text).ok()).unwrap_or_default();
        let settings = Settings {
            id: saved["install_id"].as_str().map_or_else(|| uuid::Uuid::new_v4().to_string(), str::to_string),
            notice_seen: saved["notice_seen"].as_bool().unwrap_or(false),
            telemetry: saved["telemetry"].as_bool().unwrap_or(true),
            dictation: saved["dictation"].as_bool().unwrap_or(false),
            dictation_key: saved["dictation_key"].as_str().unwrap_or(crate::dictation::KEY).to_string(),
            dictation_model: saved["dictation_model"].as_str().unwrap_or_default().to_string(),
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
        let saved = json!({"install_id": self.id, "notice_seen": self.notice_seen, "telemetry": self.telemetry,
                           "dictation": self.dictation, "dictation_key": self.dictation_key, "dictation_model": self.dictation_model});
        if let Err(error) = std::fs::write(&self.path, saved.to_string()) {
            eprintln!("could not save {}: {error}", self.path.display());
        }
    }

    /// What "Report a problem…" sends, but for the person's own words. Statistics turned off do not stop it: it goes
    /// only when they press Send.
    pub fn report(&self, token: Option<&str>, system: &Value, engine: Option<String>, error: Option<&str>) -> Option<Value> {
        let mut properties = hardware(system);
        properties["engine_version"] = json!(engine);
        properties["last_error"] = json!(error.map(|error| scrub(error, &user_names())));
        properties["description"] = json!("");
        properties.as_object_mut()?.retain(|_, value| !value.is_null());
        event(&self.id, token?, "problem_report", properties)
    }
}

/// What goes to PostHog for a statistic, or nothing without a token or with statistics turned off.
fn body(settings: &Settings, token: Option<&str>, name: &str, properties: Value) -> Option<Value> {
    event(&settings.id, token.filter(|_| settings.telemetry)?, name, properties)
}

/// One event as PostHog takes it: under the installation's random number, with no profile and no address.
fn event(id: &str, token: &str, name: &str, mut properties: Value) -> Option<Value> {
    if let Some(country) = country() {
        properties["country"] = json!(country);
    }
    properties.as_object_mut()?.extend([
        ("$process_person_profile".to_string(), json!(false)), // no person profile
        ("$geoip_disable".to_string(), json!(true)),
        ("$ip".to_string(), json!("0.0.0.0")), // otherwise PostHog records the sender's address
        ("app_version".to_string(), json!(env!("CARGO_PKG_VERSION"))),
        ("os".to_string(), json!(std::env::consts::OS)),
        ("arch".to_string(), json!(std::env::consts::ARCH)),
    ]);
    Some(json!({"api_key": token, "event": name, "distinct_id": id, "properties": properties}))
}

/// Sends one event now, and says whether PostHog took it.
pub fn post(body: &Value) -> Result<(), String> {
    let host = HOST.filter(|host| !host.is_empty()).unwrap_or("https://us.i.posthog.com");
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(10))).build().into();
    let sent = agent.post(format!("{host}/i/v0/e/")).header("Content-Type", "application/json").send(body.to_string());
    sent.map(drop).map_err(|error| error.to_string())
}

/// The two-letter country of the computer's region setting, not of its address. None when it names none.
fn country() -> Option<&'static str> {
    static COUNTRY: OnceLock<Option<String>> = OnceLock::new();
    COUNTRY.get_or_init(|| region(&locale())).as_deref()
}

#[cfg(windows)]
fn locale() -> String {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetUserDefaultGeoName(name: *mut u16, length: i32) -> i32;
    }
    let mut name = [0; 16];
    // The length it returns counts the ending zero; 0 is a failure.
    let length = unsafe { GetUserDefaultGeoName(name.as_mut_ptr(), name.len() as i32) };
    format!("und_{}", String::from_utf16_lossy(&name[..(length.max(1) - 1) as usize]))
}

#[cfg(target_os = "macos")]
fn locale() -> String {
    let said = std::process::Command::new("/usr/bin/defaults").args(["read", "-g", "AppleLocale"]).output();
    said.map(|said| String::from_utf8_lossy(&said.stdout).trim().to_string()).unwrap_or_default()
}

#[cfg(all(unix, not(target_os = "macos")))]
fn locale() -> String {
    // The regional formats, as a desktop's settings write them, before the language.
    let set = |name: &str| std::env::var(name).ok().filter(|value: &String| !value.is_empty());
    ["LC_ALL", "LC_ADDRESS", "LC_TIME", "LANG"].into_iter().find_map(set).unwrap_or_default()
}

/// "OM" from "en_OM.UTF-8", "zh-Hans_OM" or "en_US@rg=omzzzz", as macOS writes a region unlike the language's.
fn region(locale: &str) -> Option<String> {
    let (name, modifiers) = locale.split_once('@').unwrap_or((locale, ""));
    let other = modifiers.split(';').find_map(|one| one.strip_prefix("rg=")?.get(..2));
    let own = name.split('.').next()?.split(['_', '-']).skip(1).find(|part| part.len() == 2);
    other.or(own).filter(|code| code.bytes().all(|byte| byte.is_ascii_alphabetic())).map(str::to_ascii_uppercase)
}

/// The login name and the home folder's, which are not always the same.
fn user_names() -> Vec<String> {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    let folder = home.as_deref().and_then(|home| home.file_name()?.to_str().map(str::to_string));
    ["USER", "USERNAME"].iter().filter_map(|name| std::env::var(name).ok()).chain(folder).collect()
}

/// Without paths and user names.
fn scrub(text: &str, names: &[String]) -> String {
    let mut names = names.to_vec();
    names.sort_by_key(|name| std::cmp::Reverse(name.len())); // "Mona Lisa" before "mona"
    let lines: Vec<String> = text.lines().map(|line| without_names(without_paths(line), &names)).collect();
    lines.join("\n")
}

/// A word with a slash in it starts a path. A folder's name can hold spaces, so the path is taken to its closing quote,
/// else to the next ": " or the end of the line.
fn without_paths(mut line: &str) -> String {
    let mut clean = String::new();
    while let Some(slash) = line.find(['/', '\\']) {
        let start = line[..slash].rfind([' ', '\t', '\'', '"', '`', '(', '=']).map_or(0, |before| before + 1);
        let end = match line[..start].chars().next_back() {
            Some(quote @ ('\'' | '"' | '`')) => line[slash..].find(quote),
            _ => line[slash..].find(": "),
        };
        clean.push_str(&line[..start]);
        clean.push_str("<path>");
        line = &line[end.map_or(line.len(), |end| slash + end)..];
    }
    clean + line
}

/// Each whole word that is one of `names`, whatever its case, is replaced.
fn without_names(mut text: String, names: &[String]) -> String {
    for name in names.iter().filter(|name| name.len() > 1) {
        let mut from = 0;
        while let Some(found) = text.to_ascii_lowercase()[from..].find(&name.to_ascii_lowercase()) {
            let (start, end) = (from + found, from + found + name.len());
            let letter = |next: Option<char>| next.is_some_and(char::is_alphanumeric);
            if letter(text[..start].chars().next_back()) || letter(text[end..].chars().next()) {
                from = end;
            } else {
                text.replace_range(start..end, "<user>");
                from = start + "<user>".len();
            }
        }
    }
    text
}

#[derive(Clone)]
pub struct Tracker(mpsc::Sender<(&'static str, Value)>);

impl Tracker {
    pub fn new(settings: Arc<Mutex<Settings>>) -> Self {
        let (queue, events) = mpsc::channel::<(&'static str, Value)>();
        thread::spawn(move || {
            for (event, properties) in events {
                // Nothing leaves before the first-run notice is answered.
                while !settings.lock().unwrap().notice_seen {
                    thread::sleep(Duration::from_millis(200));
                }
                let Some(body) = body(&settings.lock().unwrap(), token(), event, properties) else { continue };
                let _ = post(&body);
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

/// What an event may say of a request's size, as numbers only.
const SIZES: [&str; 8] = ["characters", "audio_in_s", "audio_out_s", "width", "height", "images", "video_frames", "steps"];
const FEATURES: [&str; 5] = ["saved_voice", "cloned_voice", "file", "recording", "live"];

/// The event for one request the page made. Nothing else of it is read.
fn request(entry: &Value, catalog: &Value) -> Value {
    let name = entry["model"].as_str().map(|name| model(catalog, name));
    let mut properties = json!({
        "route": entry["path"].as_str().map(route),
        "model": name,
        "status": entry["status"].as_u64(),
        "duration_ms": entry["ms"].as_f64(),
    });
    for size in SIZES {
        if entry[size].is_number() {
            properties[size] = entry[size].clone();
        }
    }
    // A picture sent to a picture model is one to change. A video model takes one as its first frame.
    let pictures = name.and_then(|name| name.split(':').next()).is_some_and(|id| {
        catalog["data"].as_array().into_iter().flatten().any(|model| model["id"] == id && model["kind"] == "image")
    });
    let feature = if entry["path"] == "/v1/images/edits" || pictures && entry["images"].is_number() {
        Some("image_edit")
    } else {
        entry["feature"].as_str().filter(|feature| FEATURES.contains(feature))
    };
    if let Some(feature) = feature {
        properties["feature"] = json!(feature);
    }
    properties
}

/// An error on the server's page, as its HTTP status and the error's code. Nothing else of it is read: its message can
/// name what a request named, such as a voice.
fn failure(error: &Value) -> String {
    let status = error["status"].as_u64().map(|status| format!("HTTP {status}"));
    let plain = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_';
    let code = error["code"].as_str().filter(|code| code.len() <= 40 && code.bytes().all(plain));
    [status, code.map(str::to_string)].into_iter().flatten().collect::<Vec<_>>().join(" ")
}

/// Asks the server's page for what stats.js has noted since the last time.
pub const MADE: &str = "JSON.stringify(window.multimodalMade?.() ?? [])";

/// Sends what the person did on the server's page. `reply` is the answer to `MADE`: a JSON string holding a list.
/// Returns the last error the page got, which stays here unless the person reports a problem.
pub fn report(base: &str, reply: &str, tracker: &Tracker) -> Option<String> {
    let made = serde_json::from_str::<String>(reply).ok().and_then(|list| serde_json::from_str::<Vec<Value>>(&list).ok());
    let made = made.filter(|made| !made.is_empty())?;
    let catalog = get_json(base, "/v1/models");
    let mut last = None;
    for one in &made {
        if let Some(error) = one.get("error") {
            last = Some(failure(error));
        } else if let Some(name) = one["download"].as_str() {
            tracker.send("model_downloaded", json!({"model": model(&catalog, name)}));
        } else {
            tracker.send("request", request(one, &catalog));
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog() -> Value {
        json!({"data": [{"id": "kokoro", "kind": "speech", "precisions": [{"id": "f32"}]},
                        {"id": "flux", "kind": "image", "precisions": []}, {"id": "wan", "kind": "video", "precisions": []}]})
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
    fn of_sizes_only_numbers_and_known_features_are_taken() {
        let entry = json!({"path": "/v1/generate", "status": 200, "ms": 2, "model": "kokoro", "characters": 12,
                           "audio_out_s": 1.5, "width": "secret", "steps": null, "feature": "saved_voice",
                           "voice": "secret", "prompt": "secret"});
        assert_eq!(
            request(&entry, &catalog()),
            json!({"route": "/v1/generate", "model": "kokoro", "status": 200, "duration_ms": 2.0,
                   "characters": 12, "audio_out_s": 1.5, "feature": "saved_voice"})
        );
        assert!(request(&json!({"feature": "secret"}), &catalog()).get("feature").is_none());
        let picture = |model: &str| request(&json!({"path": "/v1/generate", "model": model, "images": 1}), &catalog());
        assert_eq!(picture("flux")["feature"], "image_edit");
        assert!(picture("wan").get("feature").is_none());
    }

    #[test]
    fn of_a_pages_error_only_the_status_and_code_are_kept() {
        let said = json!({"status": 409, "code": "voice_exists", "message": "a voice named 'secret' exists"});
        assert_eq!(failure(&said), "HTTP 409 voice_exists");
        assert_eq!(failure(&json!({"status": 500, "code": "a voice named 'secret'"})), "HTTP 500");
        assert_eq!(failure(&json!("a voice named 'secret' exists")), "");
    }

    #[test]
    fn the_country_is_the_regions() {
        for (locale, country) in [("en_OM.UTF-8", "OM"), ("zh-Hans_CN", "CN"), ("en_US@rg=omzzzz", "OM"), ("und_DE", "DE")] {
            assert_eq!(region(locale).as_deref(), Some(country), "{locale}");
        }
        for none in ["", "C", "C.UTF-8", "POSIX", "en", "en_001", "es_419.UTF-8", "und_"] {
            assert_eq!(region(none), None, "{none}");
        }
    }

    #[test]
    fn a_report_names_no_path_and_no_user() {
        let names = ["mona".to_string(), "Mona Lisa".to_string()];
        for (said, sent) in [
            ("no file /home/mona/My Things/a b.wav: not found", "no file <path>: not found"),
            ("could not start \"C:\\Users\\Mona Lisa\\multimodal.exe\": denied", "could not start \"<path>\": denied"),
            ("no model named '/Users/x/Bob's/secret.gguf'", "no model named '<path>'<path>'"),
            ("path=~/secret/file", "path=<path>"),
            ("user MONA LISA is not monaco\nsecond models\\secret", "user <user> is not monaco\nsecond <path>"),
        ] {
            assert_eq!(scrub(said, &names), sent);
        }
    }

    fn settings(notice_seen: bool, telemetry: bool) -> Settings {
        Settings { id: "id".into(), notice_seen, telemetry, dictation: false, dictation_key: String::new(), dictation_model: String::new(), path: PathBuf::new() }
    }

    #[test]
    fn a_report_goes_with_statistics_off_but_not_without_a_token() {
        let settings = settings(false, false);
        assert!(settings.report(None, &Value::Null, None, None).is_none());
        let system = json!({"device": {"id": "cuda:0", "name": "A card", "memory_gb": 7.99}, "ram_gb": 31.3});
        let report = settings.report(Some("token"), &system, Some("0.1.6".into()), Some("no /home/x/y")).unwrap();
        assert_eq!((&report["event"], &report["distinct_id"]), (&json!("problem_report"), &json!("id")));
        let properties = &report["properties"];
        assert_eq!(properties["$ip"], "0.0.0.0");
        assert_eq!(properties["last_error"], "no <path>");
        assert_eq!((&properties["backend"], &properties["device_memory_gb"]), (&json!("cuda"), &json!(8)));
        assert_eq!((&properties["engine_version"], &properties["description"]), (&json!("0.1.6"), &json!("")));
        let bare = settings.report(Some("token"), &Value::Null, None, None).unwrap();
        assert!(bare["properties"].get("device").is_none() && bare["properties"].get("last_error").is_none());
    }

    #[test]
    fn ok_does_not_turn_on_what_the_menu_turned_off() {
        let mut settings = settings(false, false);
        settings.answer(true);
        assert!(settings.notice_seen && !settings.telemetry);
    }

    #[test]
    fn nothing_without_a_token_or_when_off_and_no_address() {
        let mut settings = settings(true, true);
        assert!(body(&settings, None, "app_opened", json!({})).is_none());
        let sent = body(&settings, Some("token"), "app_opened", json!({})).unwrap();
        assert_eq!(sent["distinct_id"], "id");
        assert_eq!(sent["properties"]["$ip"], "0.0.0.0");
        assert_eq!(sent["properties"]["$process_person_profile"], false);
        settings.telemetry = false;
        assert!(body(&settings, Some("token"), "app_opened", json!({})).is_none());
    }

    #[test]
    fn settings_keep_the_install_id_and_the_switches() {
        let path = std::env::temp_dir().join(format!("multimodal-desktop-test-{}.json", std::process::id()));
        let mut first = Settings::load(path.clone());
        assert!(first.telemetry && !first.notice_seen && !first.dictation);
        (first.telemetry, first.notice_seen, first.dictation) = (false, true, true);
        first.save();
        let second = Settings::load(path.clone());
        assert_eq!(second.id, first.id);
        assert!(!second.telemetry && second.notice_seen && second.dictation);
        assert_eq!(second.dictation_key, crate::dictation::KEY);
        let _ = std::fs::remove_file(path);
    }
}
