//! Finds, installs, starts and stops the Multimodal.cpp engine. It is installed by the repository's own scripts.

use std::collections::VecDeque;
use std::ffi::{OsStr, OsString};
use std::io::{BufRead, BufReader, Read};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdout, Command, Stdio};
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use std::{env, fs, thread};

const EXE: &str = if cfg!(windows) { "multimodal.exe" } else { "multimodal" };
#[cfg(not(windows))]
const INSTALLER: (&str, &str) = ("install.sh", include_str!("../../../install.sh"));
#[cfg(windows)]
const INSTALLER: (&str, &str) = ("install.ps1", include_str!("../../../install.ps1"));

/// The process this app started: the installer, then the server's watcher. Nothing starts once the app is quitting.
#[derive(Default)]
pub struct Owned(Mutex<(bool, Option<Child>)>);

impl Owned {
    fn spawn(&self, command: &mut Command) -> Result<(Option<ChildStdout>, Option<ChildStderr>), String> {
        // Its own group, so that quitting during an install also ends the downloads.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(command, 0);
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(command, 0x0800_0000); // CREATE_NO_WINDOW
        let mut slot = self.0.lock().unwrap();
        if slot.0 {
            return Err("the app is closing".into());
        }
        let mut child = command.spawn().map_err(|error| format!("could not start {:?}: {error}", command.get_program()))?;
        let pipes = (child.stdout.take(), child.stderr.take());
        slot.1 = Some(child);
        Ok(pipes)
    }

    /// Whether the process succeeded, once it has ended.
    fn finished(&self) -> Option<bool> {
        let mut slot = self.0.lock().unwrap();
        let success = match slot.1.as_mut()?.try_wait() {
            Ok(status) => status?.success(),
            Err(_) => false,
        };
        slot.1 = None;
        Some(success)
    }

    /// Ends what the app started, for good. A server it found running is not here, so it stays.
    pub fn stop(&self) {
        self.0.lock().unwrap().0 = true;
        self.kill();
    }

    /// Ends what the app started, to start something else.
    pub fn kill(&self) {
        let mut slot = self.0.lock().unwrap();
        let Some(mut child) = slot.1.take() else { return };
        if child.stdin.take().is_some() {
            wait(&mut child, Duration::from_secs(12)); // the watcher: it ends the server now that its input is closed
        } else {
            #[cfg(unix)]
            {
                // The installer and its downloads.
                unsafe { libc::kill(-(child.id() as i32), libc::SIGTERM) };
                wait(&mut child, Duration::from_secs(10));
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Gives a process this long to end by itself.
fn wait(child: &mut Child, most: Duration) {
    let deadline = Instant::now() + most;
    while Instant::now() < deadline && matches!(child.try_wait(), Ok(None)) {
        thread::sleep(Duration::from_millis(50));
    }
}

/// What the app's second copy does (`--watch ENGINE ARGS…`): runs the server and ends it when its input closes, which
/// it does when the app quits, crashes or is ended by force.
pub fn watch(mut args: impl Iterator<Item = OsString>) -> ! {
    let mut run = command(args.next().unwrap_or_default());
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut run, 0x0800_0000); // CREATE_NO_WINDOW
    let mut server = match run.args(args).stdin(Stdio::null()).spawn() {
        Ok(server) => server,
        Err(error) => {
            eprintln!("could not start {:?}: {error}", run.get_program());
            std::process::exit(1);
        }
    };
    let (closed, app) = mpsc::channel();
    thread::spawn(move || {
        let _ = std::io::stdin().read_to_end(&mut Vec::new());
        let _ = closed.send(());
    });
    loop {
        if let Ok(Some(status)) = server.try_wait() {
            std::process::exit(status.code().unwrap_or(1));
        }
        if app.recv_timeout(Duration::from_millis(100)).is_ok() {
            #[cfg(unix)]
            {
                // The server stops its model runners itself when asked this way.
                unsafe { libc::kill(server.id() as i32, libc::SIGTERM) };
                wait(&mut server, Duration::from_secs(10));
            }
            // On Windows the runners are in a job object of the server and end with it.
            let _ = server.kill();
            let _ = server.wait();
            std::process::exit(0);
        }
    }
}

/// `program` without the folders an AppImage adds to the environment: the engine, the installer and the browser must not
/// load its libraries.
fn command(program: impl AsRef<OsStr>) -> Command {
    let mut command = Command::new(program);
    if let Some(folder) = env::current_exe().ok().and_then(|app| appimage(var("APPDIR")?, &app)) {
        for (name, value) in without(&folder, env::vars_os()) {
            match value {
                Some(kept) => command.env(name, kept),
                None => command.env_remove(name),
            };
        }
    }
    command
}

/// The AppImage's folder when this app runs from one. Another program can have set APPDIR, to a folder that holds more.
fn appimage(appdir: PathBuf, app: &Path) -> Option<PathBuf> {
    let real = appdir.canonicalize().ok()?;
    app.starts_with(real).then_some(appdir)
}

/// The variables that name something in `folder`, each with what is left of it.
fn without(folder: &Path, all: impl Iterator<Item = (OsString, OsString)>) -> Vec<(OsString, Option<OsString>)> {
    let named = all.filter(|(_, value)| env::split_paths(value).any(|path| path.starts_with(folder)));
    named.map(|(name, value)| (name, outside(&value, folder))).collect()
}

/// Opens a link in the person's browser.
pub fn browse(link: &str) {
    // A mail address keeps these as they are, and the scripts that xdg-open calls stumble over them.
    let link = link.replace(' ', "%20").replace('"', "%22").replace('\'', "%27");
    if cfg!(feature = "e2e") {
        return eprintln!("BROWSER {link}");
    }
    let mut run = if cfg!(target_os = "macos") {
        command("/usr/bin/open")
    } else if cfg!(windows) {
        let mut run = command("rundll32.exe");
        run.arg("url.dll,FileProtocolHandler");
        run
    } else {
        command("xdg-open")
    };
    let started = run.arg(link).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
    match started {
        Ok(mut child) => drop(thread::spawn(move || child.wait())),
        Err(error) => eprintln!("could not open the browser: {error}"),
    }
}

/// The entries of a search path that are not under `folder`. An empty entry means the current folder, so it goes too.
fn outside(value: &OsStr, folder: &Path) -> Option<std::ffi::OsString> {
    let kept = env::split_paths(value).filter(|path| !path.as_os_str().is_empty() && !path.starts_with(folder));
    env::join_paths(kept).ok().filter(|kept| !kept.is_empty())
}

fn var(name: &str) -> Option<PathBuf> {
    env::var_os(name).filter(|value| !value.is_empty()).map(PathBuf::from)
}

/// The folder the install scripts put the engine in.
fn installed() -> Option<PathBuf> {
    if cfg!(windows) {
        var("LOCALAPPDATA").map(|folder| folder.join("Programs\\Multimodal.cpp\\bin"))
    } else {
        var("MULTIMODAL_PREFIX").or_else(|| var("HOME").map(|home| home.join(".local"))).map(|prefix| prefix.join("bin"))
    }
}

/// Where the install scripts put the engine, then PATH.
pub fn find() -> Option<PathBuf> {
    let path = env::var_os("PATH").unwrap_or_default();
    installed().into_iter().chain(env::split_paths(&path)).map(|folder| folder.join(EXE)).find(|file| file.is_file())
}

pub fn version(engine: &Path) -> Option<String> {
    let mut run = command(engine);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut run, 0x0800_0000);
    let output = run.arg("--version").stdin(Stdio::null()).output().ok()?;
    String::from_utf8_lossy(&output.stdout).split_whitespace().last().map(str::to_string)
}

fn forward(pipe: Option<impl Read + Send + 'static>, lines: mpsc::Sender<String>) {
    let Some(pipe) = pipe else { return };
    thread::spawn(move || {
        for line in BufReader::new(pipe).split(b'\n').map_while(Result::ok) {
            let _ = lines.send(String::from_utf8_lossy(&line).trim_end().to_string());
        }
    });
}

/// Runs the install script. `report` gets a status line and, while it downloads, how far that is from 0 to 1.
pub fn install(owned: &Owned, folder: &Path, report: &dyn Fn(String, Option<f64>)) -> Result<(), String> {
    let script = folder.join(INSTALLER.0);
    fs::write(&script, INSTALLER.1).map_err(|error| format!("could not write {}: {error}", script.display()))?;
    let mut run = if cfg!(windows) {
        let mut shell = command("powershell.exe");
        // From a PowerShell 7 window it inherits that one's module path, and then has no Get-FileHash.
        shell.env_remove("PSModulePath");
        shell.args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"]);
        shell
    } else {
        command("sh")
    };
    run.arg(&script).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let started = SystemTime::now() - Duration::from_secs(5);
    let clock = Instant::now();
    let (out, err) = owned.spawn(&mut run)?;
    let (send, lines) = mpsc::channel();
    forward(out, send.clone());
    forward(err, send);

    let mut tail = VecDeque::new(); // the end of the output, for the message when it fails
    let mut keep = |line: String| {
        eprintln!("installer: {line}");
        tail.push_back(line);
        if tail.len() > 12 {
            tail.pop_front();
        }
    };
    let mut sizes = None;
    let success = loop {
        lines.try_iter().for_each(&mut keep);
        if let Some(success) = owned.finished() {
            break success;
        }
        let seconds = clock.elapsed().as_secs();
        match downloading(started) {
            Some((name, bytes)) => {
                let total = sizes.get_or_insert_with(release_sizes).iter().find(|(file, _)| *file == name).map(|f| f.1);
                let megabytes = bytes / 1_000_000;
                match total.filter(|total| *total > 0) {
                    Some(total) if bytes >= total => report(format!("Unpacking the engine ({seconds} s)"), None),
                    Some(total) => report(
                        format!("Downloading the engine: {megabytes} of {} MB", total / 1_000_000),
                        Some(bytes as f64 / total as f64),
                    ),
                    None => report(format!("Downloading the engine: {megabytes} MB"), None),
                }
            }
            None => report(format!("Installing the engine ({seconds} s)"), None),
        }
        thread::sleep(Duration::from_millis(300));
    };
    // What the script said last can still be on its way.
    while let Ok(line) = lines.recv_timeout(Duration::from_millis(500)) {
        keep(line);
    }
    if success {
        return Ok(());
    }
    let said = Vec::from(tail).join("\n");
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(5))).build().into();
    Err(match agent.head("https://github.com").call() {
        Err(ureq::Error::StatusCode(_)) | Ok(_) => said,
        Err(_) => format!("The engine comes from GitHub, which this computer cannot reach. Check the internet connection, then try again.\n\n{said}"),
    })
}

/// The newest release file in the install script's download folder: its name and the bytes there so far.
fn downloading(since: SystemTime) -> Option<(String, u64)> {
    let (root, prefix) = if cfg!(windows) {
        (PathBuf::from(env::var_os("LOCALAPPDATA")?).join("Programs"), ".mm-")
    } else {
        (env::temp_dir(), "tmp.") // the script's `mktemp -d`
    };
    fs::read_dir(root)
        .ok()?
        .flatten()
        .filter(|folder| folder.file_name().to_string_lossy().starts_with(prefix))
        .flat_map(|folder| fs::read_dir(folder.path()).into_iter().flatten().flatten())
        .filter_map(|file| {
            let name = file.file_name().into_string().ok()?;
            if !download_name(&name) {
                return None;
            }
            // Asked of the file itself: Windows updates a folder's listing late while a file grows.
            let about = fs::metadata(file.path()).ok()?;
            let changed = about.modified().ok()?;
            (about.is_file() && changed >= since).then_some((changed, name, about.len()))
        })
        .max()
        .map(|(_, name, bytes)| (name, bytes))
}

// The installer also creates a pipe, checksum and completion marker with the same prefix.
fn download_name(name: &str) -> bool {
    let archive = match name.rsplit_once(".part") {
        Some((base, part)) if part.len() == 3 && part.bytes().all(|b| b.is_ascii_digit()) => base,
        _ => name,
    };
    archive.starts_with("multimodal-") && [".tar.gz", ".tar.xz", ".zip"].iter().any(|ext| archive.ends_with(ext))
}

/// The sizes of the newest release's files, to show a download as a share. Empty when GitHub does not answer.
fn release_sizes() -> Vec<(String, u64)> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(5))).build().into();
    let reply = agent
        .get("https://api.github.com/repos/KittenML/multimodal.cpp/releases/latest")
        .header("User-Agent", "multimodal-desktop")
        .call()
        .ok()
        .and_then(|mut reply| reply.body_mut().read_to_string().ok())
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
    let Some(reply) = reply else { return Vec::new() };
    let assets = reply["assets"].as_array().into_iter().flatten();
    assets.filter_map(|asset| Some((asset["name"].as_str()?.to_string(), asset["size"].as_u64()?))).collect()
}

const SYSTEM: &str = if cfg!(windows) {
    "-windows-x64-"
} else if cfg!(target_os = "macos") {
    "-macos-arm64-"
} else {
    "-linux-x64-"
};

/// Whether the install script put this engine in `folder` from a release. One from a package manager, in another folder
/// or built from source is the person's own to update.
fn from_release(engine: &Path, version: &str, folder: &Path) -> bool {
    if engine.parent() != Some(folder) {
        return false;
    }
    if cfg!(windows) {
        return true; // install.ps1 keeps no tag. The version of what it builds from source is "local", never an old one.
    }
    // install.sh links it to lib/multimodal/releases/TAG-PACKAGE.RANDOM/bin/multimodal. A build has no tag there.
    let file = engine.canonicalize().unwrap_or_default();
    let release = file.ancestors().nth(2).filter(|folder| folder.parent().is_some_and(|all| all.ends_with("multimodal/releases")));
    let name = release.and_then(|folder| folder.file_name()?.to_str()).unwrap_or_default();
    name.starts_with(&format!("v{version}{SYSTEM}")) && !name.contains("-kitten.") // that smaller package was a choice
}

/// The version of an engine that the install script put in `folder` from a release. It says it with a "v": v0.1.6.
fn release_here(engine: &Path, folder: &Path) -> Option<String> {
    let here = version(engine)?.trim_start_matches('v').to_string();
    from_release(engine, &here, folder).then_some(here)
}

/// The engine's version and the newest release's, when that is newer and has a package for this computer's system.
/// Read from the release's list of checksums, which GitHub's limit on questions per address does not cover.
pub fn newer(engine: &Path) -> Option<(String, String)> {
    let here = release_here(engine, &installed()?)?;
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(5))).build().into();
    let sums = agent.get("https://github.com/KittenML/multimodal.cpp/releases/latest/download/SHA256SUMS").call();
    let new = newer_in(&sums.ok()?.body_mut().read_to_string().ok()?, &here)?;
    Some((here, new))
}

fn newer_in(sums: &str, installed: &str) -> Option<String> {
    let numbers = |version: &str| -> Option<Vec<u32>> {
        version.split(['-', '+']).next()?.split('.').map(|part| part.parse().ok()).collect()
    };
    let names = sums.lines().filter_map(|line| line.split_whitespace().nth(1));
    let version = names.filter_map(|name| Some(name.trim_start_matches('*').strip_prefix("multimodal-v")?.split_once(SYSTEM)?.0)).next()?;
    (numbers(version)? > numbers(installed)?).then(|| version.to_string())
}

/// An agent for the server on this computer: never through a proxy.
pub fn local_agent(timeout: Option<Duration>) -> ureq::Agent {
    ureq::Agent::config_builder().proxy(None).timeout_global(timeout).build().into()
}

fn get(port: u16, path: &str) -> Option<String> {
    let agent = local_agent(Some(Duration::from_secs(3)));
    agent.get(format!("http://127.0.0.1:{port}{path}")).call().ok()?.body_mut().read_to_string().ok()
}

/// Whether a `multimodal serve` with its web page answers on this port.
fn serves_page(port: u16) -> bool {
    get(port, "/").is_some_and(|page| page.contains("<title>Multimodal.cpp"))
}

/// The locks a server holds in its user's folder for as long as it has the port: the first by `multimodal serve`, the
/// second by every server with a page. The page that `multimodal run MODEL` leaves open holds only the second.
fn lock_paths(port: u16) -> Vec<PathBuf> {
    // `multimodal_home()` in tools/multimodal/download.cc.
    let home = var("MULTIMODAL_HOME").or_else(|| {
        if cfg!(windows) {
            var("LOCALAPPDATA").map(|folder| folder.join("multimodal"))
        } else {
            var("HOME").map(|folder| folder.join(".cache/multimodal"))
        }
    });
    let names = [format!("serve/{port}.lock"), format!("serve/{port}.page.lock")];
    home.into_iter().flat_map(|home| names.each_ref().map(|name| home.join(name))).collect()
}

/// Whether the server on this port is this user's own. Anyone else on the computer can serve a page that looks the same.
pub fn ours(port: u16) -> bool {
    lock_paths(port).iter().any(|lock| held(lock))
}

/// Returns when the server on this port ends, however it ends: the system then drops its lock.
/// shortcut: a server stopped gently closes its port a moment before that; closing the gap needs a proof from the engine.
pub fn until_gone(port: u16) {
    for lock in lock_paths(port).iter().flat_map(fs::File::open) {
        let _ = lock.lock_shared();
    }
}

fn held(lock: &Path) -> bool {
    let Ok(file) = fs::File::open(lock) else { return false };
    #[cfg(unix)]
    if !file.metadata().is_ok_and(|about| std::os::unix::fs::MetadataExt::uid(&about) == unsafe { libc::geteuid() }) {
        return false; // a MULTIMODAL_HOME that others write to
    }
    // Shared: a lock of its own, even for a moment, would turn away a server that starts right then.
    matches!(file.try_lock_shared(), Err(fs::TryLockError::WouldBlock))
}

pub enum Port {
    /// The user's own server is already there: use it, and leave it running.
    Running(u16),
    Free(u16),
}

pub fn port() -> Port {
    // The page keeps its history per port, so the same one is taken each time where possible.
    for port in 8000..8010 {
        if ours(port) && serves_page(port) {
            return Port::Running(port);
        }
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return Port::Free(port);
        }
    }
    Port::Free(8000) // the server then says why it cannot listen
}

pub struct Failure {
    pub message: String,
    /// Trying again should install the latest engine first.
    pub reinstall: bool,
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Failure { message, reinstall: false }
    }
}

/// Starts `multimodal serve` on loopback and waits until it shows its page.
pub fn serve(owned: &Owned, engine: &Path, port: u16, log: &Path) -> Result<(), Failure> {
    let file = fs::File::create(log).map_err(|error| format!("could not write {}: {error}", log.display()))?;
    let also = file.try_clone().map_err(|error| error.to_string())?;
    let app = env::current_exe().map_err(|error| error.to_string())?;
    // Not `command`: the second copy of an AppImage needs its libraries. It takes them off the engine's path itself.
    let mut run = Command::new(app);
    run.arg("--watch").arg(engine).args(["serve", "--port", &port.to_string()]);
    run.stdin(Stdio::piped()).stdout(also).stderr(file);
    owned.spawn(&mut run)?;
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut answered = None;
    loop {
        if get(port, "/health").is_some() {
            let mine = ours(port);
            if mine && serves_page(port) {
                return Ok(());
            }
            // An engine from before 0.1.4 takes no lock and has no page. One that lost the port to others ends at once.
            if mine || answered.get_or_insert_with(Instant::now).elapsed() > Duration::from_secs(10) {
                owned.kill();
                return Err(Failure {
                    message: format!("{} is older than this app: it has no web page. Try again installs the latest engine.", engine.display()),
                    reinstall: true,
                });
            }
        }
        if owned.finished().is_some() || Instant::now() > deadline {
            let said = fs::read_to_string(log).unwrap_or_default();
            let mut last: Vec<&str> = said.lines().rev().take(12).collect();
            last.reverse();
            return Err(format!("The engine did not start.\n{}", last.join("\n")).into());
        }
        thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_counts_only_archives_and_their_parts() {
        for archive in [
            "multimodal-v1-macos-arm64-metal.tar.xz",
            "multimodal-v1-linux-x64-cpu.tar.gz",
            "multimodal-v1-windows-x64-cuda.zip",
        ] {
            assert!(download_name(archive));
            assert!(download_name(&format!("{archive}.part001")));
            for suffix in [".pipe", ".sha256", ".done", ".part001.done"] {
                assert!(!download_name(&format!("{archive}{suffix}")));
            }
        }
        assert!(!download_name("other.tar.gz"));
    }

    #[test]
    fn only_a_newer_release_with_a_package_for_this_system_is_offered() {
        let release = |version: &str| {
            let packages = ["linux-x64-cpu.tar.xz", "macos-arm64-metal.tar.gz", "windows-x64-cpu.zip"];
            packages.map(|package| format!("{:064} *multimodal-v{version}-{package}\r\n", 0)).concat()
        };
        assert_eq!(newer_in(&release("0.1.10"), "0.1.6").as_deref(), Some("0.1.10"));
        for (newest, installed) in [("0.1.6", "0.1.6"), ("0.1.6", "0.1.10"), ("0.1.6", "0.1.7-dev"), ("0.1.7", "local"), ("0.1.7", "")] {
            assert_eq!(newer_in(&release(newest), installed), None, "{newest} {installed}");
        }
        assert_eq!(newer_in("00 multimodal-v0.1.7-other-cpu.tar.gz\n", "0.1.6"), None, "it has no package to install here");
    }

    #[cfg(unix)]
    #[test]
    fn only_an_engine_that_the_script_took_from_a_release_is_updated() {
        let home = env::temp_dir().join(format!("multimodal-desktop-engines-{}", std::process::id()));
        let bin = home.join("bin");
        fs::create_dir_all(&bin).unwrap();
        let link = |folder: String| {
            let real = home.join(folder).join("bin");
            fs::create_dir_all(&real).unwrap();
            fs::write(real.join(EXE), "#!/bin/sh\necho multimodal v0.1.6\n").unwrap();
            fs::set_permissions(real.join(EXE), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            let _ = fs::remove_file(bin.join(EXE));
            std::os::unix::fs::symlink(real.join(EXE), bin.join(EXE)).unwrap();
        };
        let ours = |version: &str| from_release(&bin.join(EXE), version, &bin);
        link(format!("lib/multimodal/releases/v0.1.6{SYSTEM}cpu.a1B2c3"));
        assert!(ours("0.1.6"));
        assert!(!ours("0.1.7"), "the file is not the release's");
        // Asked again for a moment: a file cannot start while a process that another test starts still has it open.
        let says = (0..50).find_map(|_| {
            thread::sleep(Duration::from_millis(20));
            version(&bin.join(EXE))
        });
        assert_eq!(says.as_deref(), Some("v0.1.6"), "as a release says it");
        assert_eq!(release_here(&bin.join(EXE), &bin).as_deref(), Some("0.1.6"));
        assert!(!from_release(&bin.join(EXE), "0.1.6", &home), "found on PATH");
        for own in [format!("lib/multimodal/releases/source-0123456789ab{SYSTEM}cpu.a1B2c3"), "source/build".into(),
                    format!("lib/multimodal/releases/v0.1.6{SYSTEM}cpu-kitten.a1B2c3"), format!("v0.1.6{SYSTEM}cpu")] {
            link(own.clone());
            assert!(!ours("0.1.6"), "{own}");
        }
        fs::remove_file(bin.join(EXE)).unwrap();
        fs::write(bin.join(EXE), "").unwrap();
        assert!(!ours("0.1.6"), "a file of the person's own");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn appimage_folders_leave_the_search_path() {
        let folder = Path::new("/tmp/.mount_app");
        let value = env::join_paths(["/tmp/.mount_app/usr/lib", "/usr/lib", ""]).unwrap();
        assert_eq!(outside(&value, folder), Some("/usr/lib".into()));
        assert_eq!(outside(OsStr::new("/tmp/.mount_app/usr/bin"), folder), None);
        let all = [("PATH", "/tmp/.mount_app/usr/bin"), ("GTK_PATH", "/tmp/.mount_app/usr/lib/gtk-3.0"), ("HOME", "/home/me")];
        let left = without(folder, all.into_iter().map(|(name, value)| (name.into(), value.into())));
        assert_eq!(left, [("PATH".into(), None), ("GTK_PATH".into(), None)], "every variable, not only the search paths");
    }

    #[test]
    fn an_appdir_that_is_not_this_apps_is_left_alone() {
        let home = env::temp_dir().canonicalize().unwrap();
        let inside = home.join("usr").join("bin").join("multimodal-desktop");
        assert_eq!(appimage(home.clone(), &inside), Some(home.clone()));
        assert_eq!(appimage(home, Path::new("/usr/bin/multimodal-desktop")), None, "HOME and all would go");
    }

    /// Another user of this computer can listen on the port and serve a page with the same title.
    #[test]
    fn a_page_from_someone_else_is_not_used() {
        let listener = (8000..8010).find_map(|port| TcpListener::bind(("127.0.0.1", port)).ok()).unwrap();
        let theirs = listener.local_addr().unwrap().port();
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let _ = stream.read(&mut [0; 4096]);
                let _ = std::io::Write::write_all(
                    &mut stream,
                    b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 29\r\n\r\n<title>Multimodal.cpp</title>",
                );
            }
        });
        assert!(serves_page(theirs), "the pretend server does not answer");
        assert!(!matches!(port(), Port::Running(used) if used == theirs), "someone else's page was taken");
    }

    #[test]
    fn only_a_lock_that_is_held_counts() {
        let path = env::temp_dir().join(format!("multimodal-desktop-lock-{}", std::process::id()));
        assert!(!held(&path));
        let server = fs::File::create(&path).unwrap();
        assert!(!held(&path), "the file a server that has ended leaves");
        let looking = fs::File::open(&path).unwrap();
        looking.lock_shared().unwrap();
        assert!(!held(&path), "another look at the same time is no server");
        drop(looking);
        server.lock().unwrap();
        assert!(held(&path));
        drop(server);
        let _ = fs::remove_file(path);
    }

    /// `multimodal run MODEL` leaves a page open that holds only the second lock. The app uses it, and leaves it running.
    #[test]
    fn a_page_that_a_run_left_open_is_ours() {
        let home = env::temp_dir().join(format!("multimodal-desktop-home-{}", std::process::id()));
        fs::create_dir_all(home.join("serve")).unwrap();
        env::set_var("MULTIMODAL_HOME", &home);
        assert!(!ours(8017));
        let page = fs::File::create(home.join("serve/8017.page.lock")).unwrap();
        page.lock().unwrap();
        assert!(ours(8017) && !ours(8018));
        let (gone, stopped) = mpsc::channel();
        thread::spawn(move || {
            until_gone(8017);
            let _ = gone.send(());
        });
        assert!(stopped.recv_timeout(Duration::from_millis(300)).is_err(), "the page still runs");
        drop(page);
        assert!(stopped.recv_timeout(Duration::from_secs(5)).is_ok(), "the page has ended");
        env::remove_var("MULTIMODAL_HOME");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn quitting_ends_the_process_and_starts_no_other() {
        let owned = Owned::default();
        let mut run = Command::new(if cfg!(windows) { "ping" } else { "sleep" });
        if cfg!(windows) {
            run.args(["-n", "60", "127.0.0.1"]);
        } else {
            run.arg("60");
        }
        owned.spawn(run.stdout(Stdio::null())).unwrap();
        assert_eq!(owned.finished(), None);
        let started = Instant::now();
        owned.stop();
        assert!(started.elapsed() < Duration::from_secs(10));
        assert!(owned.spawn(&mut run).is_err());
    }
}
