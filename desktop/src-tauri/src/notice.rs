//! The sign of dictation under Wayland, where a window of this app would take the keyboard: a notification that stays.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use zbus::blocking::{connection::Builder, Connection, MessageIterator};
use zbus::zvariant::Value;

use crate::dictation::Order;

const NAME: &str = "org.freedesktop.Notifications";
const PATH: &str = "/org/freedesktop/Notifications";
/// Sway and others tell nobody that they are locked, but these run only while they are.
const LOCKS: [&str; 4] = ["swaylock", "hyprlock", "waylock", "gtklock"];

pub struct Notice {
    session: Connection,
    system: Option<Connection>,
    /// The number of the notification, or 0.
    id: Arc<AtomicU32>,
}

impl Notice {
    /// When the notification goes, the recording is cancelled: it must not go on without a sign.
    pub fn new(orders: mpsc::Sender<Order>) -> zbus::Result<Self> {
        let soon = |bus: Builder<'static>| bus.method_timeout(Duration::from_secs(2)).build();
        let session = soon(Builder::session()?)?;
        let id = Arc::new(AtomicU32::new(0));
        let bus = Some("org.freedesktop.DBus");
        for rule in ["interface='org.freedesktop.Notifications',member='NotificationClosed'", "member='NameOwnerChanged',arg0='org.freedesktop.Notifications'"] {
            session.call_method(bus, "/org/freedesktop/DBus", bus, "AddMatch", &format!("type='signal',{rule}"))?;
        }
        let (messages, shown) = (MessageIterator::from(&session), id.clone());
        std::thread::spawn(move || {
            for message in messages.flatten() {
                let id = shown.load(Ordering::Relaxed);
                let gone = match message.header().member().map(|member| member.as_str()) {
                    Some("NotificationClosed") => message.body().deserialize::<(u32, u32)>().is_ok_and(|(one, why)| one == id && why != 3), // 3: by this app
                    member => member == Some("NameOwnerChanged"), // the program that showed it ended
                };
                if gone && id != 0 && shown.compare_exchange(id, 0, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                    let _ = orders.send(Order::Cancel);
                }
            }
        });
        Ok(Notice { session, system: Builder::system().and_then(soon).ok(), id })
    }

    /// Without a `state` it goes.
    pub fn show(&mut self, state: &str, text: &str) -> zbus::Result<()> {
        let id = self.id.load(Ordering::Relaxed);
        if state.is_empty() {
            self.id.store(0, Ordering::Relaxed);
            if id != 0 {
                self.session.call_method(Some(NAME), PATH, Some(NAME), "CloseNotification", &id)?;
            }
            return Ok(());
        }
        let more = if state == "listening" { "Press your key again to stop. Close this to cancel." } else { "" };
        // Urgent, and without an end: other ones go by themselves, or are not shown at all at times.
        let hints = HashMap::from([("urgency", Value::U8(2)), ("transient", Value::Bool(true))]);
        let notice = ("Multimodal.cpp", id, "", text, more, [""; 0].as_slice(), hints, 0);
        let shown: u32 = self.session.call_method(Some(NAME), PATH, Some(NAME), "Notify", &notice)?.body().deserialize()?;
        self.id.store(shown, Ordering::Relaxed);
        Ok(())
    }

    /// Whether the screen is locked, as far as the desktop says so.
    pub fn locked(&self) -> bool {
        let hint = self.system.as_ref().and_then(|system| {
            let (session, get) = ("/org/freedesktop/login1/session/auto", Some("org.freedesktop.DBus.Properties"));
            let reply = system.call_method(Some("org.freedesktop.login1"), session, get, "Get", &("org.freedesktop.login1.Session", "LockedHint"));
            reply.ok()?.body().deserialize::<Value>().ok()?.downcast::<bool>().ok()
        });
        let saver = || {
            let (name, path) = ("org.freedesktop.ScreenSaver", "/org/freedesktop/ScreenSaver");
            self.session.call_method(Some(name), path, Some(name), "GetActive", &()).ok()?.body().deserialize::<bool>().ok()
        };
        hint == Some(true) || saver() == Some(true) || lock_runs(unsafe { libc::getuid() })
    }
}

/// Whether one of these runs for this user. Another one's locks another screen.
fn lock_runs(user: u32) -> bool {
    let mut running = std::fs::read_dir("/proc").into_iter().flatten().flatten().map(|one| one.path());
    running.any(|one| {
        let read = |file: &str| std::fs::read_to_string(one.join(file)).unwrap_or_default();
        // The folder itself can be root's: swaylock may start with its rights.
        LOCKS.contains(&read("comm").trim()) && read("status").lines().any(|line| line.starts_with(&format!("Uid:\t{user}\t")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_lock_of_this_user_counts() {
        let mut command = std::process::Command::new("sh");
        let mut lock = command.args(["-c", "printf waylock > /proc/$$/comm; read _"]).stdin(std::process::Stdio::piped()).spawn().unwrap();
        let user = unsafe { libc::getuid() };
        assert!((0..200).any(|_| lock_runs(user) || { std::thread::sleep(Duration::from_millis(10)); false }));
        assert!(!lock_runs(user + 1));
        drop(lock.stdin.take());
        lock.wait().unwrap();
        assert!(!lock_runs(user));
    }
}
