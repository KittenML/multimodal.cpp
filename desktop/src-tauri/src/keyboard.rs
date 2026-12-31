//! The keyboard on macOS and Windows: typing text into the window in front. For Linux see x11.rs.

use std::error::Error;

use crate::dictation::{Keyboard, Now};

/// What was in front when this was made: on Windows the window, on macOS the app.
pub struct Front {
    front: isize,
    keyboard: Option<enigo::Enigo>,
}

impl Front {
    pub fn here() -> Result<Self, Box<dyn Error>> {
        Ok(Front { front: front(), keyboard: None })
    }
}

impl Keyboard for Front {
    /// macOS takes as much in one go, and drops the rest. Windows takes any amount, and lets no other key in between.
    const STEP: usize = 20;

    fn now(&mut self) -> Result<Now, Box<dyn Error>> {
        Ok(match () {
            _ if held() => Now::Held,
            _ if front() != self.front => Now::Away, // also while the screen is locked
            _ => Now::Free,
        })
    }

    fn write(&mut self, part: &str) -> Result<bool, Box<dyn Error>> {
        let keyboard = match self.keyboard.take() {
            Some(keyboard) => keyboard,
            None => enigo::Enigo::new(&enigo::Settings::default())?,
        };
        enigo::Keyboard::text(self.keyboard.insert(keyboard), part)?;
        Ok(true)
    }
}

/// Whether Ctrl, Shift, Alt or the Windows or Command key is down.
#[cfg(windows)]
fn held() -> bool {
    [0x10, 0x11, 0x12, 0x5b, 0x5c].into_iter().any(is_down) // Shift, Ctrl, Alt, both Windows keys
}

#[cfg(windows)]
#[link(name = "user32")]
extern "system" {
    fn GetAsyncKeyState(key: i32) -> i16;
    fn GetForegroundWindow() -> isize;
}

#[cfg(windows)]
pub fn is_down(key: i32) -> bool {
    unsafe { GetAsyncKeyState(key) < 0 }
}

#[cfg(windows)]
fn front() -> isize {
    unsafe { GetForegroundWindow() }
}

#[cfg(target_os = "macos")]
fn held() -> bool {
    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn CGEventSourceFlagsState(state: i32) -> u64;
    }
    unsafe { CGEventSourceFlagsState(0) & 0x1e_0000 != 0 } // Shift, Control, Option, Command
}

#[cfg(target_os = "macos")]
fn front() -> isize {
    let app = objc2_app_kit::NSWorkspace::sharedWorkspace().frontmostApplication();
    app.map_or(0, |app| app.processIdentifier() as isize)
}
