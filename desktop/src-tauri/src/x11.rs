//! The keyboard on X11: typing text into the window in front.
//!
//! A letter of the active layout is typed with its own key. Any other gets a key that has no meaning, for a while. This
//! is done here because the enigo library looks only at the first layout: with a second one active it types nonsense.

use std::error::Error;
use std::time::{Duration, Instant};

use x11rb::connection::Connection;
use x11rb::protocol::xproto::{
    ChangeWindowAttributesAux, ConnectionExt as _, EventMask, GrabMode, KeyButMask, ModMask, NotifyMode, KEY_PRESS_EVENT,
    KEY_RELEASE_EVENT,
};
use x11rb::protocol::xtest::ConnectionExt as _;
use x11rb::protocol::Event;
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as _;
use x11rb::CURRENT_TIME;

use crate::dictation::{Keyboard, Now};

/// An app looks up what a key means when it gets to it. So a key keeps its letter for this long after it was pressed,
/// for apps that are behind.
const REST: Duration = Duration::from_millis(100);
/// After each letter.
const PAUSE: Duration = Duration::from_millis(2);
const SHIFT: u32 = 0xffe1;
const CAPS_LOCK: u32 = 0xffe5;

/// The window that was in front when this was made, and the keyboard to type into it.
pub struct Front {
    display: RustConnection,
    root: u32,
    window: u32,
    /// A program has all keys for itself: a screen lock, an open menu, or this app while its key is held.
    grabbed: bool,
    /// The keys that make a letter a command, once this types: Ctrl, Alt and the Windows key. See `guard`.
    guards: Vec<u8>,
    /// Caps Lock was on. It is off while this types.
    capitals: bool,
    /// The keys that are held or locked, and in bits 13 and 14 the active layout.
    state: u16,
    first: u8,
    /// What the keys mean: `width` symbols for each, two for each layout, without and with Shift.
    map: Vec<u32>,
    width: usize,
    /// The places on keys without a meaning.
    free: Vec<Free>,
}

struct Free {
    key: u8,
    shift: bool,
    symbol: u32,
    used: Option<Instant>,
}

impl Front {
    pub fn here() -> Result<Self, Box<dyn Error>> {
        let (display, screen) = x11rb::connect(None)?;
        let setup = display.setup();
        let (root, first, last) = (setup.roots[screen].root, setup.min_keycode, setup.max_keycode);
        let window = display.get_input_focus()?.reply()?.focus;
        if window > 1 {
            // Not 0 or 1, which mean none.
            display.change_window_attributes(window, &ChangeWindowAttributesAux::new().event_mask(EventMask::FOCUS_CHANGE))?.check()?;
        }
        let map = display.get_keyboard_mapping(first, last - first + 1)?.reply()?;
        let width = usize::from(map.keysyms_per_keycode);
        let keys = map.keysyms.chunks(width).zip(first..=last).filter(|(symbols, _)| symbols.iter().all(|symbol| *symbol == 0));
        let free = [false, true].into_iter().flat_map(|shift| keys.clone().map(move |(_, key)| Free { key, shift, symbol: 0, used: None }));
        let free = free.collect();
        Ok(Front { display, root, window, grabbed: false, guards: vec![], capitals: false, state: 0, first, map: map.keysyms, width, free })
    }

    /// One of these keys can go down between the look at the keys and the letter. This asks the system for them: from
    /// the very press on, letters come to this app, and not as a command to the one in front.
    fn guard(&mut self) -> Result<(), Box<dyn Error>> {
        let keys = self.display.get_modifier_mapping()?.reply()?;
        let rows: Vec<_> = keys.keycodes.chunks(usize::from(keys.keycodes_per_modifier()).max(1)).collect();
        self.guards = [2, 3, 6].iter().flat_map(|row| rows.get(*row).copied().unwrap_or_default()).copied().filter(|key| *key != 0).collect();
        for key in &self.guards {
            // Another program may have one of them already. Then letters come to that one.
            let _ = self.display.grab_key(false, self.root, ModMask::ANY, *key, GrabMode::ASYNC, GrabMode::ASYNC)?.check();
        }
        Ok(())
    }

    /// What came since the last time. Whether this app got the letter that it typed with this key.
    fn events(&mut self, letter: u8) -> Result<bool, Box<dyn Error>> {
        let mut caught = false;
        while let Some(event) = self.display.poll_for_event()? {
            match event {
                Event::FocusOut(event) if [NotifyMode::GRAB, NotifyMode::WHILE_GRABBED].contains(&event.mode) => self.grabbed = true,
                Event::FocusIn(event) if [NotifyMode::UNGRAB, NotifyMode::NORMAL].contains(&event.mode) => self.grabbed = false,
                // From here on `now` sees that it is down, and what the person does with it goes its usual way.
                Event::KeyPress(event) if self.guards.contains(&event.detail) => {
                    self.display.ungrab_keyboard(CURRENT_TIME)?;
                    self.display.flush()?;
                    self.state |= u16::from(KeyButMask::CONTROL); // this can be newer than what `now` was told
                }
                Event::KeyPress(event) => caught |= event.detail == letter,
                _ => {}
            }
        }
        Ok(caught)
    }

    fn key(&self, symbol: u32) -> Result<u8, Box<dyn Error>> {
        let at = self.map.iter().position(|one| *one == symbol).ok_or("no such key")?;
        Ok(self.first + (at / self.width) as u8)
    }

    fn send(&self, kind: u8, key: u8) -> Result<(), Box<dyn Error>> {
        self.display.xtest_fake_input(kind, key, 0, self.root, 0, 0, 0)?;
        Ok(())
    }

    fn press(&self, key: u8) -> Result<(), Box<dyn Error>> {
        self.send(KEY_PRESS_EVENT, key)?;
        self.send(KEY_RELEASE_EVENT, key)?;
        self.display.sync()?;
        Ok(())
    }

    /// Whether it reached the window.
    fn letter(&mut self, letter: char) -> Result<bool, Box<dyn Error>> {
        let symbol = match letter as u32 {
            code @ (0x20..=0x7e | 0xa0..=0xff) => code,
            code => 0x0100_0000 | code,
        };
        let group = usize::from(self.state >> 13 & 3);
        // The map has the first two layouts at these places. With the third or fourth active, all letters get a free key.
        let keys = if group < 2 { self.map.len() / self.width } else { 0 };
        let layout = |shift: usize| (0..keys).find(|key| self.map.get(key * self.width + 2 * group + shift) == Some(&symbol));
        let (key, shift) = match (layout(0), layout(1)) {
            (Some(key), _) => (self.first + key as u8, false),
            (None, Some(key)) => (self.first + key as u8, true),
            (None, None) => self.lend(symbol)?,
        };
        if shift {
            let held = self.key(SHIFT)?;
            self.send(KEY_PRESS_EVENT, held)?;
            self.press(key)?;
            self.send(KEY_RELEASE_EVENT, held)?;
        } else {
            self.press(key)?;
        }
        self.display.sync()?;
        let caught = self.events(key)?;
        std::thread::sleep(PAUSE);
        Ok(!caught)
    }

    /// The key for a letter that the layout does not have. If none is free, it is the one that rested longest.
    fn lend(&mut self, symbol: u32) -> Result<(u8, bool), Box<dyn Error>> {
        let at = match self.free.iter().position(|free| free.symbol == symbol) {
            Some(at) => at,
            None => {
                let at = (0..self.free.len()).min_by_key(|at| self.free[*at].used).ok_or("no free key")?;
                if let Some(used) = self.free[at].used {
                    std::thread::sleep(REST.saturating_sub(used.elapsed()));
                }
                self.free[at].symbol = symbol;
                self.mean(self.free[at].key)?;
                at
            }
        };
        self.free[at].used = Some(Instant::now());
        Ok((self.free[at].key, self.free[at].shift))
    }

    /// Tells the system the two letters of a key.
    fn mean(&self, key: u8) -> Result<(), Box<dyn Error>> {
        let mut symbols = [0; 2];
        for free in self.free.iter().filter(|free| free.key == key) {
            symbols[usize::from(free.shift)] = free.symbol;
        }
        if symbols[1] == 0 {
            symbols[1] = symbols[0]; // a capital letter alone would mean the small one
        }
        self.display.change_keyboard_mapping(1, key, 2, &symbols)?;
        self.display.sync()?;
        Ok(())
    }
}

impl Keyboard for Front {
    const STEP: usize = 1;

    fn now(&mut self) -> Result<Now, Box<dyn Error>> {
        if self.guards.is_empty() {
            self.guard()?;
        }
        let (keys, front) = (self.display.query_pointer(self.root)?, self.display.get_input_focus()?);
        let front = front.reply()?.focus;
        self.state = keys.reply()?.mask.into();
        self.events(0)?;
        let held = KeyButMask::CONTROL | KeyButMask::SHIFT | KeyButMask::MOD1 | KeyButMask::MOD4;
        Ok(match () {
            _ if self.state & u16::from(held) != 0 => Now::Held,
            _ if front != self.window => Now::Away,
            _ if self.grabbed => Now::Held,
            _ => Now::Free,
        })
    }

    fn write(&mut self, part: &str) -> Result<bool, Box<dyn Error>> {
        if self.state & u16::from(KeyButMask::LOCK) != 0 {
            self.press(self.key(CAPS_LOCK)?)?;
            self.state &= !u16::from(KeyButMask::LOCK);
            self.capitals = true;
        }
        part.chars().next().map_or(Ok(true), |letter| self.letter(letter))
    }
}

impl Drop for Front {
    /// The free keys mean nothing again, once the apps have looked them up.
    fn drop(&mut self) {
        if self.capitals {
            let _ = self.key(CAPS_LOCK).and_then(|key| self.press(key));
        }
        if self.free.iter().all(|free| free.used.is_none()) {
            return;
        }
        std::thread::sleep(REST);
        for free in &mut self.free {
            free.symbol = 0;
        }
        for free in self.free.iter().filter(|free| free.used.is_some() && !free.shift) {
            let _ = self.mean(free.key);
        }
    }
}

/// These need an X server: xvfb-run cargo test -- --include-ignored
#[cfg(test)]
mod tests {
    use super::*;
    use crate::dictation::{type_text, Typed};
    use x11rb::protocol::xproto::{CreateWindowAux, InputFocus, WindowClass};
    use x11rb::COPY_DEPTH_FROM_PARENT;

    const CTRL: u32 = 0xffe3;

    /// A desktop with two windows, and something that happens right before the given letter: before the look at the keys
    /// and the window, or when it is `late`, after it.
    struct Desk<F> {
        front: Front,
        other: Front,
        windows: [u32; 2],
        letter: usize,
        late: bool,
        happens: Option<F>,
    }

    impl<F: FnOnce(&Front, [u32; 2])> Desk<F> {
        fn new(letter: usize, late: bool, happens: F) -> Self {
            let other = Front::here().unwrap();
            let windows = [0, 1].map(|at| {
                let window = other.display.generate_id().unwrap();
                let wants = CreateWindowAux::new().event_mask(EventMask::KEY_PRESS | EventMask::EXPOSURE);
                let make = other.display.create_window(COPY_DEPTH_FROM_PARENT, window, other.root, at * 200, 0, 100, 100, 0, WindowClass::INPUT_OUTPUT, 0, &wants);
                make.unwrap().check().unwrap();
                other.display.map_window(window).unwrap().check().unwrap();
                window
            });
            while !matches!(other.display.wait_for_event().unwrap(), Event::Expose(_)) {}
            focus(&other, windows[0]);
            Desk { front: Front::here().unwrap(), other, windows, letter, late, happens: Some(happens) }
        }

        /// The letters that each window got, with a `^` before one that came with Ctrl.
        fn got(&self) -> [String; 2] {
            self.other.display.sync().unwrap();
            let mut got = [String::new(), String::new()];
            while let Some(event) = self.other.display.poll_for_event().unwrap() {
                let Event::KeyPress(event) = event else { continue };
                let symbol = self.other.map[usize::from(event.detail - self.other.first) * self.other.width];
                let Some(letter) = char::from_u32(symbol).filter(char::is_ascii) else { continue };
                let at = self.windows.iter().position(|window| *window == event.event).unwrap();
                got[at].extend((event.state & KeyButMask::CONTROL != KeyButMask::default()).then_some('^'));
                got[at].push(letter);
            }
            got
        }
    }

    impl<F: FnOnce(&Front, [u32; 2])> Keyboard for Desk<F> {
        const STEP: usize = 1;
        fn now(&mut self) -> Result<Now, Box<dyn Error>> {
            if self.letter == 0 && !self.late {
                self.happens.take().into_iter().for_each(|happens| happens(&self.other, self.windows));
            }
            self.front.now()
        }
        fn write(&mut self, part: &str) -> Result<bool, Box<dyn Error>> {
            if self.letter == 0 {
                self.happens.take().into_iter().for_each(|happens| happens(&self.other, self.windows));
            }
            self.letter = self.letter.saturating_sub(1);
            self.front.write(part)
        }
    }

    fn focus(front: &Front, window: u32) {
        front.display.set_input_focus(InputFocus::PARENT, window, CURRENT_TIME).unwrap().check().unwrap();
    }

    #[test]
    #[ignore = "needs an X server"]
    fn letters_wait_for_keys_and_go_only_to_their_own_window() {
        std::mem::forget(Front::here()); // Xvfb begins anew when nobody is connected
        // Ctrl goes down in the middle, and up later.
        for late in [false, true] {
            let mut desk = Desk::new(4, late, |other: &Front, _| {
                other.send(KEY_PRESS_EVENT, other.key(CTRL).unwrap()).unwrap();
                other.display.sync().unwrap();
            });
            let mut held = 0;
            let typed = type_text(&mut desk, "touch file", |now| {
                held += usize::from(now == Now::Held);
                if held == 20 {
                    let up = Front::here().unwrap();
                    up.send(KEY_RELEASE_EVENT, up.key(CTRL).unwrap()).unwrap();
                    up.display.sync().unwrap();
                }
                true
            });
            assert_eq!((typed.unwrap(), desk.got()), (Typed::All, ["touch file".into(), String::new()]), "late: {late}");
            assert!(held >= 20);
        }

        // Ctrl goes down after the question which keys are down, and before the messages are read.
        let mut desk = Desk::new(usize::MAX, false, |_: &Front, _| {});
        assert_eq!(desk.now().unwrap(), Now::Free);
        desk.other.send(KEY_PRESS_EVENT, desk.other.key(CTRL).unwrap()).unwrap();
        desk.other.display.sync().unwrap();
        desk.front.events(0).unwrap();
        assert_ne!(desk.front.state & u16::from(KeyButMask::CONTROL), 0);
        desk.other.send(KEY_RELEASE_EVENT, desk.other.key(CTRL).unwrap()).unwrap();
        desk.other.display.sync().unwrap();

        // Another window comes to the front.
        let mut desk = Desk::new(6, false, |other: &Front, windows: [u32; 2]| focus(other, windows[1]));
        let typed = type_text(&mut desk, "secret words", |_| true);
        assert_eq!((typed.unwrap(), desk.got()), (Typed::UpTo(6), ["secret".into(), String::new()]));

        // A screen lock takes the keyboard for itself. It gets nothing.
        let mut desk = Desk::new(3, false, |other: &Front, windows: [u32; 2]| {
            other.display.grab_keyboard(true, windows[1], CURRENT_TIME, GrabMode::ASYNC, GrabMode::ASYNC).unwrap().reply().unwrap();
        });
        let mut locked = 0;
        let typed = type_text(&mut desk, "good night", |now| {
            locked += usize::from(now == Now::Held);
            locked < 20
        });
        assert_eq!((typed.unwrap(), desk.got()), (Typed::Cancelled, ["goo".into(), String::new()]));
    }
}
