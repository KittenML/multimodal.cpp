//! The keyboard on X11: which keys are held, and typing text into the app in front.
//!
//! A letter of the active layout is typed with its own key. Any other gets a key that has no meaning, for a while. This
//! is done here because the enigo library looks only at the first layout: with a second one active it types nonsense.

use std::error::Error;
use std::time::{Duration, Instant};

use x11rb::connection::Connection;
use x11rb::protocol::xproto::{ConnectionExt as _, KeyButMask, KEY_PRESS_EVENT, KEY_RELEASE_EVENT};
use x11rb::protocol::xtest::ConnectionExt as _;
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as _;

/// An app looks up what a key means when it gets to it. So a key keeps its letter for this long after it was pressed,
/// for apps that are behind.
pub const REST: Duration = Duration::from_millis(100);
/// Between two letters.
const PAUSE: Duration = Duration::from_millis(2);
const SHIFT: u32 = 0xffe1;
const CAPS_LOCK: u32 = 0xffe5;

/// Whether Ctrl, Shift, Alt or the Windows key is down.
pub fn held() -> bool {
    let keys = KeyButMask::CONTROL | KeyButMask::SHIFT | KeyButMask::MOD1 | KeyButMask::MOD4;
    Keyboard::open().is_ok_and(|keyboard| keyboard.state().is_ok_and(|state| state & u16::from(keys) != 0))
}

/// Long text takes some seconds: `cancelled` is asked on the way.
pub fn type_text(text: &str, cancelled: impl Fn() -> bool) -> Result<(), Box<dyn Error>> {
    let mut keyboard = Keyboard::open()?;
    let state = keyboard.state()?;
    let capitals = state & u16::from(KeyButMask::LOCK) != 0;
    if capitals {
        keyboard.press(keyboard.key(CAPS_LOCK)?)?;
    }
    let group = usize::from(state >> 13 & 3);
    let letters = text.chars().filter(|letter| !letter.is_control()).take_while(|_| !cancelled());
    let typed = letters.map(|letter| keyboard.write(letter, group)).find(|written| written.is_err()).unwrap_or(Ok(()));
    if capitals {
        keyboard.press(keyboard.key(CAPS_LOCK)?)?;
    }
    typed
}

struct Keyboard {
    display: RustConnection,
    root: u32,
    first: u8,
    /// What the keys mean: `width` symbols for each, two for each layout, without and with Shift.
    map: Vec<u32>,
    width: usize,
    /// The places on keys without a meaning.
    places: Vec<Place>,
}

struct Place {
    key: u8,
    shift: bool,
    symbol: u32,
    used: Option<Instant>,
}

impl Keyboard {
    fn open() -> Result<Self, Box<dyn Error>> {
        let (display, screen) = x11rb::connect(None)?;
        let setup = display.setup();
        let (root, first, last) = (setup.roots[screen].root, setup.min_keycode, setup.max_keycode);
        let map = display.get_keyboard_mapping(first, last - first + 1)?.reply()?;
        let width = usize::from(map.keysyms_per_keycode);
        let free = map.keysyms.chunks(width).zip(first..=last).filter(|(symbols, _)| symbols.iter().all(|symbol| *symbol == 0));
        let places = [false, true].into_iter().flat_map(|shift| free.clone().map(move |(_, key)| Place { key, shift, symbol: 0, used: None }));
        let places = places.collect();
        Ok(Keyboard { display, root, first, map: map.keysyms, width, places })
    }

    /// The keys that are held or locked, and in bits 13 and 14 the active layout.
    fn state(&self) -> Result<u16, Box<dyn Error>> {
        Ok(self.display.query_pointer(self.root)?.reply()?.mask.into())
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

    fn write(&mut self, letter: char, group: usize) -> Result<(), Box<dyn Error>> {
        let symbol = match letter as u32 {
            code @ (0x20..=0x7e | 0xa0..=0xff) => code,
            code => 0x0100_0000 | code,
        };
        // The map has the first two layouts at these places. With the third or fourth active, all letters get a free key.
        let keys = if group < 2 { self.map.len() / self.width } else { 0 };
        let layout = |shift: usize| (0..keys).find(|key| self.map.get(key * self.width + 2 * group + shift) == Some(&symbol));
        let (key, shift) = match (layout(0), layout(1)) {
            (Some(key), _) => (self.first + key as u8, false),
            (None, Some(key)) => (self.first + key as u8, true),
            (None, None) => self.place(symbol)?,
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
        std::thread::sleep(PAUSE);
        Ok(())
    }

    /// The place of a letter that the layout does not have. If there is none, it takes the one that rested longest.
    fn place(&mut self, symbol: u32) -> Result<(u8, bool), Box<dyn Error>> {
        let at = match self.places.iter().position(|place| place.symbol == symbol) {
            Some(at) => at,
            None => {
                let at = (0..self.places.len()).min_by_key(|at| self.places[*at].used).ok_or("no free key")?;
                if let Some(used) = self.places[at].used {
                    std::thread::sleep(REST.saturating_sub(used.elapsed()));
                }
                self.places[at].symbol = symbol;
                self.mean(self.places[at].key)?;
                at
            }
        };
        self.places[at].used = Some(Instant::now());
        Ok((self.places[at].key, self.places[at].shift))
    }

    /// Tells the system the two letters of a key.
    fn mean(&self, key: u8) -> Result<(), Box<dyn Error>> {
        let mut symbols = [0; 2];
        for place in self.places.iter().filter(|place| place.key == key) {
            symbols[usize::from(place.shift)] = place.symbol;
        }
        if symbols[1] == 0 {
            symbols[1] = symbols[0]; // a capital letter alone would mean the small one
        }
        self.display.change_keyboard_mapping(1, key, 2, &symbols)?;
        self.display.sync()?;
        Ok(())
    }
}

impl Drop for Keyboard {
    /// The free keys mean nothing again, once the apps have looked them up.
    fn drop(&mut self) {
        if self.places.iter().all(|place| place.used.is_none()) {
            return;
        }
        std::thread::sleep(REST);
        for place in &mut self.places {
            place.symbol = 0;
        }
        for place in self.places.iter().filter(|place| place.used.is_some() && !place.shift) {
            let _ = self.mean(place.key);
        }
    }
}
