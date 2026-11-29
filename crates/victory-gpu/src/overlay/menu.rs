//! The F1 settings menu: keys, the lines picked, the settings file and the
//! restart. Ported from VIctory-NVIDIA `crates/victory-gpu/src/host/menu.rs`
//! (GPL-3), changed: it is drawn by the overlay's second layer (`panel::
//! compose_menu`), not by a copy onto the back buffer, and it is read by the
//! overlay's own thread, not by the present.
//!
//! F1 opens and closes it while one of our windows has the focus; Up and Down
//! pick a line, Left and Right (or Enter) change the value, Esc closes. While
//! it is shown the title sees no keyboard (`crate::SETTINGS_MENU_OPEN`, read
//! by victory-hle's gameinput), but only once a present has really drawn it
//! (`MENU_SEEN`), and for as long as a watched key is held after it closes.
//!
//! A change is saved at once, as the value itself (never "the default"), to
//! the file `VICTORY_MENU_FILE` names (`scripts/play.ps1` sets it and applies it at
//! every start). Only the settings touched in this run are written. "Guardar y
//! reiniciar" asks twice, writes the console in `VICTORY_MENU_RESTART` for the
//! launcher and closes the game as its X does.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_DOWN, VK_ESCAPE, VK_F1, VK_LEFT, VK_RETURN, VK_RIGHT, VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, GetWindowThreadProcessId, PostMessageW, SC_CLOSE, WM_SYSCOMMAND,
};

use super::panel::{self, MenuRow, MenuView};

/// The menu is open (what the overlay draws and the keys act on).
static OPEN: AtomicBool = AtomicBool::new(false);
/// A present has drawn the menu since it opened (set by `Panel::prepare`).
pub(super) static MENU_SEEN: AtomicBool = AtomicBool::new(false);
/// The image of this opening is published: until then the layer is not drawn
/// (it would show the last opening's).
static READY: AtomicBool = AtomicBool::new(false);

/// Whether the menu's layer has its image of this opening.
pub(super) fn ready() -> bool {
    READY.load(Ordering::Relaxed)
}

/// Whether the menu is open: the overlay draws its layer then.
pub(super) fn open() -> bool {
    OPEN.load(Ordering::Relaxed)
}

/// Frees the keyboard when the overlay's thread ends, however it ends.
pub(super) struct Unblock;

impl Drop for Unblock {
    fn drop(&mut self) {
        OPEN.store(false, Ordering::Relaxed);
        crate::SETTINGS_MENU_OPEN.store(false, Ordering::Relaxed);
    }
}

/// A setting: the variable, its name, the values it takes (`""`: not set) and
/// whether a change applies at once.
struct Item {
    var: &'static str,
    label: &'static str,
    values: &'static [(&'static str, &'static str)],
    live: bool,
}

const CONSOLE: &str = "VICTORY_MENU_CONSOLE";

#[rustfmt::skip]
const ITEMS: &[Item] = &[
    Item { var: "VICTORY_BVH_BUILDER", label: "Trazado de rayos", values: &[("1", "Encendido"), ("0", "Apagado")], live: false },
    Item { var: "VICTORY_OUTPUT", label: "Resolución de salida", values: &[("", "Nativa (el juego)"), ("2560x1440", "1440p"), ("1920x1080", "1080p")], live: false },
    Item { var: CONSOLE, label: "Consola", values: &[("series-x", "Series X"), ("series-s", "Series S")], live: false },
    Item { var: "VICTORY_FSR_4K", label: "FSR 4 a 4K", values: &[("", "Apagado"), ("quality", "Calidad"), ("balanced", "Equilibrado"), ("performance", "Rendimiento")], live: false },
    Item { var: "VICTORY_FSR_FRAMEGEN", label: "Generación de cuadros", values: &[("", "Apagada"), ("1", "x2 (necesita FSR 4)")], live: false },
    Item { var: "VICTORY_OVERLAY_SHOW", label: "Panel", values: &[("1", "Visible"), ("0", "Oculto")], live: true },
    Item { var: "VICTORY_OVERLAY_DETAIL", label: "Detalle del panel", values: &[("full", "Completo"), ("basic", "Básico")], live: true },
    Item { var: "VICTORY_OVERLAY", label: "Esquina del panel", values: &[("tl", "Arriba izq."), ("tr", "Arriba der."), ("bl", "Abajo izq."), ("br", "Abajo der.")], live: true },
];
/// The line after the settings.
const RESTART: &str = "Guardar y reiniciar";
const ASK: &str = "Enter otra vez: el juego se cierra y vuelve a abrir";
const NO_FILE: &str = "Sin archivo de ajustes: lanza con scripts/play.ps1";
const NO_LAUNCHER: &str = "Guardado. Cierra y vuelve a lanzar";
const HEADER: &str = "# Guardado por el menú F1; se aplica al lanzar con scripts/play.ps1 (-SinMenu lo ignora).\r\n";
/// Seconds the window gets to close before the process is ended.
const CLOSE_GRACE: Duration = Duration::from_secs(20);

const WATCHED: [u16; 7] = [VK_F1, VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_RETURN, VK_ESCAPE];

/// The value the exe has now for `var`: what an item shows until it is changed.
fn current(var: &str) -> String {
    match var {
        CONSOLE => match crate::console::current() {
            crate::console::Console::SeriesS => "series-s",
            crate::console::Console::SeriesX => "series-x",
        }
        .to_owned(),
        "VICTORY_OVERLAY" => super::Corner::from_code(super::CORNER.load(Ordering::Relaxed)).name().to_owned(),
        "VICTORY_OVERLAY_SHOW" => (if super::SHOWN.load(Ordering::Relaxed) { "1" } else { "0" }).to_owned(),
        "VICTORY_OVERLAY_DETAIL" => (if super::BASIC.load(Ordering::Relaxed) { "basic" } else { "full" }).to_owned(),
        _ => {
            let set = std::env::var(var).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty());
            match (var, set) {
                (_, Some(v)) => v,
                ("VICTORY_BVH_BUILDER", None) => "0".to_owned(),
                _ => String::new(),
            }
        }
    }
}

fn index_of(item: &Item, value: &str) -> Option<usize> {
    item.values.iter().position(|(v, _)| *v == value)
}

/// What the menu shows for `value`: its label, an unknown value as itself.
fn shown_value(item: &Item, value: &str) -> String {
    match index_of(item, value) {
        Some(i) => item.values[i].1.to_owned(),
        None if value.is_empty() => "-".to_owned(),
        None => value.to_owned(),
    }
}

/// A setting that applies at once: the overlay's own switches. No `set_var`.
fn apply_live(var: &str, value: &str) {
    match var {
        "VICTORY_OVERLAY_SHOW" => super::SHOWN.store(value != "0", Ordering::Relaxed),
        "VICTORY_OVERLAY_DETAIL" => super::BASIC.store(value == "basic", Ordering::Relaxed),
        "VICTORY_OVERLAY" => super::CORNER.store(super::parse_corner(Some(value)).code(), Ordering::Relaxed),
        _ => {}
    }
}

/// The file's new text: the `VICTORY_X=value` lines of `old` that `changes`
/// does not name (anything else is dropped), then each change with its value
/// unless that is `""` (the line goes: not set).
fn settings_text(old: &str, changes: &[(&str, &str)]) -> String {
    let mut text = HEADER.to_owned();
    for line in old.lines() {
        let Some((key, value)) = line.split_once('=') else { continue };
        let (key, value) = (key.trim(), value.trim());
        let named = key
            .strip_prefix("VICTORY_")
            .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'));
        if named && !changes.iter().any(|(k, _)| *k == key) {
            text.push_str(&format!("{key}={value}\r\n"));
        }
    }
    for (key, value) in changes {
        if !value.is_empty() {
            text.push_str(&format!("{key}={value}\r\n"));
        }
    }
    text
}

fn path_from(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// Which watched keys are down: none unless one of our windows has the focus.
fn read_keys() -> [bool; 7] {
    let mut down = [false; 7];
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    if process != std::process::id() {
        return down;
    }
    for (d, &vk) in down.iter_mut().zip(&WATCHED) {
        // SAFETY: a plain query.
        *d = unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
    }
    down
}

/// Ends this process at once (the exit of the DLLs' unloading can hang).
fn terminate() -> ! {
    // SAFETY: this process, with nothing of its own left to save.
    unsafe {
        TerminateProcess(GetCurrentProcess(), 0);
    }
    std::process::exit(0)
}

/// Closes the game the way its X does, and ends it if it has not gone in 20 s.
/// `false`: the window did not take the request and nothing was ended.
fn close_game() -> bool {
    let bits = super::WINDOW.load(Ordering::Relaxed);
    if bits == 0 {
        // No window to ask: keep the pipeline cache and go.
        crate::pipeline::save_pipeline_cache();
        terminate();
    }
    // SAFETY: a window handle of the presenter; a dead one only makes it fail.
    let posted = unsafe { PostMessageW(bits as *mut _, WM_SYSCOMMAND, SC_CLOSE as usize, 0) };
    if posted == 0 {
        return false;
    }
    let backup = std::thread::Builder::new().name("victory-menu-close".into()).spawn(|| {
        std::thread::sleep(CLOSE_GRACE);
        terminate();
    });
    if backup.is_err() {
        tracing::warn!("no backup thread to end the game if its window does not close");
    }
    true
}

/// The menu: owned by the overlay's thread.
pub(super) struct Menu {
    /// The values chosen, by item (as at start until changed).
    values: Vec<String>,
    /// The values at start (`current`).
    started: Vec<String>,
    /// Items changed in this run: the ones written to the file.
    touched: Vec<bool>,
    /// The line picked: an item, or `ITEMS.len()` for the restart.
    at: usize,
    note: String,
    open: bool,
    /// The first Enter on the restart was given.
    asked: bool,
    /// The restart was decided and the game is closing: no key counts.
    closing: bool,
    /// Closed, but a watched key is still down: the title must not see it.
    swallow: bool,
    /// An image of this opening was published.
    has_image: bool,
    /// Something shown changed.
    dirty: bool,
    /// The scale of the last view (0: none).
    scale_q: u32,
    was: [bool; 7],
    file: Option<PathBuf>,
    mark: Option<PathBuf>,
}

impl Menu {
    pub(super) fn new() -> Menu {
        Menu::with(ITEMS.iter().map(|i| current(i.var)).collect(), path_from("VICTORY_MENU_FILE"), path_from("VICTORY_MENU_RESTART"))
    }

    fn with(values: Vec<String>, file: Option<PathBuf>, mark: Option<PathBuf>) -> Menu {
        Menu {
            started: values.clone(),
            touched: vec![false; values.len()],
            values,
            at: 0,
            note: String::new(),
            open: false,
            asked: false,
            closing: false,
            swallow: false,
            has_image: false,
            dirty: false,
            scale_q: 0,
            was: [false; 7],
            file,
            mark,
        }
    }

    /// One lap of the overlay's thread: the keys now and, if the menu is open
    /// and what it shows changed, the view to draw. `height`: the presented
    /// frame's (0: none yet).
    pub(super) fn tick(&mut self, height: u32) -> Option<MenuView> {
        self.step(read_keys(), height)
    }

    /// `tick` with the keys given.
    fn step(&mut self, down: [bool; 7], height: u32) -> Option<MenuView> {
        for (i, &vk) in WATCHED.iter().enumerate() {
            if down[i] && !self.was[i] {
                self.press(vk, height);
            }
        }
        self.was = down;
        // A key held through the close, let go (or the focus gone): free again.
        if self.swallow && !down.contains(&true) {
            self.swallow = false;
        }
        let scale_q = (panel::scale_for(height) * 4.0).round() as u32;
        if self.open && self.scale_q != scale_q {
            self.dirty = true;
        }
        if !std::mem::take(&mut self.dirty) || !self.open {
            return None;
        }
        self.scale_q = scale_q;
        Some(self.view(scale_q))
    }

    /// The thread published the image of a lap (`published`): the title's
    /// keyboard is held while the menu is open and a present drew it, and
    /// while a key of the close is still down.
    pub(super) fn settle(&mut self, published: bool) {
        if published && self.open {
            self.has_image = true;
            READY.store(true, Ordering::Relaxed);
        }
        let held = (self.open && self.has_image && MENU_SEEN.load(Ordering::Relaxed)) || self.swallow;
        crate::SETTINGS_MENU_OPEN.store(held, Ordering::Relaxed);
    }

    fn press(&mut self, vk: u16, height: u32) {
        if self.closing {
            return;
        }
        if vk == VK_F1 {
            if self.open {
                self.close();
            } else if height != 0 {
                self.open_menu();
            }
            return;
        }
        if !self.open {
            return;
        }
        if vk == VK_ESCAPE {
            self.close();
            return;
        }
        // Open but not drawn: the title gets these keys too, so they change nothing.
        if !MENU_SEEN.load(Ordering::Relaxed) {
            return;
        }
        let confirmed = std::mem::take(&mut self.asked);
        if confirmed {
            self.note.clear();
        }
        let rows = ITEMS.len() + 1;
        match vk {
            VK_UP => self.at = (self.at + rows - 1) % rows,
            VK_DOWN => self.at = (self.at + 1) % rows,
            VK_LEFT if self.at < ITEMS.len() => self.change(self.at, -1),
            VK_RIGHT | VK_RETURN if self.at < ITEMS.len() => self.change(self.at, 1),
            VK_RETURN => {
                if self.restart(confirmed) && !close_game() {
                    self.closing = false;
                    "No se pudo cerrar: ciérralo con la X".clone_into(&mut self.note);
                }
            }
            _ => {}
        }
        self.dirty = true;
    }

    fn open_menu(&mut self) {
        self.open = true;
        self.has_image = false;
        self.asked = false;
        self.note.clear();
        self.dirty = true;
        MENU_SEEN.store(false, Ordering::Relaxed);
        READY.store(false, Ordering::Relaxed);
        OPEN.store(true, Ordering::Relaxed);
    }

    fn close(&mut self) {
        self.open = false;
        self.asked = false;
        self.note.clear();
        self.dirty = true;
        // Drawn: the keys of the close must not reach the title either.
        self.swallow = MENU_SEEN.load(Ordering::Relaxed);
        READY.store(false, Ordering::Relaxed);
        OPEN.store(false, Ordering::Relaxed);
    }

    /// Changes item `i` by `step` (+1 / -1) through its values and saves.
    fn change(&mut self, i: usize, step: isize) {
        let item = &ITEMS[i];
        let n = item.values.len() as isize;
        let now = index_of(item, &self.values[i]).map_or(-1, |x| x as isize);
        let next = if now < 0 { if step > 0 { 0 } else { n - 1 } } else { (now + step).rem_euclid(n) };
        self.values[i] = item.values[next as usize].0.to_owned();
        self.touched[i] = true;
        if item.live {
            apply_live(item.var, &self.values[i]);
        }
        self.note = match self.save() {
            Ok(()) if item.live => "Guardado. Ya aplicado".to_owned(),
            Ok(()) => "Guardado. Se aplica al reiniciar".to_owned(),
            Err(note) => note,
        };
    }

    /// Writes the settings touched in this run over the file's.
    fn save(&self) -> Result<(), String> {
        let Some(path) = &self.file else {
            return Err(NO_FILE.to_owned());
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => {
                tracing::warn!(error = %e, path = %path.display(), "settings menu: not read");
                return Err("No se pudo leer el archivo de ajustes".to_owned());
            }
        };
        let old = text.strip_prefix('\u{feff}').unwrap_or(&text);
        let changes: Vec<(&str, &str)> = ITEMS
            .iter()
            .zip(&self.values)
            .zip(&self.touched)
            .filter(|(_, t)| **t)
            .map(|((item, value), _)| (item.var, value.as_str()))
            .collect();
        // Written beside it and renamed over it (Windows replaces an existing target).
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        std::fs::write(&tmp, settings_text(old, &changes)).and_then(|()| std::fs::rename(&tmp, path)).map_err(|e| {
            tracing::warn!(error = %e, path = %path.display(), "settings menu: not saved");
            "No se pudo guardar el archivo de ajustes".to_owned()
        })
    }

    /// "Guardar y reiniciar": the first Enter asks, the second saves and
    /// leaves the console for the launcher. `true`: the game is to close now.
    fn restart(&mut self, confirmed: bool) -> bool {
        if !confirmed {
            self.asked = true;
            ASK.clone_into(&mut self.note);
            return false;
        }
        if let Err(note) = self.save() {
            self.note = note;
            return false;
        }
        let Some(mark) = &self.mark else {
            NO_LAUNCHER.clone_into(&mut self.note);
            return false;
        };
        let console = ITEMS.iter().position(|i| i.var == CONSOLE).map_or("", |i| self.values[i].as_str());
        if let Some(dir) = mark.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Err(e) = std::fs::write(mark, console) {
            tracing::warn!(error = %e, mark = %mark.display(), "settings menu: restart mark not written");
            "Guardado, pero no se pudo pedir el reinicio".clone_into(&mut self.note);
            return false;
        }
        tracing::info!(console, "settings menu: restart asked; the game closes");
        "Cerrando el juego...".clone_into(&mut self.note);
        self.closing = true;
        true
    }

    fn view(&self, scale_q: u32) -> MenuView {
        let mut rows: Vec<MenuRow> = ITEMS
            .iter()
            .enumerate()
            .map(|(i, item)| MenuRow {
                label: item.label,
                value: shown_value(item, &self.values[i]),
                picked: self.at == i,
                pending: !item.live && self.values[i] != self.started[i],
            })
            .collect();
        rows.push(MenuRow { label: RESTART, value: String::new(), picked: self.at == ITEMS.len(), pending: false });
        MenuView { rows, note: self.note.clone(), scale_q }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay::panel::{GdiText, MENU_PAD, MENU_W, TextSource, Weight};
    use std::sync::{Mutex, MutexGuard};

    /// The tests share the statics: one at a time, put back at the end.
    static LOCK: Mutex<()> = Mutex::new(());

    struct Restore {
        _guard: MutexGuard<'static, ()>,
        shown: bool,
        corner: u8,
        basic: bool,
    }

    fn restore() -> Restore {
        let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        Restore {
            _guard: guard,
            basic: crate::overlay::BASIC.load(Ordering::Relaxed),
            shown: crate::overlay::SHOWN.load(Ordering::Relaxed),
            corner: crate::overlay::CORNER.load(Ordering::Relaxed),
        }
    }

    impl Drop for Restore {
        fn drop(&mut self) {
            crate::overlay::SHOWN.store(self.shown, Ordering::Relaxed);
            crate::overlay::CORNER.store(self.corner, Ordering::Relaxed);
            crate::overlay::BASIC.store(self.basic, Ordering::Relaxed);
            OPEN.store(false, Ordering::Relaxed);
            MENU_SEEN.store(false, Ordering::Relaxed);
            crate::SETTINGS_MENU_OPEN.store(false, Ordering::Relaxed);
        }
    }

    fn menu() -> Menu {
        Menu::with(ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(), None, None)
    }

    fn only(vk: u16) -> [bool; 7] {
        WATCHED.map(|k| k == vk)
    }

    /// Presses and lets go of `vk`; the view the press gave.
    fn tap(m: &mut Menu, vk: u16) -> Option<MenuView> {
        let view = m.step(only(vk), 1080);
        m.step([false; 7], 1080);
        view
    }

    fn at(var: &str) -> usize {
        ITEMS.iter().position(|i| i.var == var).expect("in the menu")
    }

    #[test]
    fn values_cycle_both_ways() {
        let _r = restore();
        let mut m = menu();
        let n = ITEMS[0].values.len();
        for _ in 0..n {
            m.change(0, 1);
        }
        assert_eq!(m.values[0], ITEMS[0].values[0].0);
        m.change(0, -1);
        assert_eq!(m.values[0], ITEMS[0].values[n - 1].0);
        // A value that is not in the list goes to the first or the last.
        "raro".clone_into(&mut m.values[0]);
        m.change(0, 1);
        assert_eq!(m.values[0], ITEMS[0].values[0].0);
        "raro".clone_into(&mut m.values[0]);
        m.change(0, -1);
        assert_eq!(m.values[0], ITEMS[0].values[n - 1].0);
    }

    #[test]
    fn settings_text_merges() {
        let old = "# viejo\r\nVICTORY_A=1\r\nbasura\r\nVICTORY_B = 2\r\nvictory_c=3\r\nVICTORY_D=4\r\nVICTORY_=5\r\n";
        let text = settings_text(old, &[("VICTORY_B", "9"), ("VICTORY_D", ""), ("VICTORY_E", "0")]);
        assert_eq!(text, format!("{HEADER}VICTORY_A=1\r\nVICTORY_B=9\r\nVICTORY_E=0\r\n"));
        assert_eq!(settings_text("", &[]), HEADER);
    }

    #[test]
    fn f1_opens_esc_closes_and_holds_until_release() {
        let _r = restore();
        let mut m = menu();
        assert!(m.step(only(VK_F1), 1080).is_some());
        assert!(open());
        // Open, but no present has drawn it: the title keeps its keyboard.
        m.settle(true);
        assert!(!crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed));
        MENU_SEEN.store(true, Ordering::Relaxed);
        m.settle(false);
        assert!(crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed));
        assert!(m.step([false; 7], 1080).is_none());
        // Esc closes; its key is still down: held.
        assert!(m.step(only(VK_ESCAPE), 1080).is_none());
        assert!(!open());
        m.settle(false);
        assert!(crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed));
        m.step([false; 7], 1080);
        m.settle(false);
        assert!(!crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed));
        // Opening again starts unseen.
        tap(&mut m, VK_F1);
        assert!(!MENU_SEEN.load(Ordering::Relaxed));
        // Closed unseen: nothing to swallow.
        tap(&mut m, VK_F1);
        m.settle(false);
        assert!(!m.swallow && !crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed));
        // Focus lost with a key down (no key reads as down) also frees it.
        tap(&mut m, VK_F1);
        MENU_SEEN.store(true, Ordering::Relaxed);
        m.step(only(VK_ESCAPE), 1080);
        assert!(m.swallow);
        m.step([false; 7], 1080);
        assert!(!m.swallow);
    }

    #[test]
    fn f1_before_the_first_frame_does_nothing() {
        let _r = restore();
        let mut m = menu();
        assert!(m.step(only(VK_F1), 0).is_none());
        assert!(!open() && !m.open);
        m.step([false; 7], 0);
        // And with a frame it works, with the scale for its height.
        let view = tap(&mut m, VK_F1).expect("opened");
        assert_eq!(view.scale_q, 4);
        assert_eq!(view.rows.len(), ITEMS.len() + 1);
        assert!(view.rows[0].picked);
    }

    #[test]
    fn restart_asks_twice_and_does_nothing_without_launcher() {
        let _r = restore();
        let mut m = menu();
        tap(&mut m, VK_F1);
        // Open and drawn: the keys count.
        MENU_SEEN.store(true, Ordering::Relaxed);
        tap(&mut m, VK_UP);
        assert_eq!(m.at, ITEMS.len());
        assert!(!m.restart(false));
        assert_eq!(m.note, ASK);
        // Another key takes the question back.
        let view = tap(&mut m, VK_DOWN).expect("shown");
        assert!(view.note.is_empty());
        tap(&mut m, VK_UP);
        tap(&mut m, VK_RETURN);
        assert_eq!(m.note, ASK);
        // No file: it says so and stays.
        let view = m.step(only(VK_RETURN), 1080).expect("shown");
        assert_eq!(view.note, NO_FILE);
        // A file but no launcher mark: saved, not closed.
        let dir = tempfile::tempdir().unwrap();
        m.file = Some(dir.path().join("ajustes.txt"));
        m.asked = true;
        assert!(!m.restart(true));
        assert_eq!(m.note, NO_LAUNCHER);
        // With the mark: the console is written and the game is to close.
        m.mark = Some(dir.path().join("fotos").join("reiniciar.txt"));
        m.change(at(CONSOLE), 1);
        assert!(m.restart(true));
        assert_eq!(std::fs::read_to_string(dir.path().join("fotos").join("reiniciar.txt")).unwrap(), "series-s");
        let saved = std::fs::read_to_string(dir.path().join("ajustes.txt")).unwrap();
        assert!(saved.contains("VICTORY_MENU_CONSOLE=series-s"), "{saved}");
    }

    #[test]
    fn pending_only_for_restart_items() {
        let _r = restore();
        let mut m = menu();
        m.change(at(CONSOLE), 1);
        m.change(at("VICTORY_OVERLAY_SHOW"), 1);
        let view = m.view(4);
        for (row, item) in view.rows.iter().zip(ITEMS) {
            let expected = item.var == CONSOLE;
            assert_eq!(row.pending, expected, "{}", item.var);
        }
        assert!(!view.rows[ITEMS.len()].pending);
        // Back to the value it started with: no longer pending, still written.
        m.change(at(CONSOLE), 1);
        assert!(!m.view(4).rows[at(CONSOLE)].pending);
        assert!(m.touched[at(CONSOLE)]);
    }

    #[test]
    fn live_items_change_shown_and_corner() {
        let _r = restore();
        crate::overlay::SHOWN.store(true, Ordering::Relaxed);
        crate::overlay::CORNER.store(0, Ordering::Relaxed);
        let mut m = menu();
        m.change(at("VICTORY_OVERLAY_SHOW"), 1);
        assert_eq!(m.values[at("VICTORY_OVERLAY_SHOW")], "0");
        assert!(!crate::overlay::SHOWN.load(Ordering::Relaxed));
        m.change(at("VICTORY_OVERLAY"), 1);
        assert_eq!(m.values[at("VICTORY_OVERLAY")], "tr");
        assert_eq!(crate::overlay::CORNER.load(Ordering::Relaxed), crate::overlay::Corner::TopRight.code());
        assert_eq!(m.note, NO_FILE);
        // Not live: the overlay's switches stay.
        m.change(at(CONSOLE), 1);
        assert!(!crate::overlay::SHOWN.load(Ordering::Relaxed));
    }

    #[test]
    fn detail_item_follows_panel_and_switches_live() {
        let _r = restore();
        assert_eq!(at("VICTORY_OVERLAY_DETAIL"), at("VICTORY_OVERLAY_SHOW") + 1);
        assert_eq!(ITEMS[at("VICTORY_OVERLAY_DETAIL")].values[0].0, "full");
        crate::overlay::BASIC.store(false, Ordering::Relaxed);
        assert_eq!(current("VICTORY_OVERLAY_DETAIL"), "full");
        let mut m = menu();
        m.change(at("VICTORY_OVERLAY_DETAIL"), 1);
        assert_eq!(m.values[at("VICTORY_OVERLAY_DETAIL")], "basic");
        assert!(crate::overlay::BASIC.load(Ordering::Relaxed));
        assert_eq!(current("VICTORY_OVERLAY_DETAIL"), "basic");
        apply_live("VICTORY_OVERLAY_DETAIL", "full");
        assert!(!crate::overlay::BASIC.load(Ordering::Relaxed));
    }

    #[test]
    fn every_label_and_value_fits_with_gdi() {
        let mut gdi = GdiText::new().expect("GDI");
        let room = MENU_W - 2 * MENU_PAD;
        for item in ITEMS {
            let label = gdi.measure(Weight::Semibold, 13, item.label).0;
            for (_, value) in item.values {
                let shown = gdi.measure(Weight::Semibold, 13, &format!("\u{2039} {value} \u{203a}")).0;
                assert!(label + shown + 24 <= room, "{} / {value}: {} > {room}", item.label, label + shown + 24);
            }
        }
        assert!(gdi.measure(Weight::Semibold, 13, RESTART).0 <= room);
        for note in [ASK, NO_FILE, NO_LAUNCHER, "Guardado. Ya aplicado", "Guardado. Se aplica al reiniciar", "Guardado, pero no se pudo pedir el reinicio", "No se pudo guardar el archivo de ajustes", "No se pudo leer el archivo de ajustes", "No se pudo cerrar: ciérralo con la X"] {
            let w = gdi.measure(Weight::Semibold, 11, note).0;
            assert!(w <= room, "{note}: {w} > {room}");
        }
    }
}
