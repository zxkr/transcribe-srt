//! Platform shims that safe crates do not expose.

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::{
    find_tray_icon_key, foreground_window, is_own_process_window, pump_messages,
    read_tray_promoted, remove_window_chrome, restore_window_chrome, set_tray_promoted,
    set_window_cloaked, show_message,
};

#[cfg(not(windows))]
mod other;
#[cfg(not(windows))]
pub use other::{
    find_tray_icon_key, foreground_window, is_own_process_window, pump_messages,
    read_tray_promoted, remove_window_chrome, restore_window_chrome, set_tray_promoted,
    set_window_cloaked, show_message,
};
