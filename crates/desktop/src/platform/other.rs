//! Non-Windows stubs. The desktop app is Windows-first; tray and global
//! hotkey integration on other platforms needs their main-thread event loops.

pub fn pump_messages() {}

pub fn foreground_window() -> isize {
    0
}

pub fn is_own_process_window(_handle: isize) -> bool {
    false
}

pub fn remove_window_chrome(_title: &str) {}

pub fn restore_window_chrome(_title: &str) {}

pub fn set_window_cloaked(_title: &str, _cloaked: bool) {}

pub fn find_tray_icon_key() -> Option<String> {
    None
}

pub fn read_tray_promoted(_key: &str) -> Option<u32> {
    None
}

pub fn set_tray_promoted(_key: &str, _value: Option<u32>) -> bool {
    false
}

pub fn show_message(title: &str, text: &str) {
    eprintln!("{title}: {text}");
}
