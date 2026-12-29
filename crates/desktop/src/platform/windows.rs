//! Narrow Win32 calls used by the tray, hotkey, and typing threads.

use std::ffi::c_void;
use std::mem::size_of;

use windows::Win32::Foundation::HWND;
use windows::Win32::Foundation::{ERROR_SUCCESS, WIN32_ERROR};
use windows::Win32::Graphics::Dwm::{
    DWMNCRP_DISABLED, DWMNCRP_USEWINDOWSTYLE, DWMWA_BORDER_COLOR, DWMWA_CLOAK, DWMWA_COLOR_DEFAULT,
    DWMWA_COLOR_NONE, DWMWA_NCRENDERING_POLICY, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_DEFAULT,
    DWMWCP_DONOTROUND, DwmSetWindowAttribute,
};
use windows::Win32::System::Registry::{
    HKEY, HKEY_CURRENT_USER, KEY_READ, KEY_SET_VALUE, REG_DWORD, REG_SAM_FLAGS, REG_SZ,
    REG_VALUE_TYPE, RegCloseKey, RegDeleteValueW, RegEnumKeyExW, RegOpenKeyExW, RegQueryValueExW,
    RegSetValueExW,
};
use windows::Win32::System::Threading::GetCurrentProcessId;
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, FindWindowW, GetForegroundWindow, GetWindowThreadProcessId,
    MB_ICONINFORMATION, MB_OK, MSG, MessageBoxW, PM_REMOVE, PeekMessageW, TranslateMessage,
};
use windows::core::{PCWSTR, PWSTR};

/// Pump messages for the current thread without blocking. Tray and global
/// hotkey windows on Windows deliver their events through this queue.
#[allow(unsafe_code)]
pub fn pump_messages() {
    // SAFETY: `MSG` is a plain out-parameter initialized by PeekMessageW.
    unsafe {
        let mut message = MSG::default();
        while PeekMessageW(&mut message, None, 0, 0, PM_REMOVE).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

/// Handle of the foreground window, or 0 when there is none.
#[allow(unsafe_code)]
pub fn foreground_window() -> isize {
    // SAFETY: GetForegroundWindow takes no pointers and may return null.
    unsafe { GetForegroundWindow().0 as isize }
}

#[allow(unsafe_code)]
pub fn is_own_process_window(handle: isize) -> bool {
    if handle == 0 {
        return false;
    }
    let hwnd = HWND(handle as *mut core::ffi::c_void);
    let mut process_id = 0u32;
    // SAFETY: `process_id` is a valid pointer for the duration of the call.
    unsafe {
        GetWindowThreadProcessId(hwnd, Some(&mut process_id));
        process_id == GetCurrentProcessId()
    }
}

/// Remove the Windows 11 frame, corner rounding, border colour and shadow
/// from an undecorated overlay window, so only the painted text remains.
#[allow(unsafe_code)]
pub fn remove_window_chrome(title: &str) {
    let wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call.
    let hwnd = unsafe { FindWindowW(None, PCWSTR(wide.as_ptr())) }.unwrap_or_default();
    if hwnd.0.is_null() {
        return;
    }
    let border: u32 = DWMWA_COLOR_NONE;
    let corner = DWMWCP_DONOTROUND;
    let rendering = DWMNCRP_DISABLED;
    // SAFETY: each pointer is valid for the documented attribute size.
    unsafe {
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR,
            &border as *const u32 as *const c_void,
            size_of::<u32>() as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            &corner as *const _ as *const c_void,
            size_of::<windows::Win32::Graphics::Dwm::DWM_WINDOW_CORNER_PREFERENCE>() as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_NCRENDERING_POLICY,
            &rendering as *const _ as *const c_void,
            size_of::<windows::Win32::Graphics::Dwm::DWMNCRENDERINGPOLICY>() as u32,
        );
    }
}

/// Restore the default Windows 11 frame, rounded corners and border colour
/// for a decorated window (used for the Settings window after startup).
#[allow(unsafe_code)]
pub fn restore_window_chrome(title: &str) {
    let wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call.
    let hwnd = unsafe { FindWindowW(None, PCWSTR(wide.as_ptr())) }.unwrap_or_default();
    if hwnd.0.is_null() {
        return;
    }
    let border: u32 = DWMWA_COLOR_DEFAULT;
    let corner = DWMWCP_DEFAULT;
    let rendering = DWMNCRP_USEWINDOWSTYLE;
    // SAFETY: each pointer is valid for the documented attribute size.
    unsafe {
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR,
            &border as *const u32 as *const c_void,
            size_of::<u32>() as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            &corner as *const _ as *const c_void,
            size_of::<windows::Win32::Graphics::Dwm::DWM_WINDOW_CORNER_PREFERENCE>() as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_NCRENDERING_POLICY,
            &rendering as *const _ as *const c_void,
            size_of::<windows::Win32::Graphics::Dwm::DWMNCRENDERINGPOLICY>() as u32,
        );
    }
}

/// Cloak or uncloak a top-level window through DWM, so a newly created
/// window can be painted and stripped of chrome before its first visible
/// composited frame.
#[allow(unsafe_code)]
pub fn set_window_cloaked(title: &str, cloaked: bool) {
    let wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call.
    let hwnd = unsafe { FindWindowW(None, PCWSTR(wide.as_ptr())) }.unwrap_or_default();
    if hwnd.0.is_null() {
        return;
    }
    let value: i32 = i32::from(cloaked);
    // SAFETY: `value` is a BOOL, as DWMWA_CLOAK expects.
    unsafe {
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_CLOAK,
            &value as *const i32 as *const c_void,
            size_of::<i32>() as u32,
        );
    }
}

const NOTIFY_ICON_SETTINGS: &str = "Control Panel\\NotifyIconSettings";

fn wide(value: &str) -> Vec<u16> {
    value.encode_utf16().chain(std::iter::once(0)).collect()
}

struct RegKey(HKEY);

impl Drop for RegKey {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: `self.0` was returned by a successful RegOpenKeyExW call.
        unsafe {
            let _ = RegCloseKey(self.0);
        }
    }
}

#[allow(unsafe_code)]
fn open_key(parent: HKEY, path: &str, access: REG_SAM_FLAGS) -> Option<RegKey> {
    let name = wide(path);
    let mut handle = HKEY::default();
    // SAFETY: `name` is NUL-terminated and `handle` is a valid out pointer.
    let result = unsafe { RegOpenKeyExW(parent, PCWSTR(name.as_ptr()), None, access, &mut handle) };
    (result == ERROR_SUCCESS).then_some(RegKey(handle))
}

#[allow(unsafe_code)]
fn query_string(key: &HKEY, name: &str) -> Option<String> {
    let value = wide(name);
    let mut kind = REG_VALUE_TYPE::default();
    let mut size = 0u32;
    // SAFETY: first call queries the required buffer size; both pointers are valid.
    let result = unsafe {
        RegQueryValueExW(
            *key,
            PCWSTR(value.as_ptr()),
            None,
            Some(&mut kind),
            None,
            Some(&mut size),
        )
    };
    if result != ERROR_SUCCESS || kind != REG_SZ || size == 0 {
        return None;
    }
    let mut bytes = vec![0u8; size as usize];
    // SAFETY: `bytes` has the size reported by the first call.
    let result = unsafe {
        RegQueryValueExW(
            *key,
            PCWSTR(value.as_ptr()),
            None,
            Some(&mut kind),
            Some(bytes.as_mut_ptr()),
            Some(&mut size),
        )
    };
    if result != ERROR_SUCCESS || kind != REG_SZ {
        return None;
    }
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .take_while(|&unit| unit != 0)
        .collect();
    Some(String::from_utf16_lossy(&units))
}

#[allow(unsafe_code)]
fn query_dword(key: &HKEY, name: &str) -> Option<u32> {
    let value = wide(name);
    let mut kind = REG_VALUE_TYPE::default();
    let mut size = 4u32;
    let mut bytes = [0u8; 4];
    // SAFETY: `bytes` is a 4-byte buffer for a REG_DWORD value.
    let result = unsafe {
        RegQueryValueExW(
            *key,
            PCWSTR(value.as_ptr()),
            None,
            Some(&mut kind),
            Some(bytes.as_mut_ptr()),
            Some(&mut size),
        )
    };
    if result == ERROR_SUCCESS && kind == REG_DWORD && size == 4 {
        Some(u32::from_le_bytes(bytes))
    } else {
        None
    }
}

fn normalize_path(path: &str) -> String {
    path.trim_start_matches("\\\\?\\")
        .replace('/', "\\")
        .to_ascii_lowercase()
}

/// Find the `NotifyIconSettings` subkey belonging to this executable.
#[allow(unsafe_code)]
pub fn find_tray_icon_key() -> Option<String> {
    let current = std::env::current_exe().ok()?;
    let current = normalize_path(&current.to_string_lossy());
    let parent_path = wide(NOTIFY_ICON_SETTINGS);
    let mut parent = HKEY::default();
    // SAFETY: parent path is NUL-terminated and `parent` is a valid out pointer.
    let result = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(parent_path.as_ptr()),
            None,
            KEY_READ,
            &mut parent,
        )
    };
    if result != ERROR_SUCCESS {
        return None;
    }
    let parent = RegKey(parent);
    let mut index = 0u32;
    loop {
        let mut name = [0u16; 256];
        let mut name_len = name.len() as u32;
        // SAFETY: `name` is a valid writable buffer and `name_len` its length.
        let result = unsafe {
            RegEnumKeyExW(
                parent.0,
                index,
                Some(PWSTR(name.as_mut_ptr())),
                &mut name_len,
                None,
                None,
                None,
                None,
            )
        };
        if result != ERROR_SUCCESS {
            break;
        }
        index += 1;
        let subkey_name = String::from_utf16_lossy(&name[..name_len as usize]);
        if let Some(subkey) = open_key(parent.0, &subkey_name, KEY_READ)
            && let Some(executable) = query_string(&subkey.0, "ExecutablePath")
            && normalize_path(&executable) == current
        {
            return Some(subkey_name);
        }
    }
    None
}

/// Read the current `IsPromoted` value (`None` when unset).
#[allow(unsafe_code)]
pub fn read_tray_promoted(key: &str) -> Option<u32> {
    let parent_path = wide(NOTIFY_ICON_SETTINGS);
    let mut parent = HKEY::default();
    // SAFETY: parent path is NUL-terminated and `parent` is a valid out pointer.
    let result = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(parent_path.as_ptr()),
            None,
            KEY_READ,
            &mut parent,
        )
    };
    if result != ERROR_SUCCESS {
        return None;
    }
    let parent = RegKey(parent);
    let subkey = open_key(parent.0, key, KEY_READ)?;
    query_dword(&subkey.0, "IsPromoted")
}

/// Set or delete `IsPromoted` for the app's tray icon subkey.
#[allow(unsafe_code)]
pub fn set_tray_promoted(key: &str, value: Option<u32>) -> bool {
    let parent_path = wide(NOTIFY_ICON_SETTINGS);
    let mut parent = HKEY::default();
    // SAFETY: parent path is NUL-terminated and `parent` is a valid out pointer.
    let result = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(parent_path.as_ptr()),
            None,
            REG_SAM_FLAGS(KEY_READ.0 | KEY_SET_VALUE.0),
            &mut parent,
        )
    };
    if result != ERROR_SUCCESS {
        return false;
    }
    let parent = RegKey(parent);
    let Some(subkey) = open_key(parent.0, key, REG_SAM_FLAGS(KEY_READ.0 | KEY_SET_VALUE.0)) else {
        return false;
    };
    let name = wide("IsPromoted");
    // SAFETY: `name` is NUL-terminated and the value buffer matches its type.
    let updated = unsafe {
        match value {
            Some(value) => {
                RegSetValueExW(
                    subkey.0,
                    PCWSTR(name.as_ptr()),
                    None,
                    REG_DWORD,
                    Some(&value.to_le_bytes()),
                ) == ERROR_SUCCESS
            }
            None => {
                let result = RegDeleteValueW(subkey.0, PCWSTR(name.as_ptr()));
                result == ERROR_SUCCESS || result == WIN32_ERROR(2)
            }
        }
    };
    if !updated {
        return false;
    }
    // Touch a temporary value so Explorer's per-icon watcher re-reads
    // `IsPromoted` immediately instead of waiting for its next poll.
    let temp_name = wide("_temp_transcribe_srt_refresh");
    let empty_utf16 = [0u8; 2];
    // SAFETY: both names are NUL-terminated; an empty REG_SZ is two zero bytes.
    unsafe {
        let _ = RegSetValueExW(
            subkey.0,
            PCWSTR(temp_name.as_ptr()),
            None,
            REG_SZ,
            Some(&empty_utf16),
        );
        let _ = RegDeleteValueW(subkey.0, PCWSTR(temp_name.as_ptr()));
    }
    true
}

/// Show a simple informational message without adding a GUI dependency.
#[allow(unsafe_code)]
pub fn show_message(title: &str, text: &str) {
    let title: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    let text: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: both strings are NUL-terminated UTF-16 buffers that outlive the call.
    unsafe {
        let _ = MessageBoxW(
            None,
            PCWSTR(text.as_ptr()),
            PCWSTR(title.as_ptr()),
            MB_OK | MB_ICONINFORMATION,
        );
    }
}
