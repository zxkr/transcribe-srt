//! Static application icons.
//!
//! The SVG masters in `assets/` are the canonical artwork; the checked-in PNGs
//! are their raster exports. They are embedded in the binary, decoded once, and
//! resized for the Settings window and tray.

use std::sync::OnceLock;

use image::imageops::FilterType;
use image::{ImageFormat, RgbaImage};

const IDLE_PNG: &[u8] = include_bytes!("../../../assets/icon.png");
const ACTIVE_PNG: &[u8] = include_bytes!("../../../assets/icon-active.png");

fn source(active: bool) -> &'static RgbaImage {
    static IDLE: OnceLock<RgbaImage> = OnceLock::new();
    static ACTIVE: OnceLock<RgbaImage> = OnceLock::new();
    let cell = if active { &ACTIVE } else { &IDLE };
    cell.get_or_init(|| {
        let bytes = if active { ACTIVE_PNG } else { IDLE_PNG };
        image::load_from_memory_with_format(bytes, ImageFormat::Png)
            .expect("embedded icon must be a valid PNG")
            .to_rgba8()
    })
}

/// Return straight-alpha RGBA pixels (`size * size * 4`) for the icon.
pub fn rgba(active: bool, size: u32) -> Vec<u8> {
    let icon = source(active);
    if icon.width() == size && icon.height() == size {
        return icon.as_raw().clone();
    }
    image::imageops::resize(icon, size, size, FilterType::Lanczos3).into_raw()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_icons_decode_and_resize() {
        let idle = rgba(false, 32);
        let active = rgba(true, 32);
        assert_eq!(idle.len(), 32 * 32 * 4);
        assert_eq!(active.len(), 32 * 32 * 4);
        assert_eq!(idle[3], 0);
        assert_eq!(active[3], 0);
        let center = ((16 * 32 + 16) * 4) as usize;
        assert_eq!(idle[center + 3], 255);
        assert_eq!(active[center + 3], 255);
        assert_ne!(idle, active);
    }
}
