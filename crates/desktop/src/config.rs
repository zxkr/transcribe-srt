//! Persistent desktop configuration and hotkey parsing.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, anyhow, bail};
use asr_core::streaming::manifest::StepPrecision;
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationMode {
    Toggle,
    PushToTalk,
}

impl Default for ActivationMode {
    fn default() -> Self {
        Self::Toggle
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TypingMode {
    Finalized,
    #[serde(alias = "live_replace")]
    WordStream,
}

impl Default for TypingMode {
    fn default() -> Self {
        Self::WordStream
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayMode {
    Row,
    Word,
}

impl Default for OverlayMode {
    fn default() -> Self {
        Self::Row
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayPosition {
    Bottom,
    Top,
}

impl Default for OverlayPosition {
    fn default() -> Self {
        Self::Bottom
    }
}

/// Which side of the audio path a capture lane comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioSource {
    Input,
    Output,
}

impl AudioSource {
    pub const ALL: [Self; 2] = [Self::Input, Self::Output];

    pub fn index(self) -> usize {
        match self {
            Self::Input => 0,
            Self::Output => 1,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Input => "INPUT",
            Self::Output => "OUTPUT",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Bumped when stored defaults need a one-time migration.
    #[serde(default)]
    pub config_version: u32,
    #[serde(default = "default_true")]
    pub input_enabled: bool,
    #[serde(default)]
    pub output_enabled: bool,
    /// Selected microphone. Old configs stored this as `microphone`.
    #[serde(default, alias = "microphone")]
    pub input_device: String,
    /// Selected playback endpoint captured through loopback; empty means the
    /// current default output device.
    #[serde(default)]
    pub output_device: String,
    #[serde(default = "default_hotkey")]
    pub hotkey: String,
    #[serde(default)]
    pub activation_mode: ActivationMode,
    #[serde(default = "default_true")]
    pub show_overlay: bool,
    #[serde(default = "default_true")]
    pub type_into_active_window: bool,
    #[serde(default)]
    pub typing_mode: TypingMode,
    #[serde(default = "default_font_size")]
    pub overlay_font_size: f32,
    /// Legacy `top`/`bottom` position; migrated into `overlay_y_percent`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_position: Option<OverlayPosition>,
    /// Overlay width as a percentage of the monitor width.
    #[serde(default = "default_overlay_width_percent")]
    pub overlay_width_percent: u8,
    /// Horizontal anchor: 0% left edge, 50% centered, 100% right edge.
    #[serde(default = "default_overlay_x_percent")]
    pub overlay_x_percent: u8,
    /// Vertical anchor: 0% top, 50% middle, 100% bottom.
    #[serde(default = "default_overlay_y_percent")]
    pub overlay_y_percent: u8,
    #[serde(default)]
    pub overlay_mode: OverlayMode,
    #[serde(default = "default_overlay_source_labels")]
    pub overlay_source_labels: bool,
    /// Old configs had one `overlay_text_color`, which becomes the input
    /// colour so existing customisations are kept.
    #[serde(default = "default_overlay_input_color", alias = "overlay_text_color")]
    pub overlay_input_color: String,
    #[serde(default = "default_overlay_output_color")]
    pub overlay_output_color: String,
    /// Seconds the final caption stays on screen after dictation stops.
    /// `0` keeps it visible until the next session or until the overlay is hidden.
    #[serde(default = "default_overlay_timeout_secs")]
    pub overlay_timeout_secs: u32,
    /// How transparent the black overlay background is, in percent:
    /// `0` is solid black and `100` is fully transparent.
    #[serde(default = "default_overlay_transparency_percent")]
    pub overlay_transparency_percent: u8,
    #[serde(default = "default_model_dir")]
    pub model_dir: PathBuf,
    #[serde(default = "default_context_ms")]
    pub future_context_ms: u32,
    /// Language tag for Multilingual-v2 bundles (`auto` = automatic slot).
    #[serde(default = "default_language")]
    pub language: String,
    /// Encoder step quantization: `int8` (default), `int4` (experimental) or `fp32`.
    #[serde(default = "default_model_quantization")]
    pub model_quantization: String,
}

const CONFIG_VERSION: u32 = 2;

fn default_hotkey() -> String {
    "Ctrl+Space".to_string()
}

fn default_true() -> bool {
    true
}

fn default_font_size() -> f32 {
    28.0
}

fn default_overlay_width_percent() -> u8 {
    76
}

fn default_overlay_x_percent() -> u8 {
    50
}

fn default_overlay_y_percent() -> u8 {
    90
}

fn default_overlay_source_labels() -> bool {
    true
}

fn default_overlay_input_color() -> String {
    crate::subtitle::DEFAULT_INPUT_TEXT_COLOR.to_string()
}

fn default_overlay_output_color() -> String {
    crate::subtitle::DEFAULT_OUTPUT_TEXT_COLOR.to_string()
}

fn default_overlay_timeout_secs() -> u32 {
    5
}

pub const MAX_OVERLAY_TIMEOUT_SECS: u32 = 60;

fn default_overlay_transparency_percent() -> u8 {
    35
}

fn default_model_dir() -> PathBuf {
    asr_core::catalog::desktop_default_dir()
}

fn default_context_ms() -> u32 {
    640
}

fn default_language() -> String {
    "auto".to_string()
}

fn default_model_quantization() -> String {
    StepPrecision::Int8.as_str().to_string()
}

impl Default for Config {
    fn default() -> Self {
        Self {
            config_version: CONFIG_VERSION,
            input_enabled: true,
            output_enabled: false,
            input_device: String::new(),
            output_device: String::new(),
            hotkey: default_hotkey(),
            activation_mode: ActivationMode::Toggle,
            show_overlay: true,
            type_into_active_window: true,
            typing_mode: TypingMode::WordStream,
            overlay_font_size: default_font_size(),
            overlay_position: None,
            overlay_width_percent: default_overlay_width_percent(),
            overlay_x_percent: default_overlay_x_percent(),
            overlay_y_percent: default_overlay_y_percent(),
            overlay_mode: OverlayMode::Row,
            overlay_source_labels: default_overlay_source_labels(),
            overlay_input_color: default_overlay_input_color(),
            overlay_output_color: default_overlay_output_color(),
            overlay_timeout_secs: default_overlay_timeout_secs(),
            overlay_transparency_percent: default_overlay_transparency_percent(),
            model_dir: default_model_dir(),
            future_context_ms: default_context_ms(),
            language: default_language(),
            model_quantization: default_model_quantization(),
        }
    }
}

/// Configs written before word-stream typing existed stored the old default
/// `finalized` explicitly. Treat that as the new default once; a user who
/// later picks "When I pause or stop" keeps it because the version is bumped.
fn migrate(mut config: Config) -> Config {
    if config.config_version < 1 && config.typing_mode == TypingMode::Finalized {
        config.typing_mode = TypingMode::WordStream;
    }
    if config.config_version < 2 {
        if matches!(config.overlay_position, Some(OverlayPosition::Top)) {
            config.overlay_y_percent = 10;
        }
        config.overlay_position = None;
    }
    config.config_version = CONFIG_VERSION;
    config
}

impl Config {
    pub fn load(path: &Path) -> Self {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Self::default(),
            Err(error) => {
                tracing::warn!("could not read {}: {error}", path.display());
                return Self::default();
            }
        };
        match toml::from_str::<Config>(&text) {
            Ok(config) => migrate(config).sanitized(),
            Err(error) => {
                tracing::warn!("could not parse {}: {error}", path.display());
                Self::default()
            }
        }
    }

    pub fn load_default() -> Self {
        Self::load(&config_path())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("cannot create config directory {}", parent.display()))?;
        }
        let text = toml::to_string_pretty(self).context("could not serialize config")?;
        let temp = path.with_extension("toml.tmp");
        fs::write(&temp, text).with_context(|| format!("cannot write {}", temp.display()))?;
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&temp, path).with_context(|| format!("cannot replace {}", path.display()))?;
        Ok(())
    }

    /// Clamp values that could make the UI or model fail.
    pub fn sanitized(mut self) -> Self {
        if !matches!(self.future_context_ms, 160 | 320 | 640) {
            self.future_context_ms = 640;
        }
        if !self.overlay_font_size.is_finite() || self.overlay_font_size < 12.0 {
            self.overlay_font_size = 28.0;
        }
        self.overlay_font_size = self.overlay_font_size.clamp(12.0, 96.0);
        if self.hotkey.trim().is_empty() || parse_hotkey(&self.hotkey).is_err() {
            self.hotkey = default_hotkey();
        }
        if self.model_dir.as_os_str().is_empty() {
            self.model_dir = default_model_dir();
        }
        self.language = self.language.trim().to_ascii_lowercase();
        if self.language.is_empty() {
            self.language = default_language();
        }
        self.model_quantization = StepPrecision::parse(&self.model_quantization)
            .unwrap_or(StepPrecision::Int8)
            .as_str()
            .to_string();
        // Output capture uses WASAPI loopback and is Windows-only.
        #[cfg(not(windows))]
        {
            self.output_enabled = false;
        }
        if !self.input_enabled && !self.output_enabled {
            self.input_enabled = true;
        }
        self.overlay_input_color =
            match crate::subtitle::normalize_hex_color(&self.overlay_input_color) {
                Some(color) => color,
                None => default_overlay_input_color(),
            };
        self.overlay_output_color =
            match crate::subtitle::normalize_hex_color(&self.overlay_output_color) {
                Some(color) => color,
                None => default_overlay_output_color(),
            };
        self.overlay_timeout_secs = self.overlay_timeout_secs.min(MAX_OVERLAY_TIMEOUT_SECS);
        self.overlay_transparency_percent = self.overlay_transparency_percent.min(100);
        self.overlay_width_percent = self.overlay_width_percent.clamp(20, 100);
        self.overlay_x_percent = self.overlay_x_percent.min(100);
        self.overlay_y_percent = self.overlay_y_percent.min(100);
        self.overlay_position = None;
        self
    }

    pub fn source_enabled(&self, source: AudioSource) -> bool {
        match source {
            AudioSource::Input => self.input_enabled,
            AudioSource::Output => self.output_enabled,
        }
    }

    pub fn enabled_sources(&self) -> Vec<AudioSource> {
        AudioSource::ALL
            .into_iter()
            .filter(|source| self.source_enabled(*source))
            .collect()
    }

    pub fn source_color(&self, source: AudioSource) -> &str {
        match source {
            AudioSource::Input => &self.overlay_input_color,
            AudioSource::Output => &self.overlay_output_color,
        }
    }
}

pub fn config_path() -> PathBuf {
    #[cfg(windows)]
    if let Ok(appdata) = std::env::var("APPDATA")
        && !appdata.trim().is_empty()
    {
        return PathBuf::from(appdata)
            .join("transcribe-srt")
            .join("config.toml");
    }
    #[cfg(not(windows))]
    {
        if let Ok(config) = std::env::var("XDG_CONFIG_HOME")
            && !config.trim().is_empty()
        {
            return PathBuf::from(config)
                .join("transcribe-srt")
                .join("config.toml");
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home)
                .join(".config")
                .join("transcribe-srt")
                .join("config.toml");
        }
    }
    PathBuf::from("transcribe-srt-config.toml")
}

/// Parse a binding such as `Ctrl+Space` or `Ctrl+Shift+D`.
pub fn parse_hotkey(text: &str) -> Result<HotKey, String> {
    let mut modifiers = Modifiers::empty();
    let mut code: Option<Code> = None;

    for part in text
        .split('+')
        .map(str::trim)
        .filter(|part| !part.is_empty())
    {
        let lowered = part.to_ascii_lowercase();
        match lowered.as_str() {
            "ctrl" | "control" => modifiers |= Modifiers::CONTROL,
            "shift" => modifiers |= Modifiers::SHIFT,
            "alt" => modifiers |= Modifiers::ALT,
            "super" | "win" | "meta" | "cmd" => modifiers |= Modifiers::META,
            _ => {
                if code.is_some() {
                    return Err(format!("more than one non-modifier key in {text:?}"));
                }
                code = Some(parse_code(part)?);
            }
        }
    }

    let Some(code) = code else {
        return Err(format!("{text:?} has no non-modifier key"));
    };
    if modifiers.is_empty() {
        return Err(format!(
            "{text:?} needs at least one modifier (Ctrl, Alt, Shift or Win)"
        ));
    }
    Ok(HotKey::new(Some(modifiers), code))
}

fn parse_code(part: &str) -> Result<Code, String> {
    let normalized = part.trim();
    let lower = normalized.to_ascii_lowercase();
    let candidate = match lower.as_str() {
        "space" => "Space".to_string(),
        "tab" => "Tab".to_string(),
        "enter" | "return" => "Enter".to_string(),
        "escape" | "esc" => "Escape".to_string(),
        "backspace" => "Backspace".to_string(),
        "delete" => "Delete".to_string(),
        "insert" => "Insert".to_string(),
        "home" => "Home".to_string(),
        "end" => "End".to_string(),
        "pageup" => "PageUp".to_string(),
        "pagedown" => "PageDown".to_string(),
        "up" => "ArrowUp".to_string(),
        "down" => "ArrowDown".to_string(),
        "left" => "ArrowLeft".to_string(),
        "right" => "ArrowRight".to_string(),
        _ if lower.len() == 1 => {
            let ch = lower.chars().next().unwrap_or('a');
            if ch.is_ascii_alphabetic() {
                format!("Key{}", ch.to_ascii_uppercase())
            } else if ch.is_ascii_digit() {
                format!("Digit{ch}")
            } else {
                return Err(format!("unsupported hotkey key {part:?}"));
            }
        }
        _ if lower.starts_with('f') && lower[1..].chars().all(|ch| ch.is_ascii_digit()) => {
            lower.to_ascii_uppercase()
        }
        _ => normalized.to_string(),
    };
    Code::from_str(&candidate).map_err(|_| format!("unsupported hotkey key {part:?}"))
}

/// Human-readable canonical spelling for a binding.
#[cfg(test)]
pub fn format_hotkey(hotkey: &HotKey) -> String {
    let mut parts = Vec::new();
    if hotkey.mods.contains(Modifiers::CONTROL) {
        parts.push("Ctrl".to_string());
    }
    if hotkey.mods.contains(Modifiers::ALT) {
        parts.push("Alt".to_string());
    }
    if hotkey.mods.contains(Modifiers::SHIFT) {
        parts.push("Shift".to_string());
    }
    if hotkey.mods.contains(Modifiers::META) {
        parts.push("Win".to_string());
    }
    parts.push(format_code(hotkey.key));
    parts.join("+")
}

#[cfg(test)]
fn format_code(code: Code) -> String {
    let raw = format!("{code:?}");
    if let Some(letter) = raw.strip_prefix("Key") {
        return letter.to_string();
    }
    if let Some(digit) = raw.strip_prefix("Digit") {
        return digit.to_string();
    }
    match raw.as_str() {
        "Space" => "Space".to_string(),
        "Tab" => "Tab".to_string(),
        "Enter" => "Enter".to_string(),
        "Escape" => "Escape".to_string(),
        other => other.to_string(),
    }
}

impl fmt::Display for ActivationMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Toggle => "toggle",
            Self::PushToTalk => "push-to-talk",
        })
    }
}

pub fn validate_config(config: &Config) -> Result<()> {
    if !matches!(config.future_context_ms, 160 | 320 | 640) {
        bail!("future_context_ms must be 160, 320 or 640");
    }
    StepPrecision::parse(&config.model_quantization)?;
    if !config.overlay_font_size.is_finite() || !(12.0..=96.0).contains(&config.overlay_font_size) {
        bail!("overlay font size must be between 12 and 96");
    }
    if config.overlay_timeout_secs > MAX_OVERLAY_TIMEOUT_SECS {
        bail!("overlay timeout must be between 0 and {MAX_OVERLAY_TIMEOUT_SECS} seconds");
    }
    if config.overlay_transparency_percent > 100 {
        bail!("overlay transparency must be between 0 and 100 percent");
    }
    if !config.input_enabled && !config.output_enabled {
        bail!("at least one audio source must be enabled");
    }
    parse_hotkey(&config.hotkey).map_err(|error| anyhow!(error))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_default_hotkey() {
        let hotkey = parse_hotkey("Ctrl+Space").unwrap();
        assert_eq!(hotkey.key, Code::Space);
        assert!(hotkey.mods.contains(Modifiers::CONTROL));
        assert_eq!(format_hotkey(&hotkey), "Ctrl+Space");
    }

    #[test]
    fn parses_letter_and_function_keys() {
        assert_eq!(parse_hotkey("Ctrl+Shift+D").unwrap().key, Code::KeyD);
        assert_eq!(parse_hotkey("Alt+F9").unwrap().key, Code::F9);
    }

    #[test]
    fn rejects_bare_keys_and_unknown_keys() {
        assert!(parse_hotkey("Space").is_err());
        assert!(parse_hotkey("Ctrl+Banana").is_err());
    }

    #[test]
    fn invalid_values_are_sanitized() {
        let mut config = Config::default();
        config.future_context_ms = 100;
        config.overlay_font_size = 2.0;
        config.hotkey = "nope".into();
        config.model_quantization = "int5".into();
        let config = config.sanitized();
        assert_eq!(config.future_context_ms, 640);
        assert_eq!(config.overlay_font_size, 28.0);
        assert_eq!(config.hotkey, "Ctrl+Space");
        assert_eq!(config.model_quantization, "int8");
        let mut config = Config::default();
        config.model_quantization = "INT4".into();
        assert_eq!(config.sanitized().model_quantization, "int4");
    }

    #[test]
    fn legacy_live_replace_loads_as_word_stream() {
        let config: Config = toml::from_str("typing_mode = \"live_replace\"").unwrap();
        assert_eq!(config.typing_mode, TypingMode::WordStream);
        assert_eq!(config.overlay_mode, OverlayMode::Row);
        assert_eq!(config.overlay_input_color, "#FFD400");
        assert_eq!(config.overlay_output_color, "#FF5A5A");
    }

    #[test]
    fn invalid_colours_are_sanitized() {
        let mut config = Config::default();
        config.overlay_input_color = "not a colour".into();
        config.overlay_output_color = "nope".into();
        let config = config.sanitized();
        assert_eq!(config.overlay_input_color, "#FFD400");
        assert_eq!(config.overlay_output_color, "#FF5A5A");
        let mut config = config;
        config.overlay_input_color = "ffd400".into();
        let config = config.sanitized();
        assert_eq!(config.overlay_input_color, "#FFD400");
    }

    #[test]
    fn old_microphone_and_colour_fields_load_into_input_settings() {
        let old: Config =
            toml::from_str("microphone = \"Yeti\"\noverlay_text_color = \"#00FF00\"").unwrap();
        assert_eq!(old.input_device, "Yeti");
        assert_eq!(old.overlay_input_color, "#00FF00");
        assert!(old.input_enabled);
        assert!(!old.output_enabled);
        assert!(old.output_device.is_empty());
    }

    #[test]
    fn output_capture_is_off_by_default_and_one_source_must_remain() {
        let config = Config::default();
        assert!(config.input_enabled);
        assert!(!config.output_enabled);
        assert_eq!(config.enabled_sources(), vec![AudioSource::Input]);

        let mut both_off = Config::default();
        both_off.input_enabled = false;
        both_off.output_enabled = false;
        assert!(validate_config(&both_off).is_err());
        let sanitized = both_off.sanitized();
        assert!(sanitized.input_enabled);
        assert!(validate_config(&sanitized).is_ok());

        let mut output_only = Config::default();
        output_only.input_enabled = false;
        output_only.output_enabled = true;
        assert!(validate_config(&output_only).is_ok());
        assert_eq!(output_only.enabled_sources(), vec![AudioSource::Output]);
    }

    #[test]
    fn overlay_width_and_position_are_clamped_and_migrated() {
        let mut config = Config::default();
        config.overlay_width_percent = 5;
        config.overlay_x_percent = 150;
        config.overlay_y_percent = 200;
        let sanitized = config.sanitized();
        assert_eq!(sanitized.overlay_width_percent, 20);
        assert_eq!(sanitized.overlay_x_percent, 100);
        assert_eq!(sanitized.overlay_y_percent, 100);
        assert_eq!(Config::default().overlay_width_percent, 76);
        assert_eq!(Config::default().overlay_x_percent, 50);
        assert_eq!(Config::default().overlay_y_percent, 90);

        let old_top =
            toml::from_str::<Config>("config_version = 1\noverlay_position = \"top\"").unwrap();
        let migrated = migrate(old_top);
        assert_eq!(migrated.overlay_y_percent, 10);
        assert!(migrated.overlay_position.is_none());
        assert_eq!(migrated.config_version, CONFIG_VERSION);
    }

    #[test]
    fn old_finalized_config_is_migrated_once() {
        let old: Config = toml::from_str("typing_mode = \"finalized\"").unwrap();
        let migrated = migrate(old);
        assert_eq!(migrated.typing_mode, TypingMode::WordStream);
        assert_eq!(migrated.config_version, CONFIG_VERSION);

        let explicit: Config =
            toml::from_str("config_version = 1\ntyping_mode = \"finalized\"").unwrap();
        assert_eq!(migrate(explicit).typing_mode, TypingMode::Finalized);
    }

    #[test]
    fn word_stream_is_the_default_typing_mode() {
        assert_eq!(Config::default().typing_mode, TypingMode::WordStream);
    }

    #[test]
    fn toml_round_trip() {
        let config = Config::default();
        let text = toml::to_string_pretty(&config).unwrap();
        let parsed: Config = toml::from_str(&text).unwrap();
        assert_eq!(config, parsed);
    }

    #[test]
    fn overlay_timeout_defaults_to_five_seconds_and_is_clamped() {
        assert_eq!(Config::default().overlay_timeout_secs, 5);
        let legacy: Config = toml::from_str("overlay_font_size = 28.0").unwrap();
        assert_eq!(legacy.overlay_timeout_secs, 5);

        let mut config = Config::default();
        config.overlay_timeout_secs = 999;
        assert_eq!(
            config.sanitized().overlay_timeout_secs,
            MAX_OVERLAY_TIMEOUT_SECS
        );

        let mut config = Config::default();
        config.overlay_timeout_secs = 0;
        assert!(validate_config(&config).is_ok());
        config.overlay_timeout_secs = MAX_OVERLAY_TIMEOUT_SECS;
        assert!(validate_config(&config).is_ok());
        config.overlay_timeout_secs = MAX_OVERLAY_TIMEOUT_SECS + 1;
        assert!(validate_config(&config).is_err());
    }

    #[test]
    fn overlay_transparency_defaults_to_thirty_five_percent_and_is_clamped() {
        assert_eq!(Config::default().overlay_transparency_percent, 35);
        let legacy: Config = toml::from_str("overlay_font_size = 28.0").unwrap();
        assert_eq!(legacy.overlay_transparency_percent, 35);

        let mut config = Config::default();
        config.overlay_transparency_percent = 180;
        let sanitized = config.clone().sanitized();
        assert_eq!(sanitized.overlay_transparency_percent, 100);
        assert!(validate_config(&sanitized).is_ok());

        config.overlay_transparency_percent = 0;
        assert!(validate_config(&config).is_ok());
        config.overlay_transparency_percent = 100;
        assert!(validate_config(&config).is_ok());
        config.overlay_transparency_percent = 101;
        assert!(validate_config(&config).is_err());
    }
}
