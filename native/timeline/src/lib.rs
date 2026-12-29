//! Playback-timing decisions of MF Player's interpolation pipeline,
//! ported from `FrameInterpolationShaderProgram.java` and
//! `InterpolationTarget.java` (app/src/main/java/com/brouken/player/interpolation/).
//!
//! Pure logic only: source-rate detection, bypass decisions, the output-rate
//! ladder, output timestamps and the DETECTING / INTERPOLATING / DRAINING /
//! BYPASS state machine. GL textures, Media3, buffer pools and JNI stay out;
//! the engine and the renderer's drop counter are a [`program::Host`].
//! [`decoder_color`] holds the Vulkan frame path's pure colour arithmetic
//! (decoder input), kept here because this crate is the host-tested one;
//! [`geometry`] its frame shape for non-square pixels (presentation);
//! [`hdr_tone`] the host reference of its HDR-to-SDR tone mapping;
//! [`hdr_output`] its HDR output decisions and static metadata.
//!
//! The port is behaviour-identical to the Java, quirks included. Doc comments
//! cite the Java lines they mirror. Java `double`/`long` arithmetic is kept in
//! the same order and types; where Rust's library rounding differs from Java
//! the [`java`] helpers are used.

pub mod decoder_color;
pub mod geometry;
pub mod hdr_output;
pub mod hdr_tone;
pub mod java;
pub mod limit;
pub mod program;
pub mod rate;
pub mod session;
pub mod target;

pub use program::{
    Action, BreakReason, Config, Content, CreateError, Event, Frame, Hold, Host, Learned,
    LearnedKey, Mode, Program, Texture,
};
pub use rate::{median, rungs_for, snap_frame_rate};
pub use target::{
    ladder_rates, mode_for, normalize_rate, select, Display, DisplayMode, InterpolationTarget,
    Modes,
};
