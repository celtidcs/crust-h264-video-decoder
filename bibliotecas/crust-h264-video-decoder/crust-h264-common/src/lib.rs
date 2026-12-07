//! Primitivas compartidas del decodificador H.264 `crust-h264-video-decoder`, derivadas de
//! `rusty_h264-common` 0.16.0 (Mata Network, BSD-2).
//!
//! La feature `asm` (desactivada por defecto) enruta los núcleos calientes a `rusty_h264-accel`,
//! cuyos intrínsecos SIMD son `unsafe`.
//!
//! This crate is the foundation both the encoder and decoder sit on. It is
//! `#![forbid(unsafe_code)]`: the bit-twiddling core of an H.264 codec is
//! exactly where memory-safety bugs hide in the C implementations, so we keep
//! it provably safe.
//!
//! Modules mirror the concerns shared across `codec/common` in Cisco's
//! openh264:
//! - [`bit_writer`] / [`bit_reader`] — MSB-first bit packing + Exp-Golomb.
//! - [`nal`] — NAL units, Annex-B framing, RBSP emulation prevention.
//! - [`types`] — shared enums and the raw YUV frame container.
//!
//! El crate es `#![forbid(unsafe_code)]`, sin excepciones.
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

// ---------------------------------------------------------------------------
// `no_std` shims. Every `std` use left in this crate is a diagnostic: an
// environment knob (`RS_H264_*` / `RFF_*`), a stderr census, the profiler.
// Without `std` there is no environment and no stderr, so a knob reads as
// unset and a print is a no-op: the shipped defaults, which is what a chip
// runs. Defined here, before the modules, so they are in textual scope.
// ---------------------------------------------------------------------------

#[cfg(not(feature = "std"))]
macro_rules! eprintln {
    ($($t:tt)*) => {{
        let _ = ::core::format_args!($($t)*);
    }};
}
#[cfg(not(feature = "std"))]
#[allow(unused_macros)]
macro_rules! println {
    ($($t:tt)*) => {{
        let _ = ::core::format_args!($($t)*);
    }};
}

pub mod bit_reader;
pub mod bit_writer;
pub mod cabac_tables;
pub mod cavlc;
pub mod deblock;

/// Whether the vendored SIMD kernels are compiled in (`asm` feature on x86-64).
/// Exposed so benchmarks can state which path they measured — a harness that
/// silently falls back to the scalar twin reports numbers that look like a
/// regression in the fast path.
pub const ACCEL: bool = cfg!(accel);
pub mod inter;
pub mod muestra;
pub mod nal;
pub mod predict;
pub mod rango;
pub mod sp;

#[cfg(test)]
mod equivalencia_16_tests;
pub mod transform;
#[cfg(test)]
mod transform_test_ida_vuelta;
pub mod types;

pub use bit_reader::BitReader;
pub use bit_writer::BitWriter;
pub use nal::{NalUnit, NalUnitType};
pub use rango::FueraDeRango;
pub use types::{ChromaFormat, Profile, YuvFrame, YuvPlanes};
