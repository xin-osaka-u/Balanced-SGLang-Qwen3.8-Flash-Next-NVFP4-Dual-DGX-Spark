// SPDX-License-Identifier: Apache-2.0
//! Minimal stderr logger in the Python version's format (`%(asctime)s %(levelname)s %(message)s`),
//! level from `GOV_LOGLEVEL` (DEBUG, INFO, WARNING, ERROR; default INFO). journald adds its own
//! timestamps; the local one keeps `grep` patterns working across both implementations.

use std::io::Write;
use std::sync::atomic::{AtomicU8, Ordering};

pub const DEBUG: u8 = 10;
pub const INFO: u8 = 20;
pub const WARNING: u8 = 30;
pub const ERROR: u8 = 40;

static LEVEL: AtomicU8 = AtomicU8::new(INFO);

pub fn set_level(name: &str) {
    let level = match name.trim().to_ascii_uppercase().as_str() {
        "DEBUG" => DEBUG,
        "WARNING" | "WARN" => WARNING,
        "ERROR" | "CRITICAL" => ERROR,
        _ => INFO,
    };
    LEVEL.store(level, Ordering::Relaxed);
}

pub fn init_from_env() {
    if let Ok(v) = std::env::var("GOV_LOGLEVEL") {
        set_level(&v);
    }
}

pub fn enabled(level: u8) -> bool {
    level >= LEVEL.load(Ordering::Relaxed)
}

pub fn emit(level: u8, msg: std::fmt::Arguments) {
    let name = match level {
        DEBUG => "DEBUG",
        INFO => "INFO",
        WARNING => "WARNING",
        _ => "ERROR",
    };
    let now = crate::sys::wall_now();
    let line = format!("{},{:03} {} {}\n", crate::sys::local_stamp(now, ' '), ((now.fract()) * 1000.0) as u32 % 1000, name, msg);
    let _ = std::io::stderr().lock().write_all(line.as_bytes());
}

#[macro_export]
macro_rules! debug {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::DEBUG) { $crate::log::emit($crate::log::DEBUG, format_args!($($a)*)) } };
}
#[macro_export]
macro_rules! info {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::INFO) { $crate::log::emit($crate::log::INFO, format_args!($($a)*)) } };
}
#[macro_export]
macro_rules! warning {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::WARNING) { $crate::log::emit($crate::log::WARNING, format_args!($($a)*)) } };
}
#[macro_export]
macro_rules! error {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::ERROR) { $crate::log::emit($crate::log::ERROR, format_args!($($a)*)) } };
}
