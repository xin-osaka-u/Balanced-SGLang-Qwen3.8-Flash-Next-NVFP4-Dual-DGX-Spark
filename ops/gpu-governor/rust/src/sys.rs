// SPDX-License-Identifier: Apache-2.0
//! Small OS helpers: wall clock, local time formatting, node name, euid.

use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

extern "C" {
    fn tzset();
}

/// Read /etc/localtime (or $TZ) once, before any local time is formatted.
pub fn init_tz() {
    unsafe { tzset() };
}

/// Seconds since the epoch, like Python's `time.time()`.
pub fn wall_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// `YYYY-MM-DD<sep>HH:MM:SS` in local time (Python: `time.strftime(..., time.localtime(ts))`).
pub fn local_stamp(ts: f64, sep: char) -> String {
    let t = ts.floor() as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&t, &mut tm) }.is_null() {
        return String::from("?");
    }
    format!(
        "{:04}-{:02}-{:02}{}{:02}:{:02}:{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        sep,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

/// `os.uname().nodename`, cached.
pub fn nodename() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| unsafe {
        let mut u: libc::utsname = std::mem::zeroed();
        if libc::uname(&mut u) == 0 {
            std::ffi::CStr::from_ptr(u.nodename.as_ptr()).to_string_lossy().into_owned()
        } else {
            String::from("unknown")
        }
    })
}

pub fn is_root() -> bool {
    unsafe { libc::geteuid() == 0 }
}
