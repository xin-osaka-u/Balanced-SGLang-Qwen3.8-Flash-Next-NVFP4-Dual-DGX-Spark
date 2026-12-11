// SPDX-License-Identifier: Apache-2.0
//! Configuration from `GOV_*` environment variables, same names and defaults as the Python version.

use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Config {
    pub role: String,           // master | worker
    pub listen: String,         // ip:port for the HTTP API (bind to the cluster link, not 0.0.0.0)
    pub peers: Vec<String>,     // master: ["192.168.200.2:9870"]
    pub master: String,         // worker: master's IP; state posts from other IPs are refused
    #[serde(skip_serializing)]
    pub token: String,          // optional shared secret (header X-Gov-Token)
    pub poll_s: f64,
    pub idle_after_s: f64,      // idle this long -> cap
    pub active_util_pct: i64,   // utilization >= this is activity
    pub idle_clocks: String,    // nvidia-smi -lgc argument when idle
    pub active_clocks: String,  // "" -> -rgc; e.g. "300,2200" for a thermal cap
    pub watchdog_s: f64,        // worker: release if the master is silent this long
    pub power_ok_w: f64,        // >0: a busy GPU must draw at least this (0 = off)
    pub busy_min_clock_mhz: i64, // >0: a busy, uncapped-or-active GPU must clock at least this
    pub busy_util_pct: i64,
    pub busy_samples: i64,
    pub alarm_repeat_s: f64,    // re-run the alert command at most this often
    pub alert_cmd: String,      // shell command, message in $GOV_ALERT_MSG
    pub csv_path: String,       // sample log; "" disables
    pub csv_every_s: f64,       // evaluate a candidate row this often
    pub csv_heartbeat_s: f64,   // write a row at least this often (0 = every candidate)
    pub csv_clock_delta_mhz: i64,
    pub csv_power_delta_w: f64,
    pub csv_util_delta_pct: i64,
    pub csv_temp_delta_c: f64,
    pub dry_run: bool,
    pub apply_fail_limit: i64,  // consecutive nvidia-smi failures before fail-safe
    // Rust-only settings
    pub sampler: String,        // auto | nvml | smi
    pub nvidia_smi: String,     // GOV_NVIDIA_SMI
    pub nvml_lib: String,       // GOV_NVML_LIB
}

impl Default for Config {
    fn default() -> Self {
        Config {
            role: "master".into(),
            listen: "127.0.0.1:9870".into(),
            peers: Vec::new(),
            master: String::new(),
            token: String::new(),
            poll_s: 2.0,
            idle_after_s: 300.0,
            active_util_pct: 5,
            idle_clocks: "210,1000".into(),
            active_clocks: String::new(),
            watchdog_s: 90.0,
            power_ok_w: 0.0,
            busy_min_clock_mhz: 1500,
            busy_util_pct: 50,
            busy_samples: 3,
            alarm_repeat_s: 3600.0,
            alert_cmd: String::new(),
            csv_path: String::new(),
            csv_every_s: 10.0,
            csv_heartbeat_s: 300.0,
            csv_clock_delta_mhz: 100,
            csv_power_delta_w: 3.0,
            csv_util_delta_pct: 15,
            csv_temp_delta_c: 3.0,
            dry_run: false,
            apply_fail_limit: 3,
            sampler: "auto".into(),
            nvidia_smi: "/usr/bin/nvidia-smi".into(),
            nvml_lib: "libnvidia-ml.so.1".into(),
        }
    }
}

fn parse_num<T: std::str::FromStr>(key: &str, v: Option<String>, default: T) -> Result<T, String> {
    match v {
        None => Ok(default),
        Some(s) => s.trim().parse::<T>().map_err(|_| format!("GOV_{key}: cannot parse {s:?}")),
    }
}

/// `min,max` in MHz with min <= max (Python `_valid_clocks`).
pub fn valid_clocks(s: &str) -> bool {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() != 2 || parts.iter().any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit())) {
        return false;
    }
    match (parts[0].parse::<u64>(), parts[1].parse::<u64>()) {
        (Ok(a), Ok(b)) => a <= b,
        _ => false,
    }
}

impl Config {
    pub fn is_master(&self) -> bool {
        self.role == "master"
    }

    pub fn from_env() -> Result<Self, String> {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    /// Build from any `GOV_*` lookup (the process environment, or a map in tests).
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Result<Self, String> {
        let d = Config::default();
        let g = |k: &str| get(&format!("GOV_{k}"));
        let s = |k: &str, def: &str| g(k).unwrap_or_else(|| def.to_string()).trim().to_string();
        let c = Config {
            role: s("ROLE", &d.role).to_lowercase(),
            listen: s("LISTEN", &d.listen),
            peers: g("PEERS").unwrap_or_default().split(',').map(str::trim).filter(|p| !p.is_empty()).map(String::from).collect(),
            master: s("MASTER", ""),
            token: s("TOKEN", ""),
            poll_s: parse_num("POLL_S", g("POLL_S"), d.poll_s)?,
            idle_after_s: parse_num("IDLE_AFTER_S", g("IDLE_AFTER_S"), d.idle_after_s)?,
            active_util_pct: parse_num("ACTIVE_UTIL_PCT", g("ACTIVE_UTIL_PCT"), d.active_util_pct)?,
            idle_clocks: s("IDLE_CLOCKS", &d.idle_clocks),
            active_clocks: s("ACTIVE_CLOCKS", &d.active_clocks),
            watchdog_s: parse_num("WATCHDOG_S", g("WATCHDOG_S"), d.watchdog_s)?,
            power_ok_w: parse_num("POWER_OK_W", g("POWER_OK_W"), d.power_ok_w)?,
            busy_min_clock_mhz: parse_num("BUSY_MIN_CLOCK_MHZ", g("BUSY_MIN_CLOCK_MHZ"), d.busy_min_clock_mhz)?,
            busy_util_pct: parse_num("BUSY_UTIL_PCT", g("BUSY_UTIL_PCT"), d.busy_util_pct)?,
            busy_samples: parse_num("BUSY_SAMPLES", g("BUSY_SAMPLES"), d.busy_samples)?,
            alarm_repeat_s: parse_num("ALARM_REPEAT_S", g("ALARM_REPEAT_S"), d.alarm_repeat_s)?,
            alert_cmd: g("ALERT_CMD").unwrap_or_default(),
            csv_path: s("LOG_CSV", ""),
            csv_every_s: parse_num("CSV_EVERY_S", g("CSV_EVERY_S"), d.csv_every_s)?,
            csv_heartbeat_s: parse_num("CSV_HEARTBEAT_S", g("CSV_HEARTBEAT_S"), d.csv_heartbeat_s)?,
            csv_clock_delta_mhz: parse_num("CSV_CLOCK_DELTA_MHZ", g("CSV_CLOCK_DELTA_MHZ"), d.csv_clock_delta_mhz)?,
            csv_power_delta_w: parse_num("CSV_POWER_DELTA_W", g("CSV_POWER_DELTA_W"), d.csv_power_delta_w)?,
            csv_util_delta_pct: parse_num("CSV_UTIL_DELTA_PCT", g("CSV_UTIL_DELTA_PCT"), d.csv_util_delta_pct)?,
            csv_temp_delta_c: parse_num("CSV_TEMP_DELTA_C", g("CSV_TEMP_DELTA_C"), d.csv_temp_delta_c)?,
            dry_run: !matches!(s("DRY_RUN", "0").to_lowercase().as_str(), "" | "0" | "false" | "no"),
            apply_fail_limit: parse_num("APPLY_FAIL_LIMIT", g("APPLY_FAIL_LIMIT"), d.apply_fail_limit)?,
            sampler: s("SAMPLER", &d.sampler).to_lowercase(),
            nvidia_smi: s("NVIDIA_SMI", &d.nvidia_smi),
            nvml_lib: s("NVML_LIB", &d.nvml_lib),
        };
        if c.role != "master" && c.role != "worker" {
            return Err(format!("GOV_ROLE must be master or worker, got {:?}", c.role));
        }
        if c.role == "worker" && c.master.is_empty() {
            return Err("worker needs GOV_MASTER=<master ip>".into());
        }
        for clocks in [&c.idle_clocks, &c.active_clocks] {
            if !clocks.is_empty() && !valid_clocks(clocks) {
                return Err(format!("bad clocks spec {clocks:?}, want min,max in MHz"));
            }
        }
        if !matches!(c.sampler.as_str(), "auto" | "nvml" | "smi") {
            return Err(format!("GOV_SAMPLER must be auto, nvml or smi, got {:?}", c.sampler));
        }
        if !(c.poll_s > 0.0) {
            return Err(format!("GOV_POLL_S must be > 0, got {}", c.poll_s));
        }
        Ok(c)
    }
}
