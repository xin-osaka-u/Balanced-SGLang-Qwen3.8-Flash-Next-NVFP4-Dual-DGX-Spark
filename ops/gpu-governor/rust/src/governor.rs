// SPDX-License-Identifier: Apache-2.0
//! The state machine shared by both roles, plus the change-driven sample CSV.
//! A line-by-line port of `Governor` in `../gpu_governor.py`; the sampler, the clock applier and the
//! clock source are injectable so the tests run without a GPU.

use serde_json::{json, Map, Value};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::config::Config;
use crate::sample::Sample;
use crate::sys::{local_stamp, nodename};
use crate::{debug, error, info, warning};

pub type Sampler = Box<dyn Fn() -> Sample + Send + Sync>;
pub type Applier = Box<dyn Fn(&[String], bool) -> bool + Send + Sync>;
pub type Clock = Box<dyn Fn() -> f64 + Send + Sync>;

/// Lock, and keep going if another thread panicked while holding the lock: the governor must
/// still be able to release the clocks.
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What we last applied. `Released` = `-rgc` done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Released,
    Active,
    Idle,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Released => "released",
            Mode::Active => "active",
            Mode::Idle => "idle",
        }
    }
}

pub const CSV_HEADER: &str = "ts,iso,role,mode,clock_mhz,power_w,temp_c,util_pct,pstate,event_reasons,idle_s,alarm";
const CSV_MAX_BYTES: u64 = 20 << 20;
const CSV_BACKUPS: u32 = 5;

/// Append-only CSV with the Python RotatingFileHandler's policy (20 MB x 5 backups).
/// Unlike the Python version, every rotated file starts with the header.
struct CsvLog {
    path: String,
    file: File,
    size: u64,
}

impl CsvLog {
    fn open(path: &str) -> std::io::Result<CsvLog> {
        if let Some(dir) = Path::new(path).parent() {
            if !dir.as_os_str().is_empty() {
                fs::create_dir_all(dir)?;
            }
        }
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let size = file.metadata()?.len();
        let mut log = CsvLog { path: path.to_string(), file, size };
        if size == 0 {
            log.append(CSV_HEADER)?;
        }
        Ok(log)
    }

    fn append(&mut self, line: &str) -> std::io::Result<()> {
        let data = format!("{line}\n");
        self.file.write_all(data.as_bytes())?;
        self.size += data.len() as u64;
        Ok(())
    }

    fn rotate(&mut self) -> std::io::Result<()> {
        for i in (1..CSV_BACKUPS).rev() {
            let src = format!("{}.{}", self.path, i);
            let dst = format!("{}.{}", self.path, i + 1);
            if Path::new(&src).exists() {
                let _ = fs::remove_file(&dst);
                fs::rename(&src, &dst)?;
            }
        }
        let first = format!("{}.1", self.path);
        if Path::new(&self.path).exists() {
            let _ = fs::remove_file(&first);
            fs::rename(&self.path, &first)?;
        }
        self.file = OpenOptions::new().create(true).append(true).open(&self.path)?;
        self.size = 0;
        self.append(CSV_HEADER)
    }

    fn write_row(&mut self, line: &str) {
        if self.size + line.len() as u64 + 1 >= CSV_MAX_BYTES {
            if let Err(e) = self.rotate() {
                error!("csv rotate failed: {}; reopening {}", e, self.path);
                match OpenOptions::new().create(true).append(true).open(&self.path) {
                    Ok(f) => {
                        self.size = f.metadata().map(|m| m.len()).unwrap_or(0);
                        self.file = f;
                    }
                    Err(e) => error!("csv reopen failed: {}", e),
                }
            }
        }
        if let Err(e) = self.append(line) {
            error!("csv write failed: {}", e);
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct CsvKey {
    mode: Mode,
    ok: bool,
    pstate: String,
    event_reasons: String,
    alarm: String,
}

struct State {
    mode: Mode,
    applied_ok: bool,
    apply_failures: i64,
    last_activity: f64,
    last_sample: Option<Sample>,
    last_master_contact: Option<f64>,
    master_mode: String,
    peer_status: Map<String, Value>,
    busy_streak: i64,
    released_at: f64,
    alarm: String,
    alarm_at: f64,
    transitions: i64,
    started: f64,
    csv_last: f64,
    csv_written: f64,
    csv_prev_key: Option<CsvKey>,
    csv_prev_sample: Option<Sample>,
    csv: Option<CsvLog>,
}

pub struct Governor {
    pub cfg: Config,
    /// Shown in /status ("nvml", "nvidia-smi", or "custom" in tests).
    pub sampler_name: String,
    sampler: Sampler,
    applier: Applier,
    clock: Clock,
    state: Mutex<State>,
    /// Serialises clock changes (the poll loop and the HTTP thread both change modes).
    apply_lock: Mutex<()>,
    /// Set at shutdown: from then on only `release` may touch the clocks.
    stopping: AtomicBool,
    /// Alert commands started (each ALARM log line); for tests and /status.
    alerts: AtomicU64,
}

/// An alarm's identity without its live numbers: "GPU busy (91% util) but clock 611 MHz" and
/// "GPU busy (88% util) but clock 608 MHz" are the same alarm. The Python version compared the full
/// text, so a latched GPU re-ran the alert command every poll and ALARM_REPEAT_S never applied.
pub fn alarm_kind(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len());
    let mut in_num = false;
    for ch in msg.chars() {
        if ch.is_ascii_digit() || (in_num && ch == '.') {
            if !in_num {
                out.push('#');
                in_num = true;
            }
        } else {
            in_num = false;
            out.push(ch);
        }
    }
    out
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map_or(false, |x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

impl Governor {
    pub fn new(cfg: Config, sampler: Sampler, applier: Applier, clock: Clock) -> std::io::Result<Governor> {
        let t = clock();
        let csv = if cfg.csv_path.is_empty() { None } else { Some(CsvLog::open(&cfg.csv_path)?) };
        let state = State {
            mode: Mode::Released,
            applied_ok: true,
            apply_failures: 0,
            last_activity: t,
            last_sample: None,
            last_master_contact: if cfg.is_master() { None } else { Some(t) },
            master_mode: String::new(),
            peer_status: Map::new(),
            busy_streak: 0,
            released_at: t,
            alarm: String::new(),
            alarm_at: 0.0,
            transitions: 0,
            started: t,
            csv_last: 0.0,
            csv_written: 0.0,
            csv_prev_key: None,
            csv_prev_sample: None,
            csv,
        };
        Ok(Governor {
            cfg,
            sampler_name: "custom".into(),
            sampler,
            applier,
            clock,
            state: Mutex::new(state),
            apply_lock: Mutex::new(()),
            stopping: AtomicBool::new(false),
            alerts: AtomicU64::new(0),
        })
    }

    pub fn now(&self) -> f64 {
        (self.clock)()
    }

    // ---- read-only accessors (status, tests)
    pub fn mode(&self) -> Mode {
        lock(&self.state).mode
    }
    pub fn alarm(&self) -> String {
        lock(&self.state).alarm.clone()
    }
    pub fn applied_ok(&self) -> bool {
        lock(&self.state).applied_ok
    }
    pub fn transitions(&self) -> i64 {
        lock(&self.state).transitions
    }
    pub fn idle_seconds(&self) -> f64 {
        let last = lock(&self.state).last_activity;
        self.now() - last
    }
    pub fn alerts_fired(&self) -> u64 {
        self.alerts.load(Ordering::SeqCst)
    }
    /// From now on mode changes are refused; only `release` still applies. Waits for a clock change
    /// in progress (on the HTTP thread) to finish first.
    pub fn begin_shutdown(&self) {
        let _g = lock(&self.apply_lock);
        self.stopping.store(true, Ordering::SeqCst);
    }
    /// Overwrite the mode without touching the clocks (tests, and the master's final push).
    pub fn force_mode(&self, mode: Mode) {
        lock(&self.state).mode = mode;
    }

    // ---- clock control
    /// Set the clocks for `mode`. The caller holds `apply_lock`.
    fn apply_locked(&self, mode: Mode) {
        let (args, mode): (Vec<String>, Mode) = match mode {
            Mode::Idle => (vec!["-lgc".into(), self.cfg.idle_clocks.clone()], Mode::Idle),
            Mode::Active if !self.cfg.active_clocks.is_empty() => {
                (vec!["-lgc".into(), self.cfg.active_clocks.clone()], Mode::Active)
            }
            Mode::Active => (vec!["-rgc".into()], Mode::Active),
            Mode::Released => (vec!["-rgc".into()], Mode::Released),
        };
        let ok = (self.applier)(&args, self.cfg.dry_run);
        let mut fail_safe = false;
        {
            let mut st = lock(&self.state);
            let prev = st.mode;
            if ok {
                st.apply_failures = 0;
                st.applied_ok = true;
                if st.alarm.starts_with("nvidia-smi") {
                    st.alarm.clear();
                }
                st.mode = mode;
                if mode != Mode::Idle {
                    st.released_at = self.now();
                    st.busy_streak = 0;
                }
                if prev != mode {
                    st.transitions += 1;
                    info!("mode {} -> {}", prev.as_str(), mode.as_str());
                    self.csv_row_locked(&mut st, true);
                }
            } else {
                st.apply_failures += 1;
                st.applied_ok = false;
                if st.apply_failures >= self.cfg.apply_fail_limit {
                    let msg = format!("nvidia-smi {} keeps failing; fail-safe, clocks released", args.join(" "));
                    self.raise_alarm_locked(&mut st, &msg);
                    fail_safe = !(args.len() == 1 && args[0] == "-rgc");
                }
            }
        }
        if fail_safe {
            (self.applier)(&["-rgc".to_string()], self.cfg.dry_run);
            lock(&self.state).mode = Mode::Released;
        }
    }

    pub fn release(&self, why: &str) {
        let _g = lock(&self.apply_lock);
        info!("release clocks ({})", why);
        self.apply_locked(Mode::Released);
    }

    pub fn set_mode(&self, mode: Mode, why: &str) {
        self.set_mode_when(mode, why, |_, _| true);
    }

    /// `set_mode`, but only if `cond(state, now)` still holds once the clock lock is held, so a
    /// `/wake` that lands between the poll's decision and the clock change is not overridden.
    fn set_mode_when(&self, mode: Mode, why: &str, cond: impl Fn(&State, f64) -> bool) {
        let _g = lock(&self.apply_lock);
        if self.stopping.load(Ordering::SeqCst) {
            debug!("ignoring set {} ({}): shutting down", mode.as_str(), why);
            return;
        }
        let cur = {
            let st = lock(&self.state);
            if !cond(&st, self.now()) {
                return;
            }
            st.mode
        };
        if mode == Mode::Active && matches!(cur, Mode::Active | Mode::Released) && self.cfg.active_clocks.is_empty() {
            return; // already unlocked
        }
        if mode == cur {
            return;
        }
        info!("set {} ({})", mode.as_str(), why);
        self.apply_locked(mode);
    }

    // ---- sampling + decisions
    pub fn poll(&self) -> Sample {
        let s = (self.sampler)();
        {
            let mut st = lock(&self.state);
            let now = self.now();
            if s.ok && s.util_pct >= self.cfg.active_util_pct {
                st.last_activity = now;
            }
            if !s.ok {
                warning!("sample failed: {}", s.error);
            }
            st.last_sample = Some(s.clone());
        }
        self.self_check(&s);
        if self.cfg.is_master() {
            self.decide();
        } else {
            self.watchdog();
        }
        self.csv_row(false);
        s
    }

    pub fn note_activity(&self, source: &str) {
        lock(&self.state).last_activity = self.now();
        if self.cfg.is_master() {
            self.set_mode(Mode::Active, &format!("wake from {source}"));
        }
    }

    fn decide(&self) {
        let idle = self.idle_seconds();
        let mode = self.mode();
        if mode != Mode::Active && idle < self.cfg.poll_s * 1.5 {
            self.set_mode(Mode::Active, "activity"); // no-op when released and no active cap
        } else if mode != Mode::Idle && idle >= self.cfg.idle_after_s {
            let after = self.cfg.idle_after_s;
            self.set_mode_when(Mode::Idle, &format!("idle {:.0}s", idle), |st, now| now - st.last_activity >= after);
        }
    }

    fn watchdog(&self) {
        let (silent, mode) = {
            let st = lock(&self.state);
            (self.now() - st.last_master_contact.unwrap_or(0.0), st.mode)
        };
        if silent > self.cfg.watchdog_s && mode == Mode::Idle {
            self.raise_alarm(&format!("no heartbeat from master for {:.0}s; released clocks", silent));
            self.release("watchdog");
        }
    }

    /// A busy GPU must run at a real clock (and, if configured, draw real power) once the cap is released.
    fn self_check(&self, s: &Sample) {
        if !s.ok {
            return;
        }
        let c = &self.cfg;
        let (trip, clear) = {
            let mut st = lock(&self.state);
            let busy = s.util_pct >= c.busy_util_pct;
            st.busy_streak = if busy { st.busy_streak + 1 } else { 0 };
            let settled = st.mode != Mode::Idle && (self.now() - st.released_at) >= 2.0 * c.poll_s;
            let low_clock = c.busy_min_clock_mhz > 0 && s.clock_mhz >= 0 && s.clock_mhz < c.busy_min_clock_mhz;
            let low_power = c.power_ok_w > 0.0 && s.power_w >= 0.0 && s.power_w < c.power_ok_w;
            let trip = settled && st.busy_streak >= c.busy_samples && (low_clock || low_power);
            let clear = settled && busy && !(low_clock || low_power) && st.alarm.starts_with("GPU busy");
            (trip, clear)
        };
        if trip {
            self.raise_alarm(&format!(
                "GPU busy ({}% util) but clock {} MHz (< {}) / {:.1} W: cap not released or EC clock latch; \
                 power-drain the node if nvidia-smi -rgc does not help",
                s.util_pct, s.clock_mhz, c.busy_min_clock_mhz, s.power_w
            ));
        } else if clear {
            lock(&self.state).alarm.clear();
            info!("self-check: {} MHz / {:.1} W under load, alarm cleared", s.clock_mhz, s.power_w);
        }
    }

    fn raise_alarm(&self, msg: &str) {
        let mut st = lock(&self.state);
        self.raise_alarm_locked(&mut st, msg);
    }

    fn raise_alarm_locked(&self, st: &mut State, msg: &str) {
        let now = self.now();
        let repeat = (now - st.alarm_at) >= self.cfg.alarm_repeat_s || alarm_kind(&st.alarm) != alarm_kind(msg);
        st.alarm = msg.to_string();
        if !repeat {
            return;
        }
        st.alarm_at = now;
        self.alerts.fetch_add(1, Ordering::SeqCst);
        error!("ALARM: {}", msg);
        if !self.cfg.alert_cmd.is_empty() {
            let text = format!("[{} gpu-governor] {}", nodename(), msg);
            match std::process::Command::new("/bin/sh")
                .arg("-c")
                .arg(&self.cfg.alert_cmd)
                .env("GOV_ALERT_MSG", text)
                .stdin(std::process::Stdio::null())
                .spawn()
            {
                Ok(mut child) => {
                    // reap it so it does not linger as a zombie
                    std::thread::spawn(move || {
                        let _ = child.wait();
                    });
                }
                Err(e) => error!("alert command failed: {}", e),
            }
        }
    }

    // ---- worker side of the protocol
    pub fn receive_master(&self, body: &Value) -> Value {
        let want = body.get("mode").and_then(Value::as_str).unwrap_or("").to_string();
        {
            let mut st = lock(&self.state);
            let now = self.now();
            st.last_master_contact = Some(now);
            st.master_mode = want.clone();
            if st.alarm.starts_with("no heartbeat") {
                st.alarm.clear();
                info!("master heartbeat is back, alarm cleared");
            }
            if want == "active" && truthy(body.get("activity")) {
                st.last_activity = now;
            }
        }
        match want.as_str() {
            "idle" => self.set_mode(Mode::Idle, "master"),
            "active" => self.set_mode(Mode::Active, "master"),
            _ => {}
        }
        self.status()
    }

    // ---- master side of the protocol
    /// The heartbeat the master posts to every peer.
    pub fn heartbeat_body(&self) -> Value {
        let st = lock(&self.state);
        let now = self.now();
        json!({
            "mode": if st.mode == Mode::Idle { "idle" } else { "active" },
            "activity": (now - st.last_activity) < self.cfg.poll_s * 1.5,
            "ts": now,
            "from": nodename(),
        })
    }

    pub fn record_peer(&self, peer: &str, mut status: Value) {
        if !status.is_object() {
            status = json!({});
        }
        status["reachable"] = json!(true);
        status["seen"] = json!(self.now());
        lock(&self.state).peer_status.insert(peer.to_string(), status);
    }

    pub fn record_peer_error(&self, peer: &str, err: &str) {
        let mut st = lock(&self.state);
        let seen = st.peer_status.get(peer).and_then(|p| p.get("seen")).cloned().unwrap_or(Value::Null);
        let err: String = err.chars().take(120).collect();
        st.peer_status.insert(peer.to_string(), json!({"reachable": false, "error": err, "seen": seen}));
    }

    // ---- reporting
    pub fn status(&self) -> Value {
        let st = lock(&self.state);
        let now = self.now();
        json!({
            "host": nodename(),
            "role": self.cfg.role,
            "mode": st.mode.as_str(),
            "applied_ok": st.applied_ok,
            "dry_run": self.cfg.dry_run,
            "idle_s": round1(now - st.last_activity),
            "idle_after_s": self.cfg.idle_after_s,
            "idle_clocks": self.cfg.idle_clocks,
            "active_clocks": if self.cfg.active_clocks.is_empty() { "-rgc" } else { self.cfg.active_clocks.as_str() },
            "sample": st.last_sample,
            // NVML extras for dashboards: memory utilization, SM clocks, power limit, GPU processes
            "gpu": st.last_sample.as_ref().and_then(|s| s.detail.as_ref()).map(|d| {
                let mut d = d.clone();
                d["ts"] = json!(st.last_sample.as_ref().map(|s| s.ts));
                d
            }),
            "master_mode": st.master_mode,
            "master_silent_s": st.last_master_contact.map(|t| round1(now - t)),
            "peers": st.peer_status,
            "alarm": st.alarm,
            "transitions": st.transitions,
            "uptime_s": (now - st.started).round() as i64,
            "impl": "rust",
            "version": env!("CARGO_PKG_VERSION"),
            "sampler": self.sampler_name,
        })
    }

    /// (`/health` ok, alarm text)
    pub fn health(&self) -> (bool, String) {
        let st = lock(&self.state);
        (st.applied_ok && st.alarm.is_empty(), st.alarm.clone())
    }

    // ---- change-driven sample CSV
    fn csv_worth_writing(&self, st: &State, s: Option<&Sample>, key: &CsvKey, now: f64) -> bool {
        let c = &self.cfg;
        if st.csv_prev_key.as_ref() != Some(key) {
            return true;
        }
        if c.csv_heartbeat_s <= 0.0 || now - st.csv_written >= c.csv_heartbeat_s {
            return true;
        }
        let (Some(s), Some(p)) = (s, st.csv_prev_sample.as_ref()) else { return false };
        if !(s.ok && p.ok) {
            return false; // ok-state changes are part of the key
        }
        (s.clock_mhz - p.clock_mhz).abs() >= c.csv_clock_delta_mhz
            || (s.power_w - p.power_w).abs() >= c.csv_power_delta_w
            || (s.util_pct - p.util_pct).abs() >= c.csv_util_delta_pct
            || (s.temp_c - p.temp_c).abs() >= c.csv_temp_delta_c
    }

    fn csv_row(&self, force: bool) {
        let mut st = lock(&self.state);
        self.csv_row_locked(&mut st, force);
    }

    fn csv_row_locked(&self, st: &mut State, force: bool) {
        if st.csv.is_none() {
            return;
        }
        let now = self.now();
        if !force && now - st.csv_last < self.cfg.csv_every_s {
            return;
        }
        st.csv_last = now;
        let s = st.last_sample.clone();
        let ok = s.as_ref().map_or(false, |s| s.ok);
        let key = CsvKey {
            mode: st.mode,
            ok,
            pstate: if ok { s.as_ref().map(|s| s.pstate.clone()).unwrap_or_default() } else { String::new() },
            event_reasons: if ok { s.as_ref().map(|s| s.event_reasons.clone()).unwrap_or_default() } else { String::new() },
            alarm: st.alarm.clone(),
        };
        if !force && !self.csv_worth_writing(st, s.as_ref(), &key, now) {
            return;
        }
        st.csv_written = now;
        st.csv_prev_key = Some(key);
        st.csv_prev_sample = s.clone();
        let mut row = vec![format!("{:.0}", now), local_stamp(now, 'T'), self.cfg.role.clone(), st.mode.as_str().to_string()];
        match &s {
            Some(s) if s.ok => row.extend([
                s.clock_mhz.to_string(),
                format!("{:.2}", s.power_w),
                format!("{:.0}", s.temp_c),
                s.util_pct.to_string(),
                s.pstate.clone(),
                s.event_reasons.clone(),
            ]),
            _ => row.extend(std::iter::repeat(String::new()).take(6)),
        }
        row.push(format!("{:.0}", now - st.last_activity));
        row.push(st.alarm.replace(',', ";").chars().take(80).collect());
        let line = row.join(",");
        if let Some(csv) = st.csv.as_mut() {
            csv.write_row(&line);
        }
    }
}
