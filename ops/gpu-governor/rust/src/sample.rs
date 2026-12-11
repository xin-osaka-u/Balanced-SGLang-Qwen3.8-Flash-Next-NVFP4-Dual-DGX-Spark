// SPDX-License-Identifier: Apache-2.0
//! One GPU sample, and the `nvidia-smi` paths: sampling (fallback only) and clock control.

use serde::Serialize;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use crate::{error, info};

pub const QUERY_FIELDS: &str = "clocks.gr,power.draw,temperature.gpu,utilization.gpu,pstate,clocks_event_reasons.active";

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Sample {
    pub ts: f64,
    pub clock_mhz: i64,
    pub power_w: f64,
    pub temp_c: f64,
    pub util_pct: i64,
    pub pstate: String,
    pub event_reasons: String,
    pub ok: bool,
    pub error: String,
    /// Extra GPU detail for dashboards (NVML only); shown as `gpu` in /status, not in `sample` or the CSV.
    #[serde(skip)]
    pub detail: Option<serde_json::Value>,
}

impl Sample {
    pub fn failed(ts: f64, msg: impl Into<String>) -> Self {
        Sample {
            ts,
            clock_mhz: -1,
            power_w: -1.0,
            temp_c: -1.0,
            util_pct: -1,
            pstate: "?".into(),
            event_reasons: "?".into(),
            ok: false,
            error: msg.into(),
            detail: None,
        }
    }
}

pub struct RunOutput {
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

/// Run a command with a wall-clock timeout; the child is killed when it runs over.
pub fn run_with_timeout(cmd: &str, args: &[&str], timeout: Duration) -> Result<RunOutput, String> {
    let child = Command::new(cmd)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let pid = child.id() as libc::pid_t;
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(child.wait_with_output());
    });
    let out = match rx.recv_timeout(timeout) {
        Ok(r) => r,
        Err(_) => {
            unsafe { libc::kill(pid, libc::SIGKILL) };
            let _ = rx.recv();
            return Err(format!("timed out after {} seconds", timeout.as_secs()));
        }
    }
    .map_err(|e| e.to_string())?;
    Ok(RunOutput {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}

fn truncate(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Parse one `nvidia-smi --query-gpu=QUERY_FIELDS --format=csv,noheader,nounits` line.
pub fn parse_smi_line(ts: f64, stdout: &str) -> Sample {
    let line = stdout.trim().lines().next().unwrap_or("");
    let parts: Vec<&str> = if line.is_empty() { Vec::new() } else { line.split(',').map(str::trim).collect() };
    if parts.len() < 6 {
        return Sample::failed(ts, format!("unexpected nvidia-smi output: {}", truncate(stdout.trim(), 200)));
    }
    Sample {
        ts,
        clock_mhz: parts[0].parse().unwrap_or(-1),
        power_w: parts[1].parse().unwrap_or(-1.0),
        temp_c: parts[2].parse().unwrap_or(-1.0),
        util_pct: parts[3].parse().unwrap_or(-1),
        pstate: parts[4].to_string(),
        event_reasons: parts[5].to_string(),
        ok: true,
        error: String::new(),
        detail: None,
    }
}

/// The Python version's sampler: one `nvidia-smi` process per call.
pub fn smi_sample(nvidia_smi: &str, ts: f64) -> Sample {
    let query = format!("--query-gpu={QUERY_FIELDS}");
    match run_with_timeout(nvidia_smi, &[&query, "--format=csv,noheader,nounits"], Duration::from_secs(10)) {
        Err(e) => Sample::failed(ts, format!("nvidia-smi: {e}")),
        Ok(o) if o.code != Some(0) => Sample::failed(
            ts,
            format!("nvidia-smi rc={}: {}", o.code.unwrap_or(-1), truncate(o.stderr.trim(), 200)),
        ),
        Ok(o) => parse_smi_line(ts, &o.stdout),
    }
}

/// Run `nvidia-smi <args>` (clock control); true on success. Same logging as the Python version.
pub fn smi_apply(nvidia_smi: &str, args: &[String], dry_run: bool) -> bool {
    let shown = format!("{} {}", nvidia_smi, args.join(" "));
    if dry_run {
        info!("DRY RUN: would run {}", shown);
        return true;
    }
    let argv: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = match run_with_timeout(nvidia_smi, &argv, Duration::from_secs(20)) {
        Ok(o) => o,
        Err(e) => {
            error!("{} failed: {}", shown, e);
            return false;
        }
    };
    let msg = truncate(&format!("{}{}", out.stdout, out.stderr).trim().replace('\n', " | "), 300);
    if out.code != Some(0) {
        error!("{} rc={}: {}", shown, out.code.unwrap_or(-1), msg);
        return false;
    }
    info!("{}: {}", args.join(" "), if msg.is_empty() { "ok" } else { msg.as_str() });
    true
}

/// Run `inner` on its own thread and give up after `timeout`, so a hung driver call cannot stall
/// the poll loop (which also runs the worker watchdog and the master's decisions). nvidia-smi gets
/// the same protection from its process timeout. While a timed-out call is still stuck, later calls
/// fail at once instead of queueing behind it.
pub fn with_deadline(inner: Box<dyn Fn() -> Sample + Send + Sync>, timeout: Duration, label: &'static str) -> Box<dyn Fn() -> Sample + Send + Sync> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    let (req_tx, req_rx) = mpsc::channel::<mpsc::Sender<Sample>>();
    let busy = Arc::new(AtomicBool::new(false));
    let busy_w = busy.clone();
    let spawned = std::thread::Builder::new().name(format!("{label}-sampler")).spawn(move || {
        for reply in req_rx {
            let s = inner();
            busy_w.store(false, Ordering::SeqCst);
            let _ = reply.send(s);
        }
    });
    if let Err(e) = spawned {
        let msg = format!("{label}: cannot start sampler thread: {e}");
        return Box::new(move || Sample::failed(crate::sys::wall_now(), msg.clone()));
    }
    let req_tx = Mutex::new(req_tx);
    Box::new(move || {
        let now = crate::sys::wall_now();
        if busy.swap(true, Ordering::SeqCst) {
            return Sample::failed(now, format!("{label}: previous sample still stuck in the driver"));
        }
        let (tx, rx) = mpsc::channel();
        if crate::governor::lock(&req_tx).send(tx).is_err() {
            busy.store(false, Ordering::SeqCst);
            return Sample::failed(now, format!("{label}: sampler thread is gone"));
        }
        match rx.recv_timeout(timeout) {
            Ok(s) => s,
            Err(_) => Sample::failed(now, format!("{label}: no answer within {} s", timeout.as_secs())),
        }
    })
}
