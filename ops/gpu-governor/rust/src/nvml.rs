// SPDX-License-Identifier: Apache-2.0
//! The 2 s sample through NVML, without starting a process.
//!
//! `libnvidia-ml.so.1` is opened at runtime (dlopen), so the binary builds anywhere and the
//! governor still starts (on the `nvidia-smi` sampler) if the library is missing. Fields map 1:1 to
//! the `nvidia-smi --query-gpu` fields the Python version reads:
//!
//! | nvidia-smi field              | NVML call                                     |
//! |-------------------------------|-----------------------------------------------|
//! | clocks.gr                     | nvmlDeviceGetClockInfo(NVML_CLOCK_GRAPHICS)   |
//! | power.draw                    | nvmlDeviceGetPowerUsage (mW)                  |
//! | temperature.gpu               | nvmlDeviceGetTemperature(NVML_TEMPERATURE_GPU)|
//! | utilization.gpu               | nvmlDeviceGetUtilizationRates().gpu           |
//! | pstate                        | nvmlDeviceGetPerformanceState                 |
//! | clocks_event_reasons.active   | nvmlDeviceGetCurrentClocksEventReasons        |
//!
//! A field the driver does not support reads as N/A (-1 / "[N/A]"), as `nvidia-smi` prints it.
//! Any other error fails the whole sample; after 3 failed samples in a row the NVML session is
//! re-initialised (driver reload, GPU reset).

use libloading::Library;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_uint, c_ulonglong, c_void};
use std::sync::Mutex;

use crate::governor::lock;
use crate::sample::Sample;
use crate::warning;

type Ret = c_int;
type Device = *mut c_void;

const NVML_SUCCESS: Ret = 0;
const NVML_ERROR_NOT_SUPPORTED: Ret = 3;
const NVML_ERROR_NO_PERMISSION: Ret = 4;
const NVML_ERROR_NO_DATA: Ret = 21;
const NVML_ERROR_INSUFFICIENT_SIZE: Ret = 7;
const NVML_CLOCK_GRAPHICS: c_int = 0;
const NVML_CLOCK_SM: c_int = 1;
const NVML_VALUE_NOT_AVAILABLE: c_ulonglong = c_ulonglong::MAX;
/// Dashboard extras that change slowly: the process list (as often as the old nvidia-smi
/// --query-compute-apps cache), and the max clock / power limit.
const PROCS_TTL_S: f64 = 10.0;
const STATIC_TTL_S: f64 = 600.0;
const NVML_TEMPERATURE_GPU: c_int = 0;
const NVML_PSTATE_UNKNOWN: c_int = 32;
const REINIT_AFTER: u32 = 3;

#[repr(C)]
#[derive(Default)]
struct Utilization {
    gpu: c_uint,
    memory: c_uint,
}

/// nvmlProcessInfo_t (the v2 layout the _v3 call fills).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ProcessInfo {
    pid: c_uint,
    used_gpu_memory: c_ulonglong,
    gpu_instance_id: c_uint,
    compute_instance_id: c_uint,
}

struct Handle(Device);
// The handle is an opaque driver token; NVML calls are thread-safe.
unsafe impl Send for Handle {}

struct Inner {
    dev: Option<Handle>,
    failures: u32,
    procs: Option<(f64, serde_json::Value)>,
    statics: Option<(f64, serde_json::Value, serde_json::Value)>, // (ts, sm_clock_max_mhz, power_limit_w)
}

pub struct Nvml {
    _lib: Library,
    init: unsafe extern "C" fn() -> Ret,
    shutdown: unsafe extern "C" fn() -> Ret,
    handle_by_index: unsafe extern "C" fn(c_uint, *mut Device) -> Ret,
    clock_info: unsafe extern "C" fn(Device, c_int, *mut c_uint) -> Ret,
    power_usage: unsafe extern "C" fn(Device, *mut c_uint) -> Ret,
    temperature: unsafe extern "C" fn(Device, c_int, *mut c_uint) -> Ret,
    utilization: unsafe extern "C" fn(Device, *mut Utilization) -> Ret,
    pstate: unsafe extern "C" fn(Device, *mut c_int) -> Ret,
    event_reasons: Option<unsafe extern "C" fn(Device, *mut c_ulonglong) -> Ret>,
    error_string: unsafe extern "C" fn(Ret) -> *const c_char,
    driver_version: Option<unsafe extern "C" fn(*mut c_char, c_uint) -> Ret>,
    max_clock_info: Option<unsafe extern "C" fn(Device, c_int, *mut c_uint) -> Ret>,
    power_limit: Option<unsafe extern "C" fn(Device, *mut c_uint) -> Ret>,
    compute_procs: Option<unsafe extern "C" fn(Device, *mut c_uint, *mut ProcessInfo) -> Ret>,
    inner: Mutex<Inner>,
}

unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

unsafe fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, String> {
    lib.get::<T>(name)
        .map(|s| *s)
        .map_err(|e| format!("{}: {e}", String::from_utf8_lossy(&name[..name.len().saturating_sub(1)])))
}

/// Field errors gathered while reading one sample.
#[derive(Default)]
struct Errors {
    list: Vec<String>,
    util_failed: bool,
}

impl Nvml {
    /// Load the library, initialise NVML and take a handle to GPU 0.
    pub fn open(path: &str) -> Result<Nvml, String> {
        let lib = unsafe { Library::new(path) }.map_err(|e| format!("load {path}: {e}"))?;
        let n = unsafe {
            Nvml {
                init: sym(&lib, b"nvmlInit_v2\0")?,
                shutdown: sym(&lib, b"nvmlShutdown\0")?,
                handle_by_index: sym(&lib, b"nvmlDeviceGetHandleByIndex_v2\0")?,
                clock_info: sym(&lib, b"nvmlDeviceGetClockInfo\0")?,
                power_usage: sym(&lib, b"nvmlDeviceGetPowerUsage\0")?,
                temperature: sym(&lib, b"nvmlDeviceGetTemperature\0")?,
                utilization: sym(&lib, b"nvmlDeviceGetUtilizationRates\0")?,
                pstate: sym(&lib, b"nvmlDeviceGetPerformanceState\0")?,
                event_reasons: sym(&lib, b"nvmlDeviceGetCurrentClocksEventReasons\0")
                    .or_else(|_| sym(&lib, b"nvmlDeviceGetCurrentClocksThrottleReasons\0"))
                    .ok(),
                error_string: sym(&lib, b"nvmlErrorString\0")?,
                driver_version: sym(&lib, b"nvmlSystemGetDriverVersion\0").ok(),
                max_clock_info: sym(&lib, b"nvmlDeviceGetMaxClockInfo\0").ok(),
                power_limit: sym(&lib, b"nvmlDeviceGetPowerManagementLimit\0").ok(),
                compute_procs: sym(&lib, b"nvmlDeviceGetComputeRunningProcesses_v3\0").ok(),
                inner: Mutex::new(Inner { dev: None, failures: 0, procs: None, statics: None }),
                _lib: lib,
            }
        };
        {
            let mut inner = lock(&n.inner);
            n.connect(&mut inner)?;
        }
        Ok(n)
    }

    fn err(&self, what: &str, r: Ret) -> String {
        let p = unsafe { (self.error_string)(r) };
        let text = if p.is_null() { String::from("?") } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() };
        format!("nvml {what}: {text} ({r})")
    }

    fn connect(&self, inner: &mut Inner) -> Result<(), String> {
        let r = unsafe { (self.init)() };
        if r != NVML_SUCCESS {
            return Err(self.err("init", r));
        }
        let mut dev: Device = std::ptr::null_mut();
        let r = unsafe { (self.handle_by_index)(0, &mut dev) };
        if r != NVML_SUCCESS {
            unsafe { (self.shutdown)() };
            return Err(self.err("device 0", r));
        }
        inner.dev = Some(Handle(dev));
        inner.failures = 0;
        Ok(())
    }

    fn reconnect(&self, inner: &mut Inner) -> Result<(), String> {
        if inner.dev.take().is_some() {
            unsafe { (self.shutdown)() };
        }
        self.connect(inner)
    }

    pub fn driver_version(&self) -> String {
        let Some(f) = self.driver_version else { return String::from("?") };
        let mut buf = [0 as c_char; 96];
        if unsafe { f(buf.as_mut_ptr(), buf.len() as c_uint) } != NVML_SUCCESS {
            return String::from("?");
        }
        unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
    }

    /// Some(value), or None for a field the driver does not have (`[N/A]`) or that failed
    /// (`[Unknown Error]` in nvidia-smi); the failure is recorded in `errs`.
    fn field<T>(&self, errs: &mut Errors, what: &str, r: Ret, v: T) -> Result<T, bool> {
        match r {
            NVML_SUCCESS => Ok(v),
            NVML_ERROR_NOT_SUPPORTED | NVML_ERROR_NO_PERMISSION | NVML_ERROR_NO_DATA => Err(false),
            _ => {
                errs.list.push(self.err(what, r));
                Err(true)
            }
        }
    }

    fn text_na(failed: bool) -> String {
        String::from(if failed { "[Unknown Error]" } else { "[N/A]" })
    }

    /// Read the six fields. Like nvidia-smi, one failing field does not discard the others; the
    /// sample fails only when every field failed.
    fn read(&self, dev: Device, ts: f64) -> (Sample, Errors, Option<u32>) {
        let mut errs = Errors::default();
        let mut clock: c_uint = 0;
        let r = unsafe { (self.clock_info)(dev, NVML_CLOCK_GRAPHICS, &mut clock) };
        let clock_mhz = self.field(&mut errs, "clock", r, clock).map(|v| v as i64).unwrap_or(-1);
        let mut mw: c_uint = 0;
        let r = unsafe { (self.power_usage)(dev, &mut mw) };
        // nvidia-smi prints watts with two decimals
        let power_w = self.field(&mut errs, "power", r, mw).map(|v| (v as f64 / 10.0).round() / 100.0).unwrap_or(-1.0);
        let mut temp: c_uint = 0;
        let r = unsafe { (self.temperature)(dev, NVML_TEMPERATURE_GPU, &mut temp) };
        let temp_c = self.field(&mut errs, "temperature", r, temp).map(|v| v as f64).unwrap_or(-1.0);
        let mut util = Utilization::default();
        let r = unsafe { (self.utilization)(dev, &mut util) };
        let (util_pct, mem_util) = match self.field(&mut errs, "utilization", r, (util.gpu, util.memory)) {
            Ok((g, m)) => (g as i64, Some(m)),
            Err(failed) => {
                errs.util_failed = failed;
                (-1, None)
            }
        };
        let mut ps: c_int = NVML_PSTATE_UNKNOWN;
        let r = unsafe { (self.pstate)(dev, &mut ps) };
        let pstate = match self.field(&mut errs, "pstate", r, ps) {
            Ok(v) if (0..=15).contains(&v) => format!("P{v}"),
            Ok(_) => String::from("Unknown"),
            Err(failed) => Self::text_na(failed),
        };
        let event_reasons = match self.event_reasons {
            None => String::from("[N/A]"),
            Some(f) => {
                let mut mask: c_ulonglong = 0;
                let r = unsafe { f(dev, &mut mask) };
                match self.field(&mut errs, "clocks event reasons", r, mask) {
                    Ok(v) => format!("0x{v:016x}"),
                    Err(failed) => Self::text_na(failed),
                }
            }
        };
        let fields = if self.event_reasons.is_some() { 6 } else { 5 };
        if errs.list.len() >= fields {
            let msg = errs.list.join("; ");
            return (Sample::failed(ts, msg), errs, None);
        }
        let error = errs.list.join("; ");
        (Sample { ts, clock_mhz, power_w, temp_c, util_pct, pstate, event_reasons, ok: true, error, detail: None }, errs, mem_util)
    }

    /// Dashboard extras: memory utilization, SM clock and its maximum, power limit, GPU processes.
    /// Fields NVML cannot read are null; the dashboard then shows its own fallback.
    fn detail(&self, dev: Device, inner: &mut Inner, ts: f64, mem_util: Option<u32>) -> serde_json::Value {
        use serde_json::{json, Value};
        let mut sm: c_uint = 0;
        let sm_clock = if unsafe { (self.clock_info)(dev, NVML_CLOCK_SM, &mut sm) } == NVML_SUCCESS { json!(sm) } else { Value::Null };
        if inner.statics.as_ref().map_or(true, |(t, _, _)| ts - t >= STATIC_TTL_S) {
            let mut max: c_uint = 0;
            let max_sm = match self.max_clock_info {
                Some(f) if unsafe { f(dev, NVML_CLOCK_SM, &mut max) } == NVML_SUCCESS => json!(max),
                _ => Value::Null,
            };
            let mut mw: c_uint = 0;
            let limit = match self.power_limit {
                Some(f) if unsafe { f(dev, &mut mw) } == NVML_SUCCESS && mw > 0 => json!((mw as f64 / 10.0).round() / 100.0),
                _ => Value::Null, // N/A on GB10
            };
            inner.statics = Some((ts, max_sm, limit));
        }
        if inner.procs.as_ref().map_or(true, |(t, _)| ts - t >= PROCS_TTL_S) {
            let procs = self.processes(dev);
            inner.procs = Some((ts, procs));
        }
        let (procs_ts, procs) = inner.procs.clone().unwrap_or((ts, Value::Null));
        let (_, max_sm, limit) = inner.statics.clone().unwrap_or((ts, Value::Null, Value::Null));
        json!({
            "mem_util_pct": mem_util,
            "sm_clock_mhz": sm_clock,
            "sm_clock_max_mhz": max_sm,
            "power_limit_w": limit,
            "processes": procs,
            "processes_ts": procs_ts,
        })
    }

    /// Like `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory`: name is argv[0]
    /// from /proc (SGLang's workers set it to e.g. `sglang::scheduler_TP0`), memory in MiB.
    fn processes(&self, dev: Device) -> serde_json::Value {
        use serde_json::{json, Value};
        let Some(f) = self.compute_procs else { return Value::Null };
        let mut buf = vec![ProcessInfo::default(); 32];
        let mut n: c_uint = buf.len() as c_uint;
        let mut r = unsafe { f(dev, &mut n, buf.as_mut_ptr()) };
        if r == NVML_ERROR_INSUFFICIENT_SIZE {
            buf = vec![ProcessInfo::default(); n as usize + 8];
            n = buf.len() as c_uint;
            r = unsafe { f(dev, &mut n, buf.as_mut_ptr()) };
        }
        if r != NVML_SUCCESS {
            return Value::Null;
        }
        let list: Vec<Value> = buf[..(n as usize).min(buf.len())]
            .iter()
            .map(|p| {
                let name = std::fs::read(format!("/proc/{}/cmdline", p.pid))
                    .ok()
                    .and_then(|b| b.split(|c| *c == 0).next().map(|a| String::from_utf8_lossy(a).into_owned()))
                    .filter(|a| !a.is_empty())
                    .or_else(|| std::fs::read_to_string(format!("/proc/{}/comm", p.pid)).ok().map(|c| c.trim().to_string()))
                    .unwrap_or_default();
                let used_mib = if p.used_gpu_memory == NVML_VALUE_NOT_AVAILABLE {
                    Value::Null
                } else {
                    json!(p.used_gpu_memory / (1024 * 1024))
                };
                let _ = (p.gpu_instance_id, p.compute_instance_id);
                json!({"pid": p.pid, "name": name, "used_mib": used_mib})
            })
            .collect();
        Value::Array(list)
    }

    /// One sample, or a failed one (`ok: false`) when NVML cannot read the GPU at all. Repeated
    /// failures (of the whole sample, or of utilization, which drives the decisions) re-initialise NVML.
    pub fn sample(&self, ts: f64) -> Sample {
        let mut inner = lock(&self.inner);
        if inner.dev.is_none() {
            if let Err(e) = self.reconnect(&mut inner) {
                return Sample::failed(ts, e);
            }
        }
        let dev = inner.dev.as_ref().map(|h| h.0).unwrap_or(std::ptr::null_mut());
        let (mut s, errs, mem_util) = self.read(dev, ts);
        if s.ok {
            s.detail = Some(self.detail(dev, &mut inner, ts, mem_util));
        }
        if !errs.list.is_empty() {
            warning!("NVML: {}", errs.list.join("; "));
        }
        if s.ok && !errs.util_failed {
            inner.failures = 0;
        } else {
            inner.failures += 1;
            if inner.failures >= REINIT_AFTER {
                warning!("NVML failed {} samples in a row, re-initialising", inner.failures);
                if let Err(e2) = self.reconnect(&mut inner) {
                    warning!("NVML re-init failed: {}", e2);
                    inner.dev = None;
                }
            }
        }
        s
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        if lock(&self.inner).dev.take().is_some() {
            unsafe { (self.shutdown)() };
        }
    }
}
