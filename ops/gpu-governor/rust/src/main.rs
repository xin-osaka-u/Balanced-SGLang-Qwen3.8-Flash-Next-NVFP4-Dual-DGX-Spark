// SPDX-License-Identifier: Apache-2.0
//! gpu-governor: dynamic GPU clock cap for the dual DGX Spark (GB10) SGLang cluster.
//!
//!   gpu-governor                    run the service (config from GOV_* environment variables)
//!   gpu-governor sample [N] [SEC]   print N NVML and nvidia-smi samples side by side (no root)
//!   gpu-governor --version

use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gpu_governor::config::Config;
use gpu_governor::governor::{lock, Applier, Governor, Mode, Sampler};
use gpu_governor::nvml::Nvml;
use gpu_governor::sample::{smi_apply, smi_sample, with_deadline};
use gpu_governor::{error, http, info, log, sys, warning};

#[derive(Default)]
struct Stop {
    flag: Mutex<bool>,
    cv: Condvar,
}

impl Stop {
    fn set(&self) {
        *lock(&self.flag) = true;
        self.cv.notify_all();
    }
    fn is_set(&self) -> bool {
        *lock(&self.flag)
    }
    fn wait(&self, d: Duration) {
        let g = lock(&self.flag);
        let _ = self.cv.wait_timeout_while(g, d, |stopped| !*stopped);
    }
}

fn build_sampler(cfg: &Config) -> Result<(Sampler, String), String> {
    let smi = cfg.nvidia_smi.clone();
    let smi_sampler = move || -> Sampler { Box::new(move || smi_sample(&smi, sys::wall_now())) };
    let nvml = |n: Nvml| -> (Sampler, String) {
        let label = format!("nvml (driver {})", n.driver_version());
        // same 10 s limit the Python version gives one nvidia-smi run
        let s = with_deadline(Box::new(move || n.sample(sys::wall_now())), Duration::from_secs(10), "nvml");
        (s, label)
    };
    match cfg.sampler.as_str() {
        "smi" => Ok((smi_sampler(), "nvidia-smi".into())),
        "nvml" => Nvml::open(&cfg.nvml_lib).map(nvml),
        _ => match Nvml::open(&cfg.nvml_lib) {
            Ok(n) => Ok(nvml(n)),
            Err(e) => {
                warning!("NVML unavailable ({}); sampling through nvidia-smi", e);
                Ok((smi_sampler(), "nvidia-smi (NVML unavailable)".into()))
            }
        },
    }
}

fn probe(args: &[String]) -> i32 {
    let count: u32 = args.first().and_then(|s| s.parse().ok()).unwrap_or(1);
    let every: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let cfg = Config::from_env().unwrap_or_default();
    let nvml = Nvml::open(&cfg.nvml_lib);
    if let Ok(n) = &nvml {
        eprintln!("NVML driver {}", n.driver_version());
    }
    for i in 0..count {
        let t0 = std::time::Instant::now();
        let a = match &nvml {
            Ok(n) => {
                let s = n.sample(sys::wall_now());
                let mut v = serde_json::to_value(&s).unwrap_or_default();
                v["gpu"] = s.detail.clone().unwrap_or_default();
                v
            }
            Err(e) => serde_json::json!({"error": e}),
        };
        let nvml_us = t0.elapsed().as_micros();
        let t1 = std::time::Instant::now();
        let b = serde_json::to_value(smi_sample(&cfg.nvidia_smi, sys::wall_now())).unwrap_or_default();
        let smi_us = t1.elapsed().as_micros();
        println!("{}", serde_json::json!({"nvml": a, "nvml_us": nvml_us, "smi": b, "smi_us": smi_us}));
        if i + 1 < count {
            std::thread::sleep(Duration::from_secs_f64(every));
        }
    }
    0
}

fn run() -> i32 {
    let cfg = match Config::from_env() {
        Ok(c) => c,
        Err(e) => {
            error!("{}", e);
            return 1;
        }
    };
    info!("gpu-governor {} (rust) config: {}", env!("CARGO_PKG_VERSION"), serde_json::to_string(&cfg).unwrap_or_default());
    if !cfg.dry_run && !sys::is_root() {
        error!("nvidia-smi -lgc needs root; run as root or set GOV_DRY_RUN=1");
        return 2;
    }
    let (sampler, sampler_name) = match build_sampler(&cfg) {
        Ok(x) => x,
        Err(e) => {
            error!("{}", e);
            return 1;
        }
    };
    info!("sampler: {}", sampler_name);
    let smi = cfg.nvidia_smi.clone();
    let applier: Applier = Box::new(move |args, dry| smi_apply(&smi, args, dry));
    let mut gov = match Governor::new(cfg.clone(), sampler, applier, Box::new(sys::wall_now)) {
        Ok(g) => g,
        Err(e) => {
            error!("cannot open {}: {}", cfg.csv_path, e);
            return 1;
        }
    };
    gov.sampler_name = sampler_name;
    let gov = Arc::new(gov);

    let stop = Arc::new(Stop::default());
    match signal_hook::iterator::Signals::new([signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT]) {
        Ok(mut signals) => {
            let stop = stop.clone();
            std::thread::spawn(move || {
                if let Some(sig) = signals.forever().next() {
                    info!("signal {}, stopping", sig);
                    stop.set();
                }
            });
        }
        Err(e) => {
            error!("cannot install signal handlers: {}", e);
            return 1;
        }
    }

    let server = match http::start(gov.clone()) {
        Ok(s) => s,
        Err(e) => {
            error!("{}", e);
            return 1;
        }
    };
    gov.release("startup"); // known state first: unlocked
    while !stop.is_set() {
        let t0 = Instant::now();
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            gov.poll();
            if cfg.is_master() {
                http::push_to_peers(&gov);
            }
        }));
        if r.is_err() {
            error!("poll failed (panic)");
        }
        let left = cfg.poll_s - t0.elapsed().as_secs_f64();
        stop.wait(Duration::from_secs_f64(left.max(0.2)));
    }
    // From here on nothing may cap the clocks again: no late /state push or /wake.
    gov.begin_shutdown();
    server.stop();
    if cfg.is_master() {
        gov.force_mode(Mode::Released);
        // tell workers to unlock too
        if panic::catch_unwind(AssertUnwindSafe(|| http::push_to_peers(&gov))).is_err() {
            error!("final peer push failed");
        }
    }
    gov.release("shutdown");
    0
}

fn main() {
    log::init_from_env();
    sys::init_tz();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        None => run(),
        Some("sample") => probe(&args[1..]),
        Some("--version") | Some("-V") => {
            println!("gpu-governor {} (rust)", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("--help") | Some("-h") => {
            println!("usage: gpu-governor                   run the service (GOV_* environment)\n       gpu-governor sample [N] [SEC]   compare NVML and nvidia-smi samples\n       gpu-governor --version");
            0
        }
        Some(other) => {
            eprintln!("unknown argument {other:?}; see --help");
            2
        }
    };
    std::process::exit(code);
}
