// Offline tests of the state machine with a fake GPU and a fake clock. No root, no GPU.
// Ports of ../../test_governor.py (scenarios 1-7) and ../../test_csv_rows.py, same numbers.

use gpu_governor::config::{valid_clocks, Config};
use gpu_governor::governor::{Governor, Mode};
use gpu_governor::sample::{parse_smi_line, Sample};
use serde_json::json;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

struct FakeState {
    t: f64,
    util: i64,
    power: f64,
    clock: i64,
    calls: Vec<String>,
    fail: bool,
}

#[derive(Clone)]
struct Fake(Arc<Mutex<FakeState>>);

impl Fake {
    fn new() -> Fake {
        gpu_governor::log::set_level("ERROR");
        Fake(Arc::new(Mutex::new(FakeState { t: 1000.0, util: 0, power: 11.0, clock: 2405, calls: vec![], fail: false })))
    }
    fn gov(&self, cfg: Config) -> Governor {
        let (a, b, c) = (self.clone(), self.clone(), self.clone());
        Governor::new(
            cfg,
            Box::new(move || a.sample()),
            Box::new(move |args: &[String], _dry: bool| b.apply(args)),
            Box::new(move || c.0.lock().unwrap().t),
        )
        .unwrap()
    }
    fn sample(&self) -> Sample {
        let s = self.0.lock().unwrap();
        Sample {
            ts: s.t,
            clock_mhz: s.clock,
            power_w: s.power,
            temp_c: 50.0,
            util_pct: s.util,
            pstate: "P0".into(),
            event_reasons: "0x0".into(),
            ok: true,
            error: String::new(),
            detail: None,
        }
    }
    fn apply(&self, args: &[String]) -> bool {
        let mut s = self.0.lock().unwrap();
        s.calls.push(args.join(" "));
        if s.fail {
            return false;
        }
        s.clock = if args[0] == "-lgc" { args[1].split(',').nth(1).unwrap().parse().unwrap() } else { 2405 };
        true
    }
    fn run(&self, gov: &Governor, seconds: f64, util: Option<i64>, power: Option<f64>) {
        {
            let mut s = self.0.lock().unwrap();
            if let Some(u) = util {
                s.util = u;
            }
            if let Some(p) = power {
                s.power = p;
            }
        }
        for _ in 0..(seconds / gov.cfg.poll_s) as i64 {
            self.0.lock().unwrap().t += gov.cfg.poll_s;
            gov.poll();
        }
    }
    fn calls(&self) -> Vec<String> {
        self.0.lock().unwrap().calls.clone()
    }
    fn last(&self) -> String {
        self.calls().last().cloned().unwrap_or_default()
    }
    fn set(&self, f: impl FnOnce(&mut FakeState)) {
        f(&mut self.0.lock().unwrap());
    }
}

fn master_cfg() -> Config {
    Config { role: "master".into(), poll_s: 2.0, idle_after_s: 300.0, idle_clocks: "210,1000".into(), ..Config::default() }
}

fn master(cfg: Config) -> (Fake, Governor) {
    let f = Fake::new();
    let g = f.gov(cfg);
    g.release("startup");
    (f, g)
}

#[test]
fn t1_idle_active_cycle() {
    let (f, gov) = master(master_cfg());
    assert_eq!(f.calls(), ["-rgc"]);
    f.run(&gov, 298.0, None, None);
    assert_eq!(gov.mode(), Mode::Released);
    f.run(&gov, 4.0, None, None);
    assert_eq!((gov.mode(), f.last()), (Mode::Idle, "-lgc 210,1000".to_string()));
    f.run(&gov, 600.0, None, None);
    assert_eq!(f.calls().iter().filter(|c| *c == "-lgc 210,1000").count(), 1, "must not re-apply every poll");
    f.run(&gov, 2.0, Some(30), None);
    assert_eq!((gov.mode(), f.last()), (Mode::Active, "-rgc".to_string()));
    f.run(&gov, 100.0, Some(0), None);
    assert_eq!(gov.mode(), Mode::Active, "hysteresis: stays active until idle_after");
    f.run(&gov, 300.0, None, None);
    assert_eq!(gov.mode(), Mode::Idle);

    // 2. /wake releases and resets the idle timer
    gov.note_activity("test");
    assert_eq!(gov.mode(), Mode::Active);
    assert_eq!(gov.idle_seconds(), 0.0);
}

#[test]
fn t3_thermal_cap_while_active() {
    let (f, gov) = master(Config { active_clocks: "300,2200".into(), ..master_cfg() });
    assert_eq!(f.calls(), ["-rgc"]);
    f.run(&gov, 2.0, Some(50), None);
    assert_eq!((gov.mode(), f.last()), (Mode::Active, "-lgc 300,2200".to_string()));
    f.run(&gov, 302.0, Some(0), None);
    assert_eq!((gov.mode(), f.last()), (Mode::Idle, "-lgc 210,1000".to_string()));
    f.run(&gov, 2.0, Some(50), None);
    assert_eq!(f.last(), "-lgc 300,2200");
}

#[test]
fn t4_self_check_power() {
    let (f, gov) = master(Config { power_ok_w: 30.0, busy_util_pct: 50, busy_samples: 3, ..master_cfg() });
    f.run(&gov, 10.0, Some(90), Some(12.0));
    assert!(gov.alarm().starts_with("GPU busy"), "{}", gov.alarm());
    f.run(&gov, 4.0, Some(90), Some(75.0));
    assert_eq!(gov.alarm(), "");
}

#[test]
fn t4b_clock_latch() {
    let (f, gov) = master(Config { busy_util_pct: 50, busy_samples: 3, busy_min_clock_mhz: 1500, ..master_cfg() });
    f.run(&gov, 10.0, Some(70), Some(14.0));
    assert_eq!(gov.alarm(), "");
    f.set(|s| s.clock = 611);
    f.run(&gov, 10.0, Some(90), Some(5.5));
    assert!(gov.alarm().starts_with("GPU busy"), "{}", gov.alarm());
    f.set(|s| s.clock = 2190);
    f.run(&gov, 4.0, Some(90), Some(14.0));
    assert_eq!(gov.alarm(), "");
}

#[test]
fn t5_fail_safe() {
    let (f, gov) = master(Config { apply_fail_limit: 3, ..master_cfg() });
    f.run(&gov, 302.0, None, None);
    assert_eq!(gov.mode(), Mode::Idle);
    f.set(|s| s.fail = true);
    f.run(&gov, 2.0, Some(50), None);
    f.run(&gov, 302.0, Some(0), None);
    for _ in 0..3 {
        gov.set_mode(Mode::Active, "t");
        gov.force_mode(Mode::Idle);
    }
    assert!(gov.alarm().starts_with("nvidia-smi"), "{}", gov.alarm());
    f.set(|s| s.fail = false);
    gov.set_mode(Mode::Active, "t");
    assert_eq!(gov.alarm(), "");
    assert!(gov.applied_ok());
}

#[test]
fn t5b_fail_safe_releases_after_failed_cap() {
    // A failing -lgc (not -rgc) must end in an extra -rgc and mode released.
    let (f, gov) = master(Config { apply_fail_limit: 1, ..master_cfg() });
    f.set(|s| s.fail = true);
    f.run(&gov, 302.0, None, None);
    let calls = f.calls();
    assert_eq!(&calls[calls.len() - 2..], ["-lgc 210,1000", "-rgc"]);
    assert_eq!(gov.mode(), Mode::Released);
    assert!(gov.alarm().starts_with("nvidia-smi -lgc 210,1000 keeps failing"), "{}", gov.alarm());
}

#[test]
fn t6_worker_watchdog() {
    let f = Fake::new();
    let cfg = Config { role: "worker".into(), master: "10.0.0.1".into(), poll_s: 2.0, watchdog_s: 90.0, idle_clocks: "210,1000".into(), ..Config::default() };
    let w = f.gov(cfg);
    w.release("startup");
    w.receive_master(&json!({"mode": "idle"}));
    assert_eq!((w.mode(), f.last()), (Mode::Idle, "-lgc 210,1000".to_string()));
    w.receive_master(&json!({"mode": "idle"}));
    assert_eq!(f.calls().iter().filter(|c| *c == "-lgc 210,1000").count(), 1);
    f.run(&w, 88.0, None, None);
    assert_eq!(w.mode(), Mode::Idle);
    f.run(&w, 4.0, None, None);
    assert_eq!(w.mode(), Mode::Released);
    assert!(w.alarm().starts_with("no heartbeat"), "{}", w.alarm());
    w.receive_master(&json!({"mode": "active", "activity": true}));
    assert_eq!(w.alarm(), "");
    assert_eq!(w.mode(), Mode::Released);
    w.receive_master(&json!({"mode": "idle"}));
    assert_eq!(w.mode(), Mode::Idle);
    // the status the worker returns to the master carries what the Python version returned
    let st = w.status();
    for k in ["host", "role", "mode", "applied_ok", "dry_run", "idle_s", "idle_after_s", "idle_clocks", "active_clocks",
              "sample", "master_mode", "master_silent_s", "peers", "alarm", "transitions", "uptime_s"] {
        assert!(st.get(k).is_some(), "status lacks {k}");
    }
    assert_eq!(st["master_mode"], "idle");
    assert_eq!(st["active_clocks"], "-rgc");
}

#[test]
fn t7_config() {
    let env = |pairs: &[(&str, &str)]| {
        let m: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        Config::from_lookup(move |k| m.get(k).cloned())
    };
    assert!(env(&[("GOV_IDLE_CLOCKS", "abc")]).is_err(), "should reject");
    assert!(env(&[("GOV_ROLE", "worker")]).is_err(), "worker needs master");
    let c = env(&[("GOV_ROLE", "master"), ("GOV_PEERS", "192.168.200.2:9870, "), ("GOV_DRY_RUN", "1")]).unwrap();
    assert_eq!(c.peers, ["192.168.200.2:9870"]);
    assert!(c.dry_run);
    assert!(!env(&[("GOV_DRY_RUN", "0")]).unwrap().dry_run);
    assert!(env(&[("GOV_POLL_S", "x")]).is_err());
    assert!(env(&[("GOV_SAMPLER", "magic")]).is_err());
    assert!(valid_clocks("210,1000") && valid_clocks(" 300 , 2200 "));
    assert!(!valid_clocks("1000,210") && !valid_clocks("210") && !valid_clocks(",1000") && !valid_clocks("a,b"));
    // the production env file parses
    let prod = env(&[
        ("GOV_ROLE", "master"), ("GOV_LISTEN", "192.168.200.1:9870"), ("GOV_PEERS", "192.168.200.2:9870"),
        ("GOV_TOKEN", "x"), ("GOV_POLL_S", "2"), ("GOV_IDLE_AFTER_S", "300"), ("GOV_ACTIVE_UTIL_PCT", "5"),
        ("GOV_IDLE_CLOCKS", "210,1000"), ("GOV_ACTIVE_CLOCKS", "300,2200"), ("GOV_POWER_OK_W", "0"),
        ("GOV_BUSY_MIN_CLOCK_MHZ", "1500"), ("GOV_BUSY_UTIL_PCT", "50"), ("GOV_BUSY_SAMPLES", "3"),
        ("GOV_ALARM_REPEAT_S", "3600"), ("GOV_ALERT_CMD", ""), ("GOV_LOG_CSV", "/var/log/gpu-governor/samples.csv"),
        ("GOV_CSV_EVERY_S", "10"), ("GOV_CSV_HEARTBEAT_S", "300"), ("GOV_DRY_RUN", "0"),
    ])
    .unwrap();
    assert_eq!((prod.poll_s, prod.active_clocks.as_str(), prod.dry_run), (2.0, "300,2200", false));
    assert!(!serde_json::to_string(&prod).unwrap().contains("token"), "token must not be logged");
}

#[test]
fn smi_line_parsing() {
    let s = parse_smi_line(1.0, "975, 5.20, 41, 0, P0, 0x0000000000000000\n");
    assert!(s.ok);
    assert_eq!((s.clock_mhz, s.power_w, s.temp_c, s.util_pct), (975, 5.2, 41.0, 0));
    assert_eq!((s.pstate.as_str(), s.event_reasons.as_str()), ("P0", "0x0000000000000000"));
    let na = parse_smi_line(1.0, "975, [N/A], 41, 0, P0, [N/A]");
    assert!(na.ok && na.power_w == -1.0 && na.event_reasons == "[N/A]");
    assert!(!parse_smi_line(1.0, "").ok);
}

// ---- change-driven CSV (test_csv_rows.py)
fn csv_run(hours: f64, heartbeat: f64, load_at: Option<(f64, f64)>) -> (usize, i64) {
    gpu_governor::log::set_level("ERROR");
    let dir = std::env::temp_dir().join(format!("govtest-{}-{}", std::process::id(), rand_suffix()));
    let path = dir.join("s.csv");
    let cfg = Config {
        role: "master".into(),
        csv_path: path.to_string_lossy().into(),
        csv_every_s: 10.0,
        csv_heartbeat_s: heartbeat,
        poll_s: 2.0,
        idle_after_s: 300.0,
        ..Config::default()
    };
    let t = Arc::new(Mutex::new(1_000_000.0f64));
    let (ts, tc) = (t.clone(), t.clone());
    let g = Governor::new(
        cfg,
        Box::new(move || {
            let now = *ts.lock().unwrap();
            let busy = load_at.map_or(false, |(a, b)| a <= now && now < b);
            Sample {
                ts: now,
                clock_mhz: if busy { 2190 } else { 960 },
                power_w: if busy { 14.0 } else { 6.0 },
                temp_c: if busy { 50.0 } else { 45.0 },
                util_pct: if busy { 80 } else { 0 },
                pstate: "P0".into(),
                event_reasons: "0x0".into(),
                ok: true,
                error: String::new(),
                detail: None,
            }
        }),
        Box::new(|_: &[String], _: bool| true),
        Box::new(move || *tc.lock().unwrap()),
    )
    .unwrap();
    g.release("startup");
    for _ in 0..(hours * 3600.0 / 2.0) as i64 {
        *t.lock().unwrap() += 2.0;
        g.poll();
    }
    let text = std::fs::read_to_string(&path).unwrap();
    if std::env::var("GOV_TEST_DUMP").is_ok() {
        eprintln!("{}", text.lines().take(40).collect::<Vec<_>>().join("\n"));
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(text.starts_with(gpu_governor::governor::CSV_HEADER));
    (text.lines().count() - 1, g.transitions())
}

fn rand_suffix() -> usize {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    N.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
}

#[test]
fn csv_rows_idle_day() {
    let (rows, _) = csv_run(24.0, 300.0, None);
    assert_eq!(rows, 289, "24h idle rows (Python: 289)");
}

#[test]
fn csv_rows_old_behaviour() {
    let (rows, _) = csv_run(1.0, 0.0, None);
    assert_eq!(rows, 361, "1h heartbeat=0 rows (Python: 361)");
}

#[test]
fn csv_rows_burst() {
    let (rows, tr) = csv_run(2.0, 300.0, Some((1_000_000.0 + 1800.0, 1_000_000.0 + 1800.0 + 120.0)));
    assert_eq!((rows, tr), (25, 3), "2h with a 2-min burst (Python: 25 rows, 3 transitions)");
}

// ---- fixes from the port review

#[test]
fn alarm_kind_ignores_live_numbers() {
    use gpu_governor::governor::alarm_kind;
    assert_eq!(
        alarm_kind("GPU busy (91% util) but clock 611 MHz (< 1500) / 5.5 W: x"),
        alarm_kind("GPU busy (88% util) but clock 608 MHz (< 1500) / 5.25 W: x")
    );
    assert_ne!(alarm_kind("nvidia-smi -lgc 210,1000 keeps failing"), alarm_kind("nvidia-smi -rgc keeps failing"));
}

#[test]
fn latched_gpu_alerts_once_per_repeat_window() {
    // Python re-ran the alert every poll because the text carries live numbers.
    let (f, gov) = master(Config { busy_util_pct: 50, busy_samples: 3, alarm_repeat_s: 3600.0, ..master_cfg() });
    f.set(|s| s.clock = 611);
    f.run(&gov, 10.0, Some(90), Some(5.5));
    assert!(gov.alarm().starts_with("GPU busy"));
    let fired = gov.alerts_fired();
    for (i, clock) in [608, 615, 603, 611].iter().enumerate() {
        f.set(|s| s.clock = *clock);
        f.run(&gov, 60.0, Some(85 + i as i64), Some(5.0 + i as f64 / 10.0));
    }
    assert_eq!(gov.alerts_fired(), fired, "same alarm within ALARM_REPEAT_S must not re-alert");
    assert!(gov.alarm().contains("clock 611 MHz"), "the text still shows the latest numbers: {}", gov.alarm());
    f.run(&gov, 3600.0, None, None);
    assert_eq!(gov.alerts_fired(), fired + 1, "re-alerts after ALARM_REPEAT_S");
}

#[test]
fn no_cap_after_shutdown_begins() {
    let f = Fake::new();
    let cfg = Config { role: "worker".into(), master: "10.0.0.1".into(), idle_clocks: "210,1000".into(), active_clocks: "300,2200".into(), ..Config::default() };
    let w = f.gov(cfg);
    w.release("startup");
    w.begin_shutdown();
    w.receive_master(&json!({"mode": "idle"})); // a late heartbeat
    assert_eq!(w.mode(), Mode::Released);
    assert_eq!(f.calls(), ["-rgc"], "no -lgc after shutdown began");
    w.release("shutdown");
    assert_eq!(f.last(), "-rgc");
}

#[test]
fn stuck_sampler_times_out_and_does_not_queue() {
    use gpu_governor::sample::with_deadline;
    use std::time::{Duration, Instant};
    let gate = Arc::new(Mutex::new(Duration::from_millis(0)));
    let g2 = gate.clone();
    let s = with_deadline(
        Box::new(move || {
            let d = *g2.lock().unwrap();
            std::thread::sleep(d);
            Sample { ok: true, ..Sample::failed(0.0, "") }
        }),
        Duration::from_millis(200),
        "test",
    );
    assert!(s().ok);
    *gate.lock().unwrap() = Duration::from_millis(1000);
    let t = Instant::now();
    let r = s();
    assert!(!r.ok && r.error.contains("no answer"), "{}", r.error);
    assert!(t.elapsed() < Duration::from_millis(600));
    *gate.lock().unwrap() = Duration::from_millis(0);
    let r2 = s(); // the stuck call is still running
    assert!(!r2.ok && r2.error.contains("still stuck"), "{}", r2.error);
    std::thread::sleep(Duration::from_millis(1100));
    assert!(s().ok, "recovers once the stuck call returns");
}

#[test]
fn csv_survives_a_deleted_log_at_rotation() {
    gpu_governor::log::set_level("ERROR");
    let dir = std::env::temp_dir().join(format!("govtest-rot-{}-{}", std::process::id(), rand_suffix()));
    let path = dir.join("s.csv");
    let cfg = Config { csv_path: path.to_string_lossy().into(), csv_every_s: 0.0, csv_heartbeat_s: 0.0, ..master_cfg() };
    let f = Fake::new();
    let gov = f.gov(cfg);
    gov.release("startup");
    std::fs::remove_file(&path).unwrap(); // someone removes the log
    f.run(&gov, 2.0 * 400_000.0, None, None); // ~70 bytes a row: crosses the 20 MB rotation threshold
    let text = std::fs::read_to_string(&path).expect("log reopened after rotation");
    assert!(text.starts_with(gpu_governor::governor::CSV_HEADER));
    assert!(text.lines().count() > 1);
    let _ = std::fs::remove_dir_all(&dir);
}
