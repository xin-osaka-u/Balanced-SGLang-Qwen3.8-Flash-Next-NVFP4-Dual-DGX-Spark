// The HTTP layer against a real socket: routing codes, slow clients, malformed requests.

use gpu_governor::config::Config;
use gpu_governor::governor::{Governor, Mode};
use gpu_governor::http::{post_json, start};
use gpu_governor::sample::Sample;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn worker() -> (Arc<Governor>, gpu_governor::http::HttpServer) {
    gpu_governor::log::set_level("ERROR");
    let cfg = Config {
        role: "worker".into(),
        master: "127.0.0.1".into(),
        listen: "127.0.0.1:0".into(),
        token: "tok".into(),
        idle_clocks: "210,1000".into(),
        ..Config::default()
    };
    let g = Arc::new(
        Governor::new(
            cfg,
            Box::new(|| Sample { ok: true, util_pct: 0, ..Sample::failed(0.0, "") }),
            Box::new(|_: &[String], _: bool| true),
            Box::new(gpu_governor::sys::wall_now),
        )
        .unwrap(),
    );
    let srv = start(g.clone()).unwrap();
    (g, srv)
}

fn raw(addr: &str, req: &[u8]) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(req).unwrap();
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    out
}

#[test]
fn routes_and_codes() {
    let (g, srv) = worker();
    let a = srv.addr.to_string();
    let to = Duration::from_secs(2);
    assert!(post_json(&a, "/state", br#"{"mode":"idle"}"#, "tok", to).is_ok());
    assert_eq!(g.mode(), Mode::Idle);
    assert_eq!(post_json(&a, "/state", b"{}", "nope", to).unwrap_err(), "HTTP Error 403: Forbidden");
    let wake: serde_json::Value = serde_json::from_slice(&post_json(&a, "/wake", b"{}", "tok", to).unwrap()).unwrap();
    assert_eq!(wake["ignored"], true);
    assert!(raw(&a, b"GET /status HTTP/1.0\r\n\r\n").starts_with("HTTP/1.1 200"));
    assert!(raw(&a, b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n").starts_with("HTTP/1.1 200"));
    assert!(raw(&a, b"GET /nope HTTP/1.0\r\n\r\n").starts_with("HTTP/1.1 404"));
    assert!(raw(&a, b"PUT /status HTTP/1.0\r\n\r\n").starts_with("HTTP/1.1 501"));
    assert!(raw(&a, b"garbage\r\n\r\n").starts_with("HTTP/1.1 400"));
    // a body over 64 KiB is treated as {} without being read (Python behaviour)
    let big = format!("POST /state HTTP/1.1\r\nX-Gov-Token: tok\r\nContent-Length: 100000\r\n\r\n");
    assert!(raw(&a, big.as_bytes()).starts_with("HTTP/1.1 200"));
    assert_eq!(g.mode(), Mode::Idle);
    srv.stop();
}

#[test]
fn a_stalled_client_does_not_block_others() {
    let (_g, srv) = worker();
    let a = srv.addr.to_string();
    // half a request: head promises a body that never comes
    let mut stalled = TcpStream::connect(&a).unwrap();
    stalled.write_all(b"POST /state HTTP/1.1\r\nX-Gov-Token: tok\r\nContent-Length: 50\r\n\r\n{\"mo").unwrap();
    let mut idle = TcpStream::connect(&a).unwrap(); // and one that sends nothing at all
    idle.write_all(b"").unwrap();
    let t = Instant::now();
    assert!(raw(&a, b"GET /status HTTP/1.0\r\n\r\n").starts_with("HTTP/1.1 200"));
    assert!(t.elapsed() < Duration::from_secs(1), "status took {:?}", t.elapsed());
    srv.stop();
}

#[test]
fn stop_ends_the_listener() {
    let (_g, srv) = worker();
    let a = srv.addr.to_string();
    srv.stop();
    std::thread::sleep(Duration::from_millis(200));
    let r = TcpStream::connect_timeout(&a.parse().unwrap(), Duration::from_millis(500));
    // either refused, or accepted by the kernel backlog but never answered
    if let Ok(mut s) = r {
        s.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
        let _ = s.write_all(b"GET /status HTTP/1.0\r\n\r\n");
        let mut buf = [0u8; 16];
        assert!(matches!(s.read(&mut buf), Ok(0) | Err(_)));
    }
}
