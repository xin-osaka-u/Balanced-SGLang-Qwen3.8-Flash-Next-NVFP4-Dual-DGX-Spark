// SPDX-License-Identifier: Apache-2.0
//! HTTP API (same paths, codes and JSON as the Python version) and the master's heartbeat push.
//!
//! - `GET /status` JSON; `GET /health` 200 / 503.
//! - `POST /wake` (master; `X-Gov-Token`) releases clocks and resets the idle timer.
//! - `POST /state` (worker; only from `GOV_MASTER`'s IP) is the master's heartbeat.
//!
//! A small HTTP/1.1 server on std: one thread per connection (so a slow client or a clock change
//! never holds up `/status`), socket timeouts, size limits, and an accept loop that survives errors
//! (a flapping cluster link must not end the API while the process keeps running).

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::governor::Governor;
use crate::{debug, error, info, warning};

const MAX_BODY: usize = 65536;
const MAX_HEAD: usize = 16 * 1024;
const MAX_HEADERS: usize = 100;
const MAX_CONNECTIONS: usize = 32;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_RESPONSE: usize = 1 << 20;

/// Python: `host, _, port = listen.rpartition(":")`; an empty host means 127.0.0.1.
pub fn bind_addr(listen: &str) -> String {
    match listen.rsplit_once(':') {
        Some((h, p)) => format!("{}:{}", if h.is_empty() { "127.0.0.1" } else { h }, p),
        None => format!("127.0.0.1:{listen}"),
    }
}

/// One parsed request, as far as the API needs it.
pub struct Req {
    pub method: String,
    pub path: String,
    pub token: Option<String>,
    pub body: Value,
}

/// The API, independent of sockets (unit-tested).
pub fn route(gov: &Governor, req: &Req, ip: &str) -> (u16, Value) {
    let cfg = &gov.cfg;
    match req.method.as_str() {
        "GET" if req.path.starts_with("/status") => (200, gov.status()),
        "GET" if req.path.starts_with("/health") => {
            let (ok, alarm) = gov.health();
            (if ok { 200 } else { 503 }, json!({"ok": ok, "alarm": alarm}))
        }
        "GET" => (404, json!({"error": "not found"})),
        "POST" => {
            if !(cfg.token.is_empty() || req.token.as_deref() == Some(cfg.token.as_str())) {
                return (403, json!({"error": "bad token"}));
            }
            if req.path.starts_with("/wake") {
                if !cfg.is_master() {
                    return (200, json!({"ignored": true, "reason": "worker; wake the master", "status": gov.status()}));
                }
                gov.note_activity(&format!("http {ip}"));
                (200, gov.status())
            } else if req.path.starts_with("/state") {
                if cfg.is_master() {
                    (409, json!({"error": "master does not take state"}))
                } else if ip != cfg.master {
                    (403, json!({"error": format!("state only accepted from {}", cfg.master)}))
                } else {
                    (200, gov.receive_master(&req.body))
                }
            } else {
                (404, json!({"error": "not found"}))
            }
        }
        _ => (501, json!({"error": "unsupported method"})),
    }
}

fn reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        413 => "Payload Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Read and parse one request from the stream. Err(code) for a malformed or oversized request.
fn read_request(s: &mut TcpStream) -> Result<Req, u16> {
    let mut buf: Vec<u8> = Vec::with_capacity(1024);
    let mut tmp = [0u8; 2048];
    let head_end = loop {
        if let Some(p) = find(&buf, b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEAD {
            return Err(400);
        }
        match s.read(&mut tmp) {
            Ok(0) | Err(_) => return Err(0), // closed or timed out: no answer
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split_whitespace();
    let (method, path) = match (first.next(), first.next()) {
        (Some(m), Some(p)) => (m.to_string(), p.to_string()),
        _ => return Err(400),
    };
    let mut token = None;
    let mut content_length: usize = 0;
    for (i, line) in lines.enumerate() {
        if i >= MAX_HEADERS {
            return Err(400);
        }
        let Some((k, v)) = line.split_once(':') else { continue };
        let (k, v) = (k.trim(), v.trim());
        if k.eq_ignore_ascii_case("x-gov-token") {
            token = Some(v.to_string());
        } else if k.eq_ignore_ascii_case("content-length") {
            content_length = v.parse().map_err(|_| 400u16)?;
        }
    }
    // Python: a body of 0 or more than 64 KiB is treated as {} (and not read).
    let mut body = json!({});
    if method == "POST" && content_length > 0 && content_length <= MAX_BODY {
        let mut data = buf[head_end + 4..].to_vec();
        while data.len() < content_length {
            match s.read(&mut tmp) {
                Ok(0) | Err(_) => return Err(0),
                Ok(n) => data.extend_from_slice(&tmp[..n]),
            }
        }
        data.truncate(content_length);
        if let Ok(v) = serde_json::from_slice::<Value>(&data) {
            if v.is_object() {
                body = v;
            }
        }
    }
    Ok(Req { method, path, token, body })
}

fn respond(s: &mut TcpStream, code: u16, body: &Value) {
    let data = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let mut out = format!(
        "HTTP/1.1 {code} {}\r\nServer: gpu-governor/{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reason(code),
        env!("CARGO_PKG_VERSION"),
        data.len()
    )
    .into_bytes();
    out.extend_from_slice(&data);
    let _ = s.write_all(&out);
    let _ = s.flush();
    let _ = s.shutdown(Shutdown::Both);
}

fn handle_conn(gov: &Governor, mut s: TcpStream, peer: SocketAddr) {
    let _ = s.set_read_timeout(Some(IO_TIMEOUT));
    let _ = s.set_write_timeout(Some(IO_TIMEOUT));
    let ip = peer.ip().to_string();
    match read_request(&mut s) {
        Ok(req) => {
            let (code, body) = route(gov, &req, &ip);
            debug!("http {} {} {} -> {}", ip, req.method, req.path, code);
            respond(&mut s, code, &body);
        }
        Err(0) => {}
        Err(code) => respond(&mut s, code, &json!({"error": reason(code)})),
    }
}

pub struct HttpServer {
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
}

impl HttpServer {
    /// Stop accepting. Requests already being handled finish on their own threads.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        // wake the blocking accept()
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_secs(1));
    }
}

pub fn start(gov: Arc<Governor>) -> Result<HttpServer, String> {
    let addr = bind_addr(&gov.cfg.listen);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("listen on {addr}: {e}"))?;
    let local = listener.local_addr().map_err(|e| e.to_string())?;
    let stop = Arc::new(AtomicBool::new(false));
    let active = Arc::new(AtomicUsize::new(0));
    let stop2 = stop.clone();
    std::thread::Builder::new()
        .name("http-accept".into())
        .spawn(move || {
            let mut last_err_log: Option<Instant> = None;
            loop {
                let accepted = listener.accept();
                if stop2.load(Ordering::SeqCst) {
                    break;
                }
                match accepted {
                    Ok((stream, peer)) => {
                        if active.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
                            warning!("http: {} connections open, dropping one from {}", MAX_CONNECTIONS, peer);
                            continue;
                        }
                        active.fetch_add(1, Ordering::SeqCst);
                        let (g, a) = (gov.clone(), active.clone());
                        let spawned = std::thread::Builder::new().name("http-conn".into()).spawn(move || {
                            if panic::catch_unwind(AssertUnwindSafe(|| handle_conn(&g, stream, peer))).is_err() {
                                error!("http handler panicked ({})", peer);
                            }
                            a.fetch_sub(1, Ordering::SeqCst);
                        });
                        if let Err(e) = spawned {
                            active.fetch_sub(1, Ordering::SeqCst);
                            error!("http: cannot start a handler thread: {}", e);
                        }
                    }
                    Err(e) => {
                        // ECONNABORTED, EMFILE, a network error reported through accept(): keep serving.
                        if last_err_log.map_or(true, |t| t.elapsed() > Duration::from_secs(10)) {
                            warning!("http accept failed: {} (still listening)", e);
                            last_err_log = Some(Instant::now());
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
            }
            debug!("http accept loop stopped");
        })
        .map_err(|e| e.to_string())?;
    info!("listening on {}", local);
    Ok(HttpServer { addr: local, stop })
}

fn dechunk(mut b: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let eol = find(b, b"\r\n").ok_or("bad chunked body")?;
        let size_txt = String::from_utf8_lossy(&b[..eol]);
        let size = usize::from_str_radix(size_txt.split(';').next().unwrap_or("").trim(), 16).map_err(|_| "bad chunk size")?;
        b = &b[eol + 2..];
        if size == 0 {
            return Ok(out);
        }
        if b.len() < size {
            return Err("truncated chunk".into());
        }
        out.extend_from_slice(&b[..size]);
        b = b.get(size + 2..).unwrap_or(&[]);
    }
}

/// Minimal HTTP/1.1 POST with per-operation timeouts (Python: `urlopen(req, timeout=2.0)`).
/// Non-2xx answers are errors, as `urlopen` raises `HTTPError` for them.
pub fn post_json(peer: &str, path: &str, body: &[u8], token: &str, timeout: Duration) -> Result<Vec<u8>, String> {
    let addr = peer
        .to_socket_addrs()
        .map_err(|e| e.to_string())?
        .next()
        .ok_or_else(|| format!("no address for {peer}"))?;
    let mut s = TcpStream::connect_timeout(&addr, timeout).map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    s.set_write_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: {peer}\r\nContent-Type: application/json\r\nX-Gov-Token: {token}\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    req.extend_from_slice(body);
    s.write_all(&req).map_err(|e| e.to_string())?; // head and body in one write

    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_len: Option<usize> = None;
    loop {
        if let (Some(he), Some(cl)) = (header_end, content_len) {
            if buf.len() >= he + cl {
                break;
            }
        }
        let n = match s.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) => return Err(e.to_string()),
        };
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > MAX_RESPONSE {
            return Err("response too large".into());
        }
        if header_end.is_none() {
            if let Some(pos) = find(&buf, b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let head = String::from_utf8_lossy(&buf[..pos]).to_string();
                content_len = head.lines().skip(1).find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    if k.trim().eq_ignore_ascii_case("content-length") { v.trim().parse().ok() } else { None }
                });
            }
        }
    }
    let he = header_end.ok_or("malformed HTTP response")?;
    let head = String::from_utf8_lossy(&buf[..he]).to_string();
    let mut status = head.lines().next().unwrap_or("").splitn(3, ' ');
    let _version = status.next();
    let code: u16 = status.next().and_then(|c| c.parse().ok()).ok_or("malformed status line")?;
    let reason = status.next().unwrap_or("").trim().to_string();
    let chunked = head
        .lines()
        .any(|l| l.split_once(':').map_or(false, |(k, v)| k.trim().eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")));
    let mut out = buf[he..].to_vec();
    if let Some(cl) = content_len {
        out.truncate(cl);
    } else if chunked {
        out = dechunk(&out)?;
    }
    if !(200..300).contains(&code) {
        return Err(format!("HTTP Error {code}: {reason}"));
    }
    Ok(out)
}

/// Master: send the current mode to every peer and remember their replies.
pub fn push_to_peers(gov: &Governor) {
    let body = gov.heartbeat_body();
    let want = body["mode"].as_str().unwrap_or("active").to_string();
    let data = serde_json::to_vec(&body).unwrap_or_default();
    for peer in &gov.cfg.peers {
        let reply = post_json(peer, "/state", &data, &gov.cfg.token, Duration::from_secs(2)).and_then(|b| {
            if b.is_empty() { Ok(json!({})) } else { serde_json::from_slice::<Value>(&b).map_err(|e| e.to_string()) }
        });
        match reply {
            Ok(st) => {
                if let Some(alarm) = st.get("alarm").and_then(Value::as_str).filter(|a| !a.is_empty()) {
                    warning!("peer {} alarm: {}", peer, alarm);
                }
                let peer_mode = st.get("mode").and_then(Value::as_str).unwrap_or("").to_string();
                if peer_mode != want && peer_mode != "released" {
                    warning!("peer {} is in mode {}, asked {}", peer, peer_mode, want);
                }
                gov.record_peer(peer, st);
            }
            Err(e) => {
                gov.record_peer_error(peer, &e);
                warning!("peer {} unreachable: {}", peer, e.chars().take(120).collect::<String>());
            }
        }
    }
}
