// SPDX-License-Identifier: Apache-2.0
//! Dynamic GPU clock governor for a two-node DGX Spark (GB10) SGLang TP=2 cluster.
//!
//! Rust port of `../gpu_governor.py`. Same environment variables, HTTP API, master/worker
//! protocol, CSV format and fail-safes, so the two implementations can run side by side
//! (a Rust master with a Python worker, or the reverse) during a migration.
//!
//! The one deliberate difference: the 2 s sample comes from NVML (`libnvidia-ml.so.1`, loaded at
//! runtime) instead of a `nvidia-smi` process per poll. Clock changes (`-lgc` / `-rgc`) are rare and
//! still go through `nvidia-smi`, exactly as before. If NVML cannot be loaded, sampling falls back to
//! `nvidia-smi` (`GOV_SAMPLER=auto`, the default).

pub mod config;
pub mod governor;
pub mod http;
pub mod log;
pub mod nvml;
pub mod sample;
pub mod sys;
