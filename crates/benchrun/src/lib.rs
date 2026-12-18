//! Benchmark results as JSONL (TODO B1): the first line is an environment block written by the runner
//! (`"type": "env"`), then one line per request (`"type": "row"`), and a closing line with the memory
//! counters after the run (`"type": "end"`). Every line is flushed when written, so an aborted run keeps
//! what it measured.
//!
//! The block records what makes two numbers comparable: commit + dirty flag, size and SHA-256 of both
//! GGUF shards (cached by path, size and mtime in `~/.cache/amd-engine/sha256.json`), the chat
//! template's SHA-256, kernel / Mesa / firmware versions, the GPU power level, CPU governor and EPP,
//! VRAM / GTT, and the run's own settings (`run`: context, KV format, sampling, seeds, speculation).

pub mod affinity;
mod ngram;

use serde_json::{Map, Value, json};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The repository this crate was built from.
pub fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The model's first shard as every runner and the server find it ([`gguf::locate`]); without one,
/// the first place it is looked for.
pub fn default_model() -> PathBuf {
    gguf::locate::model().unwrap_or_else(|| gguf::locate::model_candidates().swap_remove(0))
}

/// `date +%Y%m%d-%H%M%S`, for result file names.
pub fn stamp() -> String {
    cmd("date", &["+%Y%m%d-%H%M%S"]).unwrap_or_else(|| "now".into())
}

fn cmd(prog: &str, args: &[&str]) -> Option<String> {
    let o = std::process::Command::new(prog).args(args).output().ok()?;
    o.status
        .success()
        .then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn read(p: impl AsRef<Path>) -> Option<String> {
    std::fs::read_to_string(p)
        .ok()
        .map(|s| s.trim().to_string())
}

/// sysfs directory of the engine's card: the AMD device with the most VRAM (the discrete card
/// when an integrated GPU is present too).
pub fn card() -> Option<PathBuf> {
    let vram = |d: &PathBuf| {
        read(d.join("mem_info_vram_total"))
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0)
    };
    std::fs::read_dir("/sys/class/drm")
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path().join("device"))
        .filter(|d| read(d.join("vendor")).as_deref() == Some("0x1002"))
        .filter_map(|d| d.canonicalize().ok())
        .max_by_key(|d| (vram(d), std::cmp::Reverse(d.clone())))
}

/// VRAM / GTT use (MiB) and the power level now.
pub fn gpu_now() -> Value {
    let Some(d) = card() else {
        return json!(null);
    };
    let mib = |f: &str| {
        read(d.join(f))
            .and_then(|s| s.parse::<u64>().ok())
            .map(|b| (b as f64 / (1 << 20) as f64).round() as u64)
    };
    json!({
        "vram_used_mib": mib("mem_info_vram_used"),
        "vis_vram_used_mib": mib("mem_info_vis_vram_used"),
        "gtt_used_mib": mib("mem_info_gtt_used"),
        "power_level": read(d.join("power_dpm_force_performance_level")),
    })
}

/// GTT in use now (MiB), the spill detector of `bench/PROTOCOL.md` rule 6.
pub fn gtt_mib() -> Option<u64> {
    gpu_now()["gtt_used_mib"].as_u64()
}

/// Value shared by all CPUs, or the list of distinct values if they differ.
fn per_cpu(file: &str) -> Value {
    let mut vals: Vec<String> = (0..1024)
        .map_while(|i| {
            let d = format!("/sys/devices/system/cpu/cpu{i}");
            Path::new(&d)
                .exists()
                .then(|| read(format!("{d}/cpufreq/{file}")))
        })
        .flatten()
        .collect();
    vals.sort();
    vals.dedup();
    match vals.len() {
        0 => Value::Null,
        1 => Value::String(vals.remove(0)),
        _ => json!(vals),
    }
}

fn package(name: &str) -> Option<String> {
    if let Some(version) =
        cmd("pacman", &["-Q", name]).and_then(|s| s.split_whitespace().nth(1).map(String::from))
    {
        return Some(version);
    }
    let (deb, rpm) = match name {
        "mesa" => ("libgl1-mesa-dri", "mesa-dri-drivers"),
        "vulkan-radeon" => ("mesa-vulkan-drivers", "mesa-vulkan-drivers"),
        "linux-firmware-amdgpu" => ("firmware-amd-graphics", "amd-gpu-firmware"),
        "linux-firmware" => (name, name),
        _ => return None,
    };
    cmd("dpkg-query", &["-W", "-f=${Version}", deb])
        .or_else(|| cmd("rpm", &["-q", "--qf", "%{VERSION}-%{RELEASE}", rpm]))
}

fn system() -> Value {
    let mut pk = Map::new();
    for p in [
        "linux",
        "mesa",
        "vulkan-radeon",
        "linux-firmware",
        "linux-firmware-amdgpu",
    ] {
        pk.insert(p.into(), json!(package(p)));
    }
    let card = card();
    json!({
        "kernel": read("/proc/sys/kernel/osrelease"),
        "packages": pk,
        "vbios": card.as_ref().and_then(|d| read(d.join("vbios_version"))),
        "pci": card.as_ref().and_then(|d| d.canonicalize().ok()).and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned())),
        "cpu": {
            "driver": per_cpu("scaling_driver"),
            "governor": per_cpu("scaling_governor"),
            "epp": per_cpu("energy_performance_preference"),
        },
    })
}

fn git() -> Value {
    let r = repo();
    let r = r.to_string_lossy();
    let commit = cmd("git", &["-C", &r, "rev-parse", "HEAD"]);
    let dirty = cmd(
        "git",
        &["-C", &r, "status", "--porcelain", "--untracked-files=no"],
    );
    json!({
        "commit": commit,
        "dirty": dirty.as_ref().map(|s| !s.is_empty()),
    })
}

fn sha256_stdin(data: &[u8]) -> Option<String> {
    use std::process::{Command, Stdio};
    let mut c = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .ok()?;
    c.stdin.take()?.write_all(data).ok()?;
    let o = c.wait_with_output().ok()?;
    String::from_utf8_lossy(&o.stdout)
        .split_whitespace()
        .next()
        .map(String::from)
}

/// SHA-256 of a file, cached by path, size and mtime (a shard takes ~1 min to hash from disk).
pub fn sha256_file(p: &Path) -> Option<String> {
    let md = std::fs::metadata(p).ok()?;
    let mtime = md
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos() as u64;
    let cache = Path::new(&std::env::var("HOME").ok()?).join(".cache/amd-engine/sha256.json");
    let mut c: Map<String, Value> = std::fs::read(&cache)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let key = p.canonicalize().ok()?.to_string_lossy().into_owned();
    if let Some(e) = c.get(&key)
        && e["size"] == md.len()
        && e["mtime_ns"] == mtime
        && let Some(h) = e["sha256"].as_str()
    {
        return Some(h.to_string());
    }
    eprintln!("benchrun: hashing {key} (cached afterwards)");
    let h = cmd("sha256sum", &[&key])?
        .split_whitespace()
        .next()?
        .to_string();
    c.insert(
        key,
        json!({"size": md.len(), "mtime_ns": mtime, "sha256": h}),
    );
    let _ = std::fs::create_dir_all(cache.parent()?);
    let _ = std::fs::write(&cache, serde_json::to_vec_pretty(&c).ok()?);
    Some(h)
}

fn model(path: &Path, selected: Option<&gguf::Model>) -> Value {
    let paths = match selected {
        Some(m) => m.files.iter().map(|file| file.path.clone()).collect(),
        None => gguf::shard_paths(path),
    };
    let shards: Vec<Value> = paths
        .iter()
        .map(|s| {
            json!({
                "file": s.file_name().map(|n| n.to_string_lossy().into_owned()),
                "size": std::fs::metadata(s).ok().map(|m| m.len()),
                "sha256": sha256_file(s),
            })
        })
        .collect();
    let base = selected
        .is_none()
        .then(|| gguf::Model::open(path).ok())
        .flatten();
    let tpl = selected
        .or(base.as_ref())
        .and_then(|m| m.kv_str("tokenizer.chat_template").ok());
    json!({
        "shards": shards,
        "chat_template_sha256": tpl.and_then(|t| sha256_stdin(t.as_bytes())),
    })
}

/// The environment block. `run` holds the runner's own settings.
pub fn env_block(model_path: &Path, run: Value) -> Value {
    environment(model(model_path, None), run)
}

fn environment(weights: Value, run: Value) -> Value {
    json!({
        "type": "env",
        "time": cmd("date", &["-Iseconds"]),
        "git": git(),
        "model": weights,
        "system": system(),
        "gpu": gpu_now(),
        "run": run,
    })
}

/// A JSONL result file.
pub struct Jsonl {
    f: std::fs::File,
    pub path: PathBuf,
    t0: Instant,
    rows: usize,
}

impl Jsonl {
    /// Creates `path` (and its directory) and writes the environment block as its first line.
    pub fn create(path: impl AsRef<Path>, model_path: &Path, run: Value) -> std::io::Result<Jsonl> {
        Self::start(path, env_block(model_path, run))
    }

    /// Validate the endpoint before creating or truncating its results file.
    pub fn endpoint(
        path: impl AsRef<Path>,
        model_path: &Path,
        table: Option<&Path>,
        run: Value,
    ) -> std::io::Result<Jsonl> {
        let server = &run["server"]["entry"]["meta"]["engine"]["ngram"];
        let weights = ngram::manifest(model_path, table, server).map_err(std::io::Error::other)?;
        Self::start(path, environment(weights, run))
    }

    fn start(path: impl AsRef<Path>, env: Value) -> std::io::Result<Jsonl> {
        let path = path.as_ref().to_path_buf();
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let mut j = Jsonl {
            f: std::fs::File::create(&path)?,
            path,
            t0: Instant::now(),
            rows: 0,
        };
        j.line(env)?;
        Ok(j)
    }

    fn line(&mut self, v: Value) -> std::io::Result<()> {
        writeln!(self.f, "{v}")?;
        self.f.flush()
    }

    /// One result; `"type": "row"` is put first.
    pub fn row(&mut self, v: Value) -> std::io::Result<()> {
        let mut m = Map::new();
        m.insert("type".into(), json!("row"));
        if let Value::Object(o) = v {
            m.extend(o);
        }
        self.rows += 1;
        self.line(Value::Object(m))
    }

    /// The closing line: memory counters after the run, wall time, row count, and `extra`.
    pub fn end(mut self, extra: Value) -> std::io::Result<PathBuf> {
        let mut m = Map::new();
        m.insert("type".into(), json!("end"));
        m.insert("time".into(), json!(cmd("date", &["-Iseconds"])));
        m.insert("wall_s".into(), json!(self.t0.elapsed().as_secs_f64()));
        m.insert("rows".into(), json!(self.rows));
        m.insert("gpu".into(), gpu_now());
        if let Value::Object(o) = extra {
            m.extend(o);
        }
        self.line(Value::Object(m))?;
        Ok(self.path)
    }
}

/// Quantile `q` of sorted values, linear between the closest ranks (numpy's default).
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    let h = (sorted.len() - 1) as f64 * q;
    let (lo, f) = (h.floor() as usize, h.fract());
    sorted[lo] + f * (sorted[(lo + 1).min(sorted.len() - 1)] - sorted[lo])
}

/// n / min / p10 / median / p90 / max of `v` (TODO B2; the server's `timings.round_ms` uses the same
/// definition). `null` without values.
pub fn spread(v: &[f64]) -> Value {
    let mut v: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return Value::Null;
    }
    v.sort_by(f64::total_cmp);
    json!({
        "n": v.len(),
        "min": v[0],
        "p10": quantile(&v, 0.1),
        "median": quantile(&v, 0.5),
        "p90": quantile(&v, 0.9),
        "max": v[v.len() - 1],
    })
}

/// "min / p10 / median / p90 / max" of a [`spread`], one decimal.
pub fn spread_line(s: &Value) -> String {
    ["min", "p10", "median", "p90", "max"]
        .iter()
        .map(|k| format!("{:.1}", s[k].as_f64().unwrap_or(f64::NAN)))
        .collect::<Vec<_>>()
        .join(" / ")
}

/// `path` with its extension replaced by `jsonl` (the JSONL beside a runner's TSV).
pub fn beside(path: &str) -> PathBuf {
    Path::new(path).with_extension("jsonl")
}
