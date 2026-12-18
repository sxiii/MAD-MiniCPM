//! Weight placement and upload (TODO 4.3, `research/05-memory-plan.md` §2).
//!
//! - By default every shard-1 tensor goes to the device in the file's native block format, in file order
//!   (which keeps each layer's tensors together), packed into arenas of ≤ 2 GiB, 256-byte aligned.
//! - `token_embd.weight` goes to the BAR heap (device memory, read by the MTP draft chain) when that heap
//!   has room, else to the device heap.
//! - The PLE n-gram table (shard 2) stays on the host (mmap).
//! - [`verify`] hashes every tensor on the GPU and compares with the same hash of the mmapped file.

use gguf::{GgmlType, Model};
use gpu::{Arena, Args, Gpu, Heap, Result, Staging, kernels};
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

/// Tensors that never go to the GPU.
pub const HOST_ONLY: &[&str] = &["per_layer_token_embd.weight"];
/// Tensors placed in the BAR heap.
pub const BAR: &[&str] = &["token_embd.weight"];
const STAGING: u64 = 64 << 20;
/// BAR bytes that must stay free after the weights for [`load`] to use that heap.
const BAR_KEEP: u64 = 64 << 20;

mod plan;
pub use plan::*;

/// A tensor resident on the GPU.
#[derive(Clone, Debug)]
pub struct DeviceTensor {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
    pub bytes: u64,
    pub heap: Heap,
    pub arena: usize,
    pub offset: u64,
    /// Device address of the first byte.
    pub addr: u64,
}

pub struct DeviceWeights {
    pub arenas: Vec<Arena>,
    pub tensors: Vec<DeviceTensor>,
    index: HashMap<String, usize>,
    /// `adapter.lora.alpha` of the LoRA adapter merged in ([`load_adapter`]); 0 = no adapter.
    pub lora_alpha: f32,
}

impl DeviceWeights {
    pub fn get(&self, name: &str) -> Option<&DeviceTensor> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }
    pub fn free(self, gpu: &Gpu) {
        for a in self.arenas {
            gpu.free(a.buffer);
        }
    }

    /// Adds every tensor and arena of `other` (a [`load_adapter`] result) to this one; the adapter's
    /// alpha becomes [`DeviceWeights::lora_alpha`].
    pub fn merge(&mut self, mut other: DeviceWeights) {
        assert!(self.lora_alpha == 0.0, "two LoRA adapters cannot be merged");
        let arena_base = self.arenas.len();
        let tensor_base = self.tensors.len();
        self.arenas.append(&mut other.arenas);
        for t in other.tensors.iter_mut() {
            t.arena += arena_base;
        }
        self.tensors.append(&mut other.tensors);
        for (i, t) in self.tensors[tensor_base..].iter().enumerate() {
            self.index.insert(t.name.clone(), tensor_base + i);
        }
        self.lora_alpha = other.lora_alpha;
    }
}

#[derive(Debug, Clone)]
pub struct LoadReport {
    pub device_bytes: u64,
    pub bar_bytes: u64,
    pub host_bytes: u64,
    pub tensors: usize,
    pub arenas: usize,
    /// Wall time of allocation + upload (until the last copy landed).
    pub upload_s: f64,
}

/// Allocates the arenas of [`plan`] and uploads every tensor. Fails before allocating anything if
/// the device budget lacks `reserve` bytes of headroom on top of the weights.
pub fn load(gpu: &Gpu, model: &Model, reserve: u64) -> Result<(DeviceWeights, LoadReport)> {
    load_experts(gpu, model, reserve, 0)
}

/// Experimental placement for smaller cards. The GPU still computes all expert products.
pub fn load_experts(
    gpu: &Gpu,
    model: &Model,
    reserve: u64,
    layers: usize,
) -> Result<(DeviceWeights, LoadReport)> {
    let mut p = plan_experts(model, true, layers);
    if gpu
        .check_budget(Heap::Bar, p.bytes(Heap::Bar), BAR_KEEP)
        .is_err()
    {
        p = plan_experts(model, false, layers);
    }
    // With full ReBAR the embedding and device weights can share a physical heap.
    let mut need = p.bytes(Heap::Device);
    let device = gpu.heap_index(Heap::Device)?;
    if gpu.heap_index(Heap::Bar)? == device {
        need += p.bytes(Heap::Bar);
    }
    gpu.check_budget(Heap::Device, need, reserve)?;
    if layers > 0 {
        let host = gpu.heap_index(Heap::Host)?;
        if host == device || host == gpu.heap_index(Heap::Bar)? {
            return Err(gpu::Error::Missing(
                "host experts need a separate system memory heap".into(),
            ));
        }
        // Double-buffered staging plus headroom for other host allocations.
        gpu.check_budget(Heap::Host, p.bytes(Heap::Host), (2 * STAGING) + reserve)?;
    }
    // The n-gram table is read by row on the host for every token; from a cold page cache that is one
    // disk read per row (0.4–0.7 ms per token measured 2026-12-06 with 1.7 of 10.7 GiB cached, against
    // 0.02 ms warm). Read the whole table into the page cache in the background.
    for t in model.tensors() {
        if HOST_ONLY.contains(&t.name.as_str()) {
            model.prefetch(t);
        }
    }
    load_planned(gpu, model, p)
}

/// Fills `out` with a tensor's bytes from `at` by file reads on [`gguf::READ_LANES`] parallel streams
/// (not through the mmap: see [`Model::read_at`]).
fn read(model: &Model, t: &gguf::TensorInfo, at: u64, out: &mut [u8]) -> Result<()> {
    let part = out.len().div_ceil(gguf::READ_LANES).max(1 << 20);
    out.par_chunks_mut(part)
        .enumerate()
        .try_for_each(|(k, c)| model.read_at(t, at + (k * part) as u64, c, k))
        .map_err(|e| gpu::Error::Io(format!("{}: {e}", t.name)))
}

fn load_planned(gpu: &Gpu, model: &Model, p: Plan) -> Result<(DeviceWeights, LoadReport)> {
    let t0 = Instant::now();
    let mut arenas = Vec::with_capacity(p.arenas.len());
    let result = (|| {
        for &(heap, size) in &p.arenas {
            arenas.push(gpu.arena(heap, size)?);
        }
        let mut st = Staging::new(gpu, STAGING)?;
        let result = upload(gpu, model, &p, &mut arenas, &mut st);
        // Wait for earlier uploads even if a later file read failed.
        st.destroy(gpu);
        result
    })();
    let tensors = match result {
        Ok(tensors) => tensors,
        Err(e) => {
            for a in arenas {
                gpu.free(a.buffer);
            }
            return Err(e);
        }
    };
    let index = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();
    let report = LoadReport {
        device_bytes: p.bytes(Heap::Device),
        bar_bytes: p.bytes(Heap::Bar),
        host_bytes: p.bytes(Heap::Host),
        tensors: tensors.len(),
        arenas: arenas.len(),
        upload_s: t0.elapsed().as_secs_f64(),
    };
    Ok((
        DeviceWeights {
            arenas,
            tensors,
            index,
            lora_alpha: 0.0,
        },
        report,
    ))
}

/// Loads a LoRA adapter GGUF (`adapter.type = "lora"`) into device arenas for [`DeviceWeights::merge`].
/// The whole adapter is small (tens of MB of f16); no BAR or host placement is involved.
pub fn load_adapter(gpu: &Gpu, model: &Model) -> Result<DeviceWeights> {
    match model.kv("adapter.type") {
        Some(gguf::Value::Str(s)) if s == "lora" => {}
        _ => {
            return Err(gpu::Error::Missing(
                "not a LoRA adapter: adapter.type is missing or not \"lora\"".into(),
            ));
        }
    }
    let p = plan(model);
    let mut need = p.bytes(Heap::Device);
    if gpu.heap_index(Heap::Bar)? == gpu.heap_index(Heap::Device)? {
        need += p.bytes(Heap::Bar);
    }
    gpu.check_budget(Heap::Device, need, 0)?;
    let (mut dw, _) = load_planned(gpu, model, p)?;
    dw.lora_alpha = model.kv_f64("adapter.lora.alpha").unwrap_or(1.0) as f32;
    Ok(dw)
}

fn upload(
    gpu: &Gpu,
    model: &Model,
    p: &Plan,
    arenas: &mut [Arena],
    st: &mut Staging,
) -> Result<Vec<DeviceTensor>> {
    // `LOAD_MMAP=1`: copy from the mapping as before 2026-12-08, for the A/B of the two paths.
    let mmap = std::env::var_os("LOAD_MMAP").is_some();
    let ts = model.tensors();
    let mut tensors = Vec::with_capacity(p.placements.len());
    for pl in &p.placements {
        let t = &ts[pl.tensor];
        let a = &mut arenas[pl.arena];
        if mmap {
            st.upload(gpu, &a.buffer, pl.offset, model.data(t))?;
        } else {
            st.upload_with(gpu, &a.buffer, pl.offset, t.n_bytes(), |at, out| {
                read(model, t, at, out)
            })?;
        }
        a.used = a.used.max(pl.offset + pl.bytes);
        tensors.push(DeviceTensor {
            name: t.name.clone(),
            ty: t.ty,
            dims: t.dims.clone(),
            bytes: pl.bytes,
            heap: pl.heap,
            arena: pl.arena,
            offset: pl.offset,
            addr: a.buffer.addr + pl.offset,
        });
    }
    st.flush(gpu)?;
    Ok(tensors)
}

/// Order-independent hash of a byte range; identical to `kernels/checksum.comp`.
pub fn cpu_hash(bytes: &[u8]) -> [u32; 2] {
    let (mut a, mut b) = (0u32, 0u32);
    let mut i = 0u32;
    let mut it = bytes.chunks_exact(4);
    for w in &mut it {
        let w = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        a = a.wrapping_add(w.wrapping_mul(i.wrapping_mul(0x9E37_79B1) | 1));
        b = b.wrapping_add(w ^ i.wrapping_mul(0x85EB_CA77));
        i = i.wrapping_add(1);
    }
    let r = it.remainder();
    if !r.is_empty() {
        let mut t = [0u8; 4];
        t[..r.len()].copy_from_slice(r);
        let w = u32::from_le_bytes(t);
        a = a.wrapping_add(w.wrapping_mul(i.wrapping_mul(0x9E37_79B1) | 1));
        b = b.wrapping_add(w ^ i.wrapping_mul(0x85EB_CA77));
    }
    [a, b]
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HashArgs {
    src: u64,
    dst: u64,
    nbytes: u32,
    slot: u32,
}
unsafe impl Args for HashArgs {}

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub checked: usize,
    pub bytes: u64,
    /// Names of tensors whose device hash differs from the file.
    pub mismatches: Vec<String>,
    pub gpu_s: f64,
    pub cpu_s: f64,
}

/// Hashes every resident tensor on the GPU and compares with the mmapped file.
pub fn verify(gpu: &Gpu, model: &Model, w: &DeviceWeights) -> Result<VerifyReport> {
    let n = w.tensors.len();
    let out = gpu.buffer(Heap::Bar, (n * 8) as u64)?;
    let k = gpu.kernel("checksum", kernels::CHECKSUM, 32, &[])?;
    let t0 = Instant::now();
    let r = gpu.once(|r| {
        r.fill(&out, 0, (n * 8) as u64, 0);
        r.barrier();
        for (slot, t) in w.tensors.iter().enumerate() {
            let words = t.bytes.div_ceil(4) as u32;
            let groups = words.div_ceil(256).min(96 * 8);
            r.dispatch(
                &k,
                [groups, 1, 1],
                &HashArgs {
                    src: t.addr,
                    dst: out.addr,
                    nbytes: t.bytes as u32,
                    slot: slot as u32,
                },
            );
        }
        r.barrier_host();
    });
    let gpu_s = t0.elapsed().as_secs_f64();
    let mut got = vec![0u8; n * 8];
    let r = r.and_then(|_| gpu.download(&out, 0, &mut got));
    gpu.destroy_kernel(k);
    gpu.free(out);
    r?;
    let t1 = Instant::now();
    let want: Vec<[u32; 2]> = w
        .tensors
        .par_iter()
        .map(|t| cpu_hash(model.data(model.tensor(&t.name).expect("tensor"))))
        .collect();
    let cpu_s = t1.elapsed().as_secs_f64();
    let mut mismatches = Vec::new();
    for (i, t) in w.tensors.iter().enumerate() {
        let g = [
            u32::from_le_bytes(got[8 * i..8 * i + 4].try_into().unwrap()),
            u32::from_le_bytes(got[8 * i + 4..8 * i + 8].try_into().unwrap()),
        ];
        if g != want[i] {
            mismatches.push(t.name.clone());
        }
    }
    Ok(VerifyReport {
        checked: n,
        bytes: w.tensors.iter().map(|t| t.bytes).sum(),
        mismatches,
        gpu_s,
        cpu_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_tail_and_order() {
        assert_eq!(cpu_hash(&[]), [0, 0]);
        // a 5-byte input equals the 8-byte input with three zero bytes appended
        assert_eq!(
            cpu_hash(&[1, 2, 3, 4, 5]),
            cpu_hash(&[1, 2, 3, 4, 5, 0, 0, 0])
        );
        assert_ne!(
            cpu_hash(&[1, 2, 3, 4, 5, 6, 7, 8]),
            cpu_hash(&[5, 6, 7, 8, 1, 2, 3, 4])
        );
    }
}
