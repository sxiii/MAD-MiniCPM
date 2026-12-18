//! Image cells in a prefill chunk (TODO V6): the vision tower's rows in place of token embeddings, in the
//! residual (`pf_embed_rows`) and in the MTP input (`pf_mtp_in_rows`). Text chunks record none of this.

use super::*;

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedRowsArgs {
    mask: u64,
    rows: u64,
    res: u64,
}
unsafe impl Args for EmbedRowsArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MtpRowsArgs {
    mask: u64,
    rows: u64,
    enorm: u64,
    cat: u64,
    cat_lo: u64,
    eps: f32,
    pad: u32,
}
unsafe impl Args for MtpRowsArgs {}

/// Kernels and host-written inputs for image cells, built with the first image chunk.
pub(super) struct PfImg {
    embed: Kernel,
    /// `pf_mtp_in_rows` for the batched MTP input (f16 tiles) and for the per-token one (f32).
    mtp: [Kernel; 2],
    /// u32 [PF_MAX]: 1 at image columns (BAR).
    mask: Buffer,
    /// f32 [PF_MAX][2048]: the embedding rows of image columns (host memory: read once per chunk).
    rows: Buffer,
}

impl PfImg {
    pub(super) fn new(gpu: &Gpu) -> Result<PfImg> {
        Ok(PfImg {
            embed: gpu.kernel("pf_embed_rows", kernels::PF_EMBED_ROWS, 32, &[])?,
            mtp: [
                gpu.kernel("pf_mtp_in_rows", kernels::PF_MTP_IN_ROWS, 32, &[0])?,
                gpu.kernel("pf_mtp_in_rows", kernels::PF_MTP_IN_ROWS, 32, &[1])?,
            ],
            mask: gpu.buffer(Heap::Bar, u64::from(pf_max()) * 4)?,
            rows: gpu.buffer(Heap::Host, u64::from(pf_max()) * 2048 * 4)?,
        })
    }

    pub(super) fn destroy(self, gpu: &Gpu) {
        gpu.destroy_kernel(self.embed);
        for k in self.mtp {
            gpu.destroy_kernel(k);
        }
        gpu.free(self.mask);
        gpu.free(self.rows);
    }

    /// Writes mask and rows of a chunk of `n` columns: `images` = (first column, rows `[k][2048]`).
    pub(super) fn stage(&mut self, n: u32, images: &[(usize, &[f32])]) {
        // SAFETY: the GPU is idle between chunks
        let mask = unsafe { self.mask.bytes_mut() };
        mask[..n as usize * 4].fill(0);
        for &(col, rows) in images {
            let k = rows.len() / 2048;
            assert!(
                rows.len() % 2048 == 0 && col + k <= n as usize,
                "image rows beyond the chunk"
            );
            for w in mask[col * 4..(col + k) * 4].chunks_exact_mut(4) {
                w.copy_from_slice(&1u32.to_le_bytes());
            }
            let dst = unsafe { self.rows.bytes_mut() };
            // SAFETY: plain f32 → bytes
            dst[col * 8192..(col + k) * 8192].copy_from_slice(unsafe {
                std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4)
            });
        }
    }

    /// After `embed`: the residual rows of image columns.
    pub(super) fn record_embed(&self, r: &mut Recorder<'_>, n: u32, res: u64) {
        r.dispatch(
            &self.embed,
            [8, n, 1],
            &EmbedRowsArgs {
                mask: self.mask.addr,
                rows: self.rows.addr,
                res,
            },
        );
    }

    /// After the MTP input of the tile at `offset`: the embedding half of image tokens, into the f16
    /// tiles `cat` (+ `cat_lo`) of the batched input or, `f32`, into the per-token input `cat`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_mtp(
        &self,
        r: &mut Recorder<'_>,
        n: u32,
        offset: u32,
        enorm: u64,
        cat: u64,
        cat_lo: u64,
        eps: f32,
        f32: bool,
    ) {
        r.dispatch(
            &self.mtp[f32 as usize],
            [4, n, 1],
            &MtpRowsArgs {
                mask: self.mask.addr + 4 * u64::from(offset),
                rows: self.rows.addr + 8192 * u64::from(offset),
                enorm,
                cat,
                cat_lo,
                eps,
                pad: 0,
            },
        );
    }
}
