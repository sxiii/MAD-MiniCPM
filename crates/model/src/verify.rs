//! Is this the file the engine was built for? The hyperparameters are checked by `Config`; here the
//! number formats (another quant of the same model has the same shapes and would otherwise fail
//! deep inside a kernel, or not at all) and which MTP block the first shard carries.

mod layout;
pub use layout::mismatch;

use crate::{Error, Result};
use gguf::{GgmlType, Model};

/// `general.file_type` of the UD-IQ4_XS files (llama.cpp's `LLAMA_FTYPE_MOSTLY_IQ4_XS`).
const FILE_TYPE: u64 = 30;

/// Serving profiles are keyed by the verified layout, independent of the file's name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    Qwen4UdIq4Xs,
}

impl Layout {
    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen4UdIq4Xs => "Qwen4-35B-A3B UD-IQ4_XS",
        }
    }
}

/// How many tensors of each number format the two shards hold, most frequent first.
pub fn census(m: &Model) -> Vec<(GgmlType, usize)> {
    count_types(m.tensors().iter())
}

fn count_types<'a>(tensors: impl Iterator<Item = &'a gguf::TensorInfo>) -> Vec<(GgmlType, usize)> {
    let mut counts: Vec<(GgmlType, usize)> = Vec::new();
    for t in tensors {
        match counts.iter_mut().find(|(ty, _)| *ty == t.ty) {
            Some((_, n)) => *n += 1,
            None => counts.push((t.ty, 1)),
        }
    }
    counts.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| format!("{:?}", a.0).cmp(&format!("{:?}", b.0)))
    });
    counts
}

/// FNV-1a over the bytes of one small tensor of the MTP block (`blk.N.nextn.enorm.weight`, 8 KiB):
/// enough to tell the block's revisions apart without reading the file.
pub fn mtp_digest(m: &Model, n_layer: usize) -> Option<u64> {
    let t = m.tensor(&format!("blk.{n_layer}.nextn.enorm.weight"))?;
    Some(m.data(t).iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    }))
}

/// The 911 primary tensors, independent of the host table and MTP revision.
const CENSUS: [(GgmlType, usize); 8] = [
    (GgmlType::F32, 335),
    (GgmlType::Q8_0, 302),
    (GgmlType::Q6_K, 81),
    (GgmlType::IQ4_XS, 80),
    (GgmlType::Q5_K, 48),
    (GgmlType::Q4_K, 40),
    (GgmlType::BF16, 24),
    (GgmlType::F16, 1),
];

/// Which MTP block the first shard carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpRevision {
    /// Qwen's update of 2026-12-07: the block every current number was measured with.
    Update20261207,
    /// The block of the first upload (2026-12-04). Runs; its drafts are accepted less often.
    Original,
    /// Neither of the two.
    Unknown,
}

impl MtpRevision {
    pub fn name(self) -> &'static str {
        match self {
            MtpRevision::Update20261207 => "update of 2026-12-07",
            MtpRevision::Original => "original of 2026-12-04",
            MtpRevision::Unknown => "unknown",
        }
    }
}

/// The MTP block's revision, from [`mtp_digest`].
pub fn mtp_revision(m: &Model, n_layer: usize) -> MtpRevision {
    match mtp_digest(m, n_layer) {
        Some(0x9181_cb86_3690_6810) => MtpRevision::Update20261207,
        Some(0xf102_b983_229b_5157) => MtpRevision::Original,
        _ => MtpRevision::Unknown,
    }
}

fn spell(counts: &[(GgmlType, usize)]) -> String {
    let parts: Vec<String> = counts.iter().map(|(ty, n)| format!("{n} {ty:?}")).collect();
    parts.join(", ")
}

/// Refuses a file whose quantisation is not UD-IQ4_XS: by `general.file_type`, and by the number
/// format of every tensor, since the kernels are written for exactly these.
pub fn check(m: &Model) -> Result<Layout> {
    let not_it = "not the Unsloth UD-IQ4_XS quantisation this engine runs";
    let ft = m.kv_u64("general.file_type")?;
    if ft != FILE_TYPE {
        return Err(Error(format!(
            "{not_it}: general.file_type = {ft}, expected {FILE_TYPE}"
        )));
    }
    // Model::open rejects duplicate names. Together with the census this
    // verifies that every expected tensor is present in its proper place.
    if let Some(reason) = m.tensors().iter().find_map(mismatch) {
        return Err(Error(format!("{not_it}: {reason}")));
    }
    if m.tensor(crate::ngram::NAME).is_none() {
        return Err(Error(format!("missing {}", crate::ngram::NAME)));
    }
    let have = count_types(m.tensors().iter().filter(|t| t.name != crate::ngram::NAME));
    if have != CENSUS {
        return Err(Error(format!(
            "{not_it}: its primary tensors are {}, expected {}",
            spell(&have),
            spell(&CENSUS)
        )));
    }
    Ok(Layout::Qwen4UdIq4Xs)
}
