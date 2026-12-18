//! Sparse table fixtures exercise the directory, placement and individual rows only.
use gguf::{GgmlType, Model, TensorInfo, locate, shard_paths};
use model::{
    Weights,
    ngram::{NAME, ROWS},
    ple, verify,
};
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::{FileExt, symlink};
use std::path::{Path, PathBuf};

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let p = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("ngram-{name}-{}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }

    fn first(&self) -> Option<PathBuf> {
        let source = locate::model()?;
        let first = self.0.join("test-00001-of-00002.gguf");
        symlink(
            std::path::absolute(&shard_paths(&source)[0]).unwrap(),
            &first,
        )
        .unwrap();
        Some(first)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn string(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

const PAIR: [u32; 3] = [1, 2, 912];
const STANDALONE: [u32; 3] = [0, 1, 882];

fn fixture(path: &Path, split: [u32; 3], names: &[&str], ty: GgmlType, rows: u64) {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((names.len() as u64).to_le_bytes());
    b.extend(3u64.to_le_bytes());
    for (key, n) in ["split.no", "split.count", "split.tensors.count"]
        .into_iter()
        .zip(split)
    {
        string(&mut b, key);
        b.extend(4u32.to_le_bytes());
        b.extend(n.to_le_bytes());
    }
    for name in names {
        string(&mut b, name);
        b.extend(2u32.to_le_bytes());
        b.extend(128u64.to_le_bytes());
        b.extend(rows.to_le_bytes());
        b.extend(ty.id().to_le_bytes());
        b.extend(32u64.to_le_bytes());
    }
    b.resize(b.len().next_multiple_of(32) + 32, 0);
    let mut f = File::create(path).unwrap();
    f.write_all(&b).unwrap();
    if !names.is_empty() {
        f.set_len(b.len() as u64 + ty.row_bytes(128) * rows)
            .unwrap();
        if ty == GgmlType::BF16 {
            f.write_all(&0x3fc0u16.to_le_bytes()).unwrap();
            f.write_all_at(&0xc000u16.to_le_bytes(), f.metadata().unwrap().len() - 2)
                .unwrap();
        }
    }
}

#[test]
fn generic_opens_are_isolated_from_the_table_environment() {
    // Use a subprocess so concurrent tests never share a mutated environment.
    if let Some(p) = std::env::var_os("NGRAM_TEST_PROJECTOR") {
        let projector = Model::open(p).unwrap();
        assert_eq!(projector.tensors().len(), 1);
        assert!(projector.tensor(NAME).is_none());
        for path in locate::mmproj()
            .into_iter()
            .chain(locate::DFLASH_FILES.into_iter().filter_map(locate::dflash))
        {
            assert!(Model::open(path).unwrap().tensor(NAME).is_none());
        }
        if let Some(source) = locate::model() {
            assert!(!Weights::open(&source).unwrap().ngram.replacement);
        }
        return;
    }
    let dir = Folder::new("isolation");
    let table = dir.0.join("table.gguf");
    let projector = dir.0.join("mmproj.gguf");
    fixture(&table, STANDALONE, &[NAME], GgmlType::BF16, 1);
    fixture(&projector, [0, 1, 1], &["projector"], GgmlType::F32, 1);
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "generic_opens_are_isolated_from_the_table_environment",
        ])
        .env("NGRAM_TEST_PROJECTOR", projector)
        .env("AMD_ENGINE_NGRAM", table)
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn host_formats_are_confined_to_the_single_table_slot() {
    let mut t = TensorInfo {
        name: NAME.into(),
        ty: GgmlType::IQ4_NL,
        dims: vec![128, ROWS],
        offset: 0,
        shard: 1,
    };
    assert!(verify::mismatch(&t).is_none());
    t.ty = GgmlType::BF16;
    assert!(verify::mismatch(&t).is_none());
    for shard in [0, 2] {
        t.shard = shard;
        assert!(verify::mismatch(&t).is_some());
    }
    t.shard = 1;
    for ty in [GgmlType::F16, GgmlType::Q5_1, GgmlType::Q8_0] {
        t.ty = ty;
        assert!(verify::mismatch(&t).is_some());
    }
    t.ty = GgmlType::BF16;
    t.dims.swap(0, 1);
    assert!(verify::mismatch(&t).is_some());
    t.shard = 0;
    t.name = "blk.40.nextn.eh_proj.weight".into();
    t.dims = vec![4096, 2048];
    assert!(verify::mismatch(&t).is_some());
}

#[test]
fn replacement_validates_the_physical_file_before_swapping() {
    let dir = Folder::new("small");
    let first = dir.0.join("tiny-00001-of-00002.gguf");
    let second = &shard_paths(&first)[1];
    fixture(&first, [0, 2, 2], &["trunk"], GgmlType::F32, 1);
    fixture(second, [1, 2, 2], &[NAME], GgmlType::IQ4_NL, 2);
    let mut m = Model::open(&first).unwrap();
    let path = dir.0.join("other-00002-of-00002.gguf");
    for (names, rows) in [
        (vec![], 2),
        (vec![NAME, NAME], 2),
        (vec![NAME, "extra"], 2),
        (vec!["wrong"], 2),
        (vec![NAME], 3),
    ] {
        fixture(&path, STANDALONE, &names, GgmlType::BF16, rows);
        assert!(m.replace_tensor_file(NAME, &path).is_err());
        assert_eq!(m.files[1].path, *second);
        assert_eq!(m.tensor(NAME).unwrap().ty, GgmlType::IQ4_NL);
    }
    fixture(&path, STANDALONE, &[NAME], GgmlType::BF16, 2);
    let len = fs::metadata(&path).unwrap().len();
    File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(len - 1)
        .unwrap();
    assert!(m.replace_tensor_file(NAME, &path).is_err());
    fixture(&path, STANDALONE, &[NAME], GgmlType::BF16, 2);
    assert!(m.replace_tensor_file("trunk", &path).is_err());
    m.replace_tensor_file(NAME, &path).unwrap();
    assert_eq!(m.files.len(), 2);
    assert_eq!(m.files[1].path, path);
    assert_eq!(m.tensors().len(), 2);
    let t = m.tensor(NAME).unwrap();
    assert_eq!(t.shard, 1);
    assert_eq!(m.rows(t, 0, 1)[..2], 0x3fc0u16.to_le_bytes());
    let mut last = [0; 2];
    m.read_at(t, t.n_bytes() - 2, &mut last, 0).unwrap();
    assert_eq!(last, 0xc000u16.to_le_bytes());
}

#[test]
fn native_and_standalone_bf16_keep_the_same_trunk_and_gather() {
    let dir = Folder::new("routes");
    let Some(first) = dir.first() else { return };
    let second = &shard_paths(&first)[1];
    let other = dir.0.join("table.gguf_file");
    fixture(second, PAIR, &[NAME], GgmlType::BF16, ROWS);
    fixture(&other, STANDALONE, &[NAME], GgmlType::BF16, ROWS);
    let native = Weights::open(&first).unwrap();
    let stock = Weights::open(locate::model().unwrap()).unwrap();
    let swapped = Weights::open_with_ngram(locate::model().unwrap(), Some(&other), false).unwrap();
    assert!(!native.ngram.replacement && swapped.ngram.replacement);
    assert_eq!(swapped.model.files[1].path, other);
    let mut indices = [0; 16];
    indices[15] = ROWS - 1;
    for w in [&native, &swapped] {
        assert_eq!(w.layout, stock.layout);
        assert_eq!(w.model.tensors().len(), 912);
        assert_eq!(verify::check(&w.model).unwrap(), stock.layout);
        assert_eq!(
            verify::mtp_digest(&w.model, 40),
            verify::mtp_digest(&stock.model, 40)
        );
        assert_eq!(w.ngram.row_bytes, 256);
        assert_eq!(w.ngram.bytes, ROWS * 256);
        assert_eq!(w.ngram.mapped_bytes, w.ngram.offset + w.ngram.bytes);
        let emb = ple::embedding(w, &indices);
        assert_eq!(emb.len(), 2048);
        assert_eq!((emb[0], emb[2047]), (1.5, -2.0));
    }
    assert_eq!(
        ple::embedding(&native, &indices),
        ple::embedding(&swapped, &indices)
    );
    let original = &stock.model.files[1].path;
    let restored = Weights::open_with_ngram(&first, Some(original), false).unwrap();
    assert_eq!(restored.ngram.format, stock.ngram.format);
    for rows in ple::rows_for_sequence(
        &stock.cfg,
        &[1, 2, 3, stock.cfg.ple_eos, stock.cfg.ple_image],
    ) {
        assert_eq!(
            ple::embedding(&stock, &rows),
            ple::embedding(&restored, &rows)
        );
    }
}

#[test]
fn a_valid_replacement_cannot_repair_invalid_base_shards() {
    let dir = Folder::new("bad");
    let Some(first) = dir.first() else { return };
    let second = &shard_paths(&first)[1];
    let other = dir.0.join("valid.gguf");
    fixture(&other, STANDALONE, &[NAME], GgmlType::BF16, ROWS);
    let check = || assert!(Weights::open_with_ngram(&first, Some(&other), false).is_err());
    check();
    for (split, names, ty, rows) in [
        (PAIR, vec![], GgmlType::IQ4_NL, ROWS),
        (PAIR, vec![NAME, NAME], GgmlType::IQ4_NL, ROWS),
        (PAIR, vec!["wrong"], GgmlType::IQ4_NL, ROWS),
        (PAIR, vec![NAME], GgmlType::IQ4_NL, ROWS - 1),
        (PAIR, vec![NAME], GgmlType::Q8_0, ROWS),
        ([1, 3, 912], vec![NAME], GgmlType::IQ4_NL, ROWS),
        ([1, 2, 911], vec![NAME], GgmlType::IQ4_NL, ROWS),
    ] {
        fixture(second, split, &names, ty, rows);
        check();
    }
    fixture(second, PAIR, &[NAME], GgmlType::IQ4_NL, ROWS);
    fixture(&other, STANDALONE, &[NAME], GgmlType::Q8_0, ROWS);
    check();
}
