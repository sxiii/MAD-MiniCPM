//! TEMP diagnostic (CPU only): every tower tensor's range, and how many values the f16
//! operand conversion turns into Inf/NaN. Run: cargo test -p engine --release --test mmproj_scan
//! -- --ignored --nocapture
use std::path::PathBuf;

#[test]
#[ignore]
fn scan() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = std::env::var("MMPROJ")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join("mmproj-model-f16.gguf"));
    let m = gguf::Model::open(p).unwrap();
    let mut worst_over = 0f32;
    let mut n_over = 0usize;
    let mut n_nan = 0usize;
    let mut n_inf = 0usize;
    for t in m.tensors() {
        let name = t.name.clone();
        if !(name.starts_with("v.") || name.starts_with("mm.")) {
            continue;
        }
        let v = quant::dequantize_rows(&m, t, 0, t.n_rows());
        let mut mx = 0f32;
        for &x in &v {
            if x.is_nan() {
                n_nan += 1;
            } else if x.is_infinite() {
                n_inf += 1;
            } else {
                let a = x.abs();
                mx = mx.max(a);
                if a > 65504.0 {
                    n_over += 1;
                    worst_over = worst_over.max(a);
                }
            }
        }
        if t.n_rows() > 4608 || name.ends_with(".weight") && (name.contains("ffn_up") || name.contains("mm.")) {
            println!("{name:<44} [{}][{}]", t.n_rows(), t.row_len());
        }
        if mx > 100.0 || n_over + n_nan + n_inf > 0 {
            println!("{name:<44} {:>10} rows×{}  max|x| {mx:.1}", t.n_rows(), t.row_len());
        }
    }
    println!("f16 overflow: {n_over} values (worst {worst_over}), NaN {n_nan}, Inf {n_inf}");
    assert_eq!(n_over + n_nan + n_inf, 0, "weights do not fit f16 operands");
}