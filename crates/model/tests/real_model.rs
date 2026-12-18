use model::{Mixer, Weights};

fn open() -> Option<Weights> {
    let p = gguf::locate::model_path();
    p.exists().then(|| Weights::open(&p).unwrap())
}

#[test]
fn config_and_coverage() {
    let Some(w) = open() else {
        return eprintln!("model absent, skipped");
    };
    let c = &w.cfg;
    assert_eq!(c.rope_sections, [11, 11, 10, 0]);
    assert_eq!(c.rope_freq_base, 10_000_000.0);
    assert_eq!(
        (c.eos, c.pad, c.ple_eos, c.ple_image),
        (248046, 248044, 248044, 248056)
    );
    assert_eq!(c.recurrent.iter().filter(|&&r| r).count(), 30);
    assert!(
        matches!(w.layers[3].mixer, Mixer::Attn(_)) && matches!(w.layers[0].mixer, Mixer::Gdn(_))
    );
    assert!(w.layers[1].ple.is_some() && w.layers.iter().filter(|l| l.ple.is_some()).count() == 1);
    // every tensor in the file is referenced by some view, and nothing else
    let refd = w.referenced_tensors();
    let all: std::collections::BTreeSet<String> =
        w.model.tensors().iter().map(|t| t.name.clone()).collect();
    let missing: Vec<_> = all.difference(&refd).collect();
    assert!(missing.is_empty(), "unreferenced tensors: {missing:?}");
    assert_eq!(refd, all);
}

#[test]
fn fused_views_are_exact_row_slices() {
    let Some(w) = open() else {
        return eprintln!("model absent, skipped");
    };
    let m = &w.model;
    let Mixer::Gdn(g) = &w.layers[0].mixer else {
        panic!()
    };
    let full = model::View::whole(&g.qkv.t);
    // last row of v == row 8191 of the fused tensor; first row of z == row 8192
    assert_eq!(g.v.dequant_rows(m, 4095, 1), full.dequant_rows(m, 8191, 1));
    assert_eq!(g.z.dequant_rows(m, 0, 1), full.dequant_rows(m, 8192, 1));
    assert_eq!(g.k.dequant_rows(m, 0, 1), full.dequant_rows(m, 2048, 1));
    let ba = model::View::whole(&g.alpha.t);
    assert_eq!(g.alpha.dequant_rows(m, 0, 1), ba.dequant_rows(m, 32, 1));
    let h = &w.layers[5].hc_ffn;
    let di = model::View::whole(&h.inject.t);
    assert_eq!(h.inject.dequant(m), di.dequant_rows(m, 256, 4));
    assert_eq!(h.down.dequant_rows(m, 255, 1), di.dequant_rows(m, 255, 1));
    let Mixer::Attn(a) = &w.layers[3].mixer else {
        panic!()
    };
    assert_eq!(
        a.gate_head(15).dequant_rows(m, 255, 1),
        model::View::whole(&a.q_gate.t).dequant_rows(m, 8191, 1)
    );
    // expert views: expert 255 of down ends at the last row
    let d = &w.layers[0].moe.down;
    assert_eq!(d.expert(255).row0 + d.expert(255).rows, d.t.n_rows());
    assert_eq!((d.rows_per_expert, d.t.row_len()), (2048, 512));
    assert_eq!(
        (
            w.layers[0].moe.gate.rows_per_expert,
            w.layers[0].moe.gate.t.row_len()
        ),
        (512, 2048)
    );
}
