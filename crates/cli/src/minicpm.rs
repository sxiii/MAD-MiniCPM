//! CPU-side CLI path for MiniCPM-V 4.7 (GGUF arch `qwen35moe`): `info`, `quant-check`,
//! `tokenize`, `render` — no GPU, no ngram table, no MTP. Spec: `research/01-minicpmv47-spec.md`.

use std::io::Read;
use std::path::PathBuf;

fn fail(msg: &str) -> ! {
    eprintln!("amd-engine: {msg}");
    std::process::exit(2)
}

pub fn run(model_path: PathBuf, args: Vec<String>) {
    let m = model::gguf::Model::open(&model_path)
        .unwrap_or_else(|e| fail(&format!("cannot open model: {e}")));
    let w = model::minicpm::MiniWeights::from_gguf(m)
        .unwrap_or_else(|e| fail(&format!("cannot load model: {e}")));
    let c = &w.cfg;
    let shown = model_path.display();
    match args.first().map(String::as_str) {
        Some("info") => {
            let census: Vec<String> = model::verify::census(&w.model)
                .iter()
                .map(|(ty, n)| format!("{n} {ty:?}"))
                .collect();
            println!("model    {shown}");
            println!("flavor   qwen35moe (MiniCPM-V 4.7 35B A3B)");
            println!("tensors  {}  [{}]", w.model.tensors().len(), census.join(", "));
            println!(
                "layers   {} trunk ({} GDN, {} attention), no MTP block",
                c.n_layer,
                c.recurrent.iter().filter(|&&r| r).count(),
                c.recurrent.iter().filter(|&&r| !r).count()
            );
            println!(
                "embd     {}  heads {}/{} x {}  experts {} top-{} ff {} (shared {})",
                c.n_embd,
                c.n_head,
                c.n_head_kv,
                c.head_dim,
                c.n_expert,
                c.n_expert_used,
                c.expert_ff,
                c.shared_ff
            );
            println!(
                "ssm      conv {} state {} groups {} dt_rank {} inner {}",
                c.ssm_conv_kernel, c.ssm_state, c.ssm_groups, c.ssm_dt_rank, c.ssm_inner
            );
            println!(
                "rope     {} dims sections {:?} order {:?} theta {}",
                c.rope_dims, c.rope_sections, c.rope_section_order, c.rope_freq_base
            );
            println!(
                "context  {}  vocab {}  eos {} pad {}",
                c.context_train, c.vocab, c.eos, c.pad
            );
        }
        Some("quant-check") => {
            println!(
                "MiniCPM (qwen35moe): {} tensors; every view passed shape verification \
                 against research/01-minicpmv47-spec.md §2. Weight contents and inference \
                 were not tested.",
                w.model.tensors().len()
            );
        }
        Some("tokenize") => {
            let special = args.iter().any(|a| a == "--special");
            let text = args
                .iter()
                .skip(1)
                .find(|a| *a != "--special")
                .cloned()
                .unwrap_or_else(|| "-".into());
            let text = if text == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s).unwrap();
                s
            } else {
                text
            };
            let tok = tokenizer::Tokenizer::from_gguf(&w.model)
                .unwrap_or_else(|e| fail(&e));
            println!("{:?}", tok.encode(&text, special));
        }
        Some("render") => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).unwrap();
            let req: serde_json::Value = serde_json::from_str(&s).expect("request JSON");
            let t = template::ChatTemplate::from_gguf(&w.model)
                .unwrap_or_else(|e| fail(&format!("chat template: {e}")));
            let tools = req.get("tools").map(template::normalize_tools);
            let prompt = t
                .render(
                    &template::normalize_messages(&req["messages"]),
                    tools.as_ref(),
                    None,
                    true,
                )
                .unwrap_or_else(|e| fail(&format!("template error: {e}")));
            let tok = tokenizer::Tokenizer::from_gguf(&w.model)
                .unwrap_or_else(|e| fail(&e));
            let ids = tok.encode(&prompt, true);
            println!("{prompt}\n---\n{} tokens: {ids:?}", ids.len());
        }
        _ => fail("unknown command"),
    }
}