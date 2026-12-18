//! A byte vocabulary and minimal template, with no tensors or model download.
use model::gguf::Model;
use std::sync::OnceLock;

fn string(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

pub(super) fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(8u64.to_le_bytes());
        for (k,v) in [
            ("tokenizer.ggml.model","gpt2"), ("tokenizer.ggml.pre","qwen4"),
            ("tokenizer.chat_template","{% for m in messages %}{{ m.content }}{% endfor %}<think>{% if not enable_thinking %}</think>{% endif %}"),
        ] {
            string(&mut b,k);
            b.extend(8u32.to_le_bytes());
            string(&mut b,v);
        }
        let controls = ["<|im_end|>","<|endoftext|>","<think>","</think>","<tool_call>","</tool_call>","<|im_start|>"];
        let len = 256 + controls.len() as u64;
        for (k,ty,n) in [("tokens",8u32,len), ("token_type",5,len), ("merges",8,0)] {
            string(&mut b,&format!("tokenizer.ggml.{k}"));
            b.extend(9u32.to_le_bytes());
            b.extend(ty.to_le_bytes());
            b.extend(n.to_le_bytes());
            if ty==5 {
                for i in 0..n { b.extend(if i<256 {1i32} else {3}.to_le_bytes()); }
            } else if n>0 {
                let mut next = 256;
                for i in 0..256 {
                    let c = if matches!(i,33..=126|161..=172|174..=255) { i } else {next+=1; next-1};
                    string(&mut b, &char::from_u32(c).unwrap().to_string());
                }
                for c in controls { string(&mut b,c); }
            }
        }
        for (k,id) in [("eos",256u32),("padding",257)] {
            string(&mut b,&format!("tokenizer.ggml.{k}_token_id"));
            b.extend(4u32.to_le_bytes());
            b.extend(id.to_le_bytes());
        }
        b.resize(b.len().next_multiple_of(32),0);
        let path = std::env::temp_dir().join(format!("http-test-{}.gguf",std::process::id()));
        std::fs::File::create_new(&path).and_then(|mut f|std::io::Write::write_all(&mut f,&b)).unwrap();
        let m = Model::open(&path);
        std::fs::remove_file(path).unwrap();
        m.unwrap()
    })
}
