//! TODO: temporary — dump a GGUF's KV pairs and tensor list.
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let m = gguf::Model::open(&path).unwrap();
    if let Some(f) = m.files.first() {
        for (k, v) in &f.kv {
            let s = format!("{v:?}");
            let s = if s.len() > 300 { format!("{}...", &s[..300]) } else { s };
            println!("{k} = {s}");
        }
    }
    println!("--- tensors: {}", m.tensors().len());
    for t in m.tensors() {
        println!("{} {:?} {:?}", t.name, t.dims, t.ty);
    }
}