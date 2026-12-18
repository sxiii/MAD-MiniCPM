//! Prints the environment block of `benchrun` (TODO B1) as one JSON object, without a run: to see what
//! a result file will record, and to fill the shard hash cache before a GPU run.
//!
//!   cargo run -p benchrun --release --bin bench-env [-- MODEL.gguf]

fn main() {
    let model = std::env::args()
        .nth(1)
        .map_or_else(benchrun::default_model, Into::into);
    let v = benchrun::env_block(&model, serde_json::json!({"runner": "bench-env"}));
    println!("{}", serde_json::to_string_pretty(&v).unwrap());
}
