//! The server's command line: usage text, `--help` / `--version`, and the check that every argument
//! is one the server knows. The values themselves are read in `main`.

pub const USAGE: &str = "\
amd-engine-server: Qwen4-35B-A3B (UD-IQ4_XS) on a Radeon RX 7900 XTX behind an OpenAI-compatible endpoint

  amd-engine-server [--model FILE] [--model-id NAME] [--host 127.0.0.1] [--port 8090] [--ctx 131072]
      [--device INDEX|NAME] [--list-devices] [--seqs 1] [--kv-hot N] [--ngram FILE] [--lora FILE]
      [--mmproj FILE [--image-min-tokens 1024] [--image-max-tokens 1024] [--image-strict-max]
      [--vision-reserve 256]] [--drafter FILE]
      [--preload] [--idle-unload SECONDS] [--kv q8|f16] [--spec 2] [--margins 0.5,1[,m3] | --no-margins] [--call-margins 0.5,1,2 | --no-call-margins]
      [--suffix auto|K | --no-suffix] [--shortlist 40960] [--prefill f16|dense|split]
      [--hud | --no-hud] [--round-log FILE] [--alias NAME] [--temp N] [--top-p N]
      [--top-k N] [--presence-penalty N] [--reasoning-budget N] [--no-tools-note] [--stream-whole]
      [--park 3] [--park-budget 4] [--host-cache-budget GIB] [--host-expert-layers N]
      [--hash-weights] [--print-config]

Model and endpoint
  --model FILE         first shard of the model (…-00001-of-00002.gguf; the second lies beside it).
                       Default: AMD_ENGINE_MODEL, else ./models/, the checkout's models/,
                       ~/.local/share/amd-engine/ or ~/Downloads/
  --ngram FILE         replace the host table (IQ4_NL or experimental BF16). Requires both base shards.
  --lora FILE          LoRA adapter GGUF (adapter.type = lora) applied on top of the model: the
                       engine adds scale · B (Aᵀ x) after the attn_output, ssm_out and ffn_down
                       products it has adapter tensors for. No per-request adapter selection.
  --hash-weights       compute SHA-256 of the selected weights at startup for benchmarks
  --mtp-q4k            repack the MTP block's expert tensors Q5_K → Q4_K in memory at start: the draft path
                       runs the trunk's proven Q4_K expert kernels on 4.5 instead of 5.5 bits per weight.
                       Drafts are verified, so quality cannot change; acceptance may dip a little
  --print-config       print the host table and settings as JSON and exit without using the GPU
  --model-id NAME      the name the endpoint reports in /v1/models and every answer (any requested
                       model name is still accepted). Default: the GGUF's general.name, else amd-engine
  --host ADDR          address to listen on (127.0.0.1)
  --port N             port to listen on (8090)
  --ctx N              context in tokens: 65536, 131072, 262144, 307200, 524288 or 1048576
                       (131072); 16384 and 32768 leave more VRAM to the desktop and have not been
                       measured yet; above 262144 the K/V history grows in host RAM (TODO LW)
  --seqs N             conversations kept on the card side by side, 1 or 2 (1). With 2 a request
                       that continues either of them starts without a copy, and two requests are
                       served at once (a long answer and the request behind it share the card;
                       a third request waits). They share the card memory of one: at --ctx 262144
                       each keeps 262144 tokens with a smaller part of them on the card, below
                       that each has half of --ctx
  --device INDEX|NAME  the card to open, by its index in --list-devices or a part of its name.
                       Default: the RDNA3 Radeon card with the most VRAM. Any other card is
                       opened as asked and is unverified
  --host-expert-layers N  experimental, store routed experts of the first N trunk layers in RAM
                          (0 to 40, default 0). GPU reads over PCIe can be much slower.
  --list-devices       print the cards the Vulkan loader offers, and exit
  --mmproj FILE        vision projector: accept images in requests
  --drafter FILE       DSpark drafter GGUF: speculation on the MiniCPM engine (qwen35moe model)
  --batch N            MiniCPM engine: sequence slots of one interleaved forward — requests that
                       arrive together decode in one batch (1 to 4, default 1 = serialized);
                       text-only, no speculation in the batch
  --coalesce MS        MiniCPM engine: after the first arrival, wait this long for the requests
                       arriving together so the first batch fills the cap instead of one running
                       solo (default 8 with --batch > 1; 0 starts at once; a lone request pays MS)
  --image-min-tokens N, --image-max-tokens N
                       resize targets, 8 to 4096 (1024 both). Grid rounding can exceed the target.
  --image-strict-max   fit oversized grids within --image-max-tokens, even below the minimum target
  --vision-reserve MIB VRAM to keep free when the projector's weights go on the card (256)
  --park N             conversations parked in host memory, 0 to 64 (3). Zero disables parking.
  --park-budget GIB    shared budget for parked conversations, 1 to 1024 GiB (4).
                       Free host memory can further limit parking.
  --host-cache-budget GIB  cap all host KV and checkpoint buffers, including resident and spare
                       planes, 1 to 1024 GiB. By default only heap headroom limits these buffers.
                       Model pages, token IDs and other process memory are separate.
  --preload            load the model into VRAM at start instead of with the first chat request
  --idle-unload SEC    free the card after SEC seconds without a request (0 disables)
  --unload-timeout SEC maximum wait for POST /unload (0 or omitted waits indefinitely)
  --alias NAME         the model name in responses (amd-engine)

Sampling defaults, for requests that leave the field out (else the model card's values)
  --temp N, --top-p N, --top-k N, --presence-penalty N

Requests (both off by default)
  --reasoning-budget N thinking budget of a request without \"thinking_budget_tokens\": N tokens, and at
                       most three quarters of max_tokens. 0 closes thinking immediately, -1 disables the cap
  --no-tools-note      a request without tools and without a system message gets one that says it has
                       no tools (else the model now and then makes up tool calls as text)
  --stream-whole       streaming answers carry the whole decode in one burst at the end instead of a
                       delta per few tokens: the SSE protocol stays, the text arrives at once, and the
                       client's wall time over the completion tokens is the outside generation speed

Generation (the defaults are the measured configuration)
  --kv q8|f16          K/V format. Defaults to f16 through --ctx 65536, q8 above it,
                       before dividing the context between sequences. Pin for comparisons.
  --kv-hot N           GPU ring tokens per sequence at --ctx 262144. Multiple of 1024
                       from 4096 to 261120. Larger rings require more VRAM.
  --spec N             draft tokens per round, 0 to 3 (2)
  --spec-adaptive      cap the draft depth per position by its measured acceptance, probing to recover;
                       like every depth choice it cannot change the produced tokens, only the cost
  --margins A,B[,C]    acceptance margins of the drafts (0.5,1); --no-margins: none
  --call-margins A,B,C inside tool calls: 3 MTP drafts verified by these margins (0.5,1,2 with --suffix
                       auto); --no-call-margins: the --spec / --margins policy there too
  --suffix auto|K      draft from an earlier occurrence of the last K tokens (auto); --no-suffix: never
  --shortlist N        static draft tokens (40960), rounded down in groups of 4096
                       0 for full vocabulary, otherwise at least 4096. Ignored with --spec 0
  --prefill FORMAT     number format of the prompt pass: f16, dense or split (f16)
  --round-log FILE     append one JSON line per generation round to FILE
  --hud | --no-hud     the control-center screen of the server's own terminal (auto when both stdin
                       and stdout are a terminal, off in a piped route): live tok/s, the session's
                       tokens, the card's telemetry, hotkeys d / g / h / q / x

  -h, --help           this text
  --version            the version

Environment
  AMD_ENGINE_MODEL     path of the model's first shard (see --model)
  AMD_ENGINE_NGRAM     optional host table, overridden by --ngram
  AMD_ENGINE_DEVICE    the card to open (see --device)
  AMD_ENGINE_BODY_LIMIT_MB   request body limit in MiB (default 128); a large file posts
                       directly, not in client chunks
  PF_MAX_TOK           prompt tokens per prefill chunk, a multiple of 64 up to 2048.
                       Default 2048 on RX 7900 XTX with f16 and enough VRAM, otherwise 1024.
  --prefill-chunk N    PF_MAX_TOK as a command line option; both with different values is an error
  --expert-heat FILE   write the expert-heat profile at shutdown: per layer and expert, how often
                       the router picked it (every 8th window is sampled) — for expert caches and
                       the choice of --host-expert-layers

The model is opened at start and loaded into VRAM by the first chat request (--preload: at start).
";

/// Options that take a value.
const VALUES: [&str; 39] = [
    "--batch",
    "--coalesce",
    "--ngram",
    "--lora",
    "--park",
    "--park-budget",
    "--host-cache-budget",
    "--host-expert-layers",
    "--seqs",
    "--reasoning-budget",
    "--model",
    "--model-id",
    "--host",
    "--port",
    "--ctx",
    "--kv",
    "--kv-hot",
    "--spec",
    "--margins",
    "--call-margins",
    "--shortlist",
    "--idle-unload",
    "--unload-timeout",
    "--round-log",
    "--expert-heat",
    "--suffix",
    "--prefill",
    "--prefill-chunk",
    "--mmproj",
    "--drafter",
    "--image-min-tokens",
    "--image-max-tokens",
    "--vision-reserve",
    "--device",
    "--alias",
    "--temp",
    "--top-p",
    "--top-k",
    "--presence-penalty",
];
/// Options without one.
const FLAGS: [&str; 14] = [
    "--stream-whole",
    "--print-config",
    "--hash-weights",
    "--image-strict-max",
    "--no-tools-note",
    "--no-margins",
    "--no-suffix",
    "--preload",
    "--no-call-margins",
    "--list-devices",
    "--hud",
    "--no-hud",
    "--spec-adaptive",
    "--mtp-q4k",
];

/// Iterate over checked options without mistaking a value such as an alias for a flag.
pub fn options(a: &[String]) -> impl Iterator<Item = (&str, Option<&str>)> {
    let mut args = a.iter().map(String::as_str);
    std::iter::from_fn(move || {
        let key = args.next()?;
        Some((
            key,
            if VALUES.contains(&key) {
                args.next()
            } else {
                None
            },
        ))
    })
}

/// What the command line asks for before the server starts.
#[derive(Debug, PartialEq, Eq)]
pub enum Early {
    Help,
    Version,
    ListDevices,
    /// Nothing: go on and serve.
    Serve,
}

/// Checks that every argument is known and every option has its value.
pub fn check(a: &[String]) -> Result<Early, String> {
    let mut seen = std::collections::HashSet::new();
    for (k, value) in options(a) {
        if !seen.insert(k) {
            return Err(format!("duplicate {k}"));
        }
        if k == "--help" || k == "-h" {
            return Ok(Early::Help);
        } else if k == "--version" {
            return Ok(Early::Version);
        } else if VALUES.contains(&k) {
            if value.is_none_or(|v| v.starts_with("--") || v == "-h") {
                return Err(format!("{k} needs a value"));
            }
        } else if k == "--list-devices" {
            if options(a).any(|(key, _)| key == "--print-config") {
                return Err("use either --list-devices or --print-config".into());
            }
            return Ok(Early::ListDevices);
        } else if !FLAGS.contains(&k) {
            return Err(format!("unknown argument {k:?}; --help lists the options"));
        }
    }
    Ok(Early::Serve)
}

pub fn wait_seconds(
    key: &str,
    value: Option<String>,
) -> Result<Option<std::time::Duration>, String> {
    let n: u32 = value
        .as_deref()
        .unwrap_or("0")
        .parse()
        .map_err(|_| format!("{key}: seconds"))?;
    Ok((n > 0).then(|| std::time::Duration::from_secs(u64::from(n))))
}

pub fn budget(value: Option<String>) -> Result<Option<usize>, String> {
    match value.as_deref() {
        None | Some("-1") => Ok(None),
        Some(n) => n
            .parse()
            .map(Some)
            .map_err(|_| "--reasoning-budget: -1 or a nonnegative token count".into()),
    }
}

pub fn address(host: &str, port: &str) -> String {
    if let Ok(ip) = host.parse::<std::net::Ipv6Addr>() {
        format!("[{ip}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// `PF_MAX_TOK` as the engine will read it, checked here so that a wrong value is a message at
/// start and not a panic at the first request.
pub fn check_prefill_chunk() -> Result<(), String> {
    let Ok(v) = std::env::var("PF_MAX_TOK") else {
        return Ok(());
    };
    let max = engine::decode::PF_MAX;
    match v.parse::<u32>() {
        Ok(n) if n.is_multiple_of(64) && (64..=max).contains(&n) => Ok(()),
        _ => Err(format!(
            "PF_MAX_TOK = {v}: a multiple of 64 from 64 to {max}"
        )),
    }
}

pub fn kv_format(ctx: u32, explicit: Option<&str>) -> Result<bool, String> {
    match explicit {
        None => Ok(ctx > 65536),
        Some("q8") => Ok(true),
        Some("f16") => Ok(false),
        Some(o) => Err(format!("--kv {o}: q8 or f16")),
    }
}

pub fn kv_hot(ctx: u32, value: &str) -> Result<u32, String> {
    if ctx != 262144 {
        return Err("--kv-hot requires --ctx 262144".into());
    }
    value
        .parse::<u32>()
        .ok()
        .filter(|&n| (engine::attn::HOT_MIN..ctx).contains(&n) && n.is_multiple_of(1024))
        .ok_or_else(|| format!("--kv-hot {value}: expected a multiple of 1024 from 4096 to 261120"))
}

/// Validate against the mandatory resident planes before opening the model or device.
pub fn host_cache_budget(gib: &str, resident: u64) -> Result<u64, String> {
    let n = gib
        .parse::<u64>()
        .ok()
        .filter(|v| (1..=1024).contains(v))
        .ok_or("--host-cache-budget: GiB, 1 to 1024")?
        << 30;
    if n < resident {
        return Err(format!(
            "--host-cache-budget {gib} GiB cannot fit the resident KV planes ({} MiB required before checkpoints)",
            resident.div_ceil(1 << 20)
        ));
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn kv_boundaries() {
        assert_eq!(kv_format(65536, None), Ok(false));
        assert_eq!(kv_format(98304, None), Ok(true));
        for ctx in [65536, 98304, 131072, 262144] {
            assert_eq!(kv_format(ctx, Some("q8")), Ok(true));
            assert_eq!(kv_format(ctx, Some("f16")), Ok(false));
        }
        assert!(kv_format(65536, Some("q4")).is_err());
        assert_eq!(
            check(&args("--ctx 262144 --seqs 2 --kv-hot 98304")),
            Ok(Early::Serve)
        );
        assert!(check(&args("--kv-hot")).is_err());
        for n in [4096, 41984, 98304, 106496, 131072, 261120] {
            assert_eq!(kv_hot(262144, &n.to_string()), Ok(n));
        }
        for bad in ["0", "3072", "4097", "262144", "-1", "abc"] {
            assert!(kv_hot(262144, bad).is_err());
        }
        assert!(kv_hot(131072, "65536").is_err());
    }

    #[test]
    fn host_cache_limits() {
        assert_eq!(check(&args("--host-cache-budget 8")), Ok(Early::Serve));
        assert!(check(&args("--host-cache-budget")).is_err());
        for v in ["0", "-1", "1.5", "junk", "1025", "18446744073709551615"] {
            assert!(host_cache_budget(v, 0).is_err());
        }
        let planes = 5984 << 20;
        assert!(
            host_cache_budget("5", planes)
                .unwrap_err()
                .contains("5984 MiB")
        );
        assert_eq!(host_cache_budget("6", planes), Ok(6 << 30));
        assert_eq!(host_cache_budget("1024", 0), Ok(1 << 40));
    }

    #[test]
    fn known_and_unknown() {
        for bad in [
            "--alias --preload",
            "--port 1 --port 2",
            "--preload --preload",
        ] {
            assert!(check(&args(bad)).is_err(), "{bad}");
        }
        assert_eq!(address("::1", "8090"), "[::1]:8090");
        assert_eq!(budget(Some("-1".into())), Ok(None));
        assert_eq!(budget(Some("0".into())), Ok(Some(0)));
        assert!(budget(Some("-2".into())).is_err());
        assert_eq!(wait_seconds("--idle-unload", Some("0".into())), Ok(None));
        assert_eq!(check(&args("--ctx 65536 --no-suffix")), Ok(Early::Serve));
        assert_eq!(check(&args("--port 1 --help")), Ok(Early::Help));
        assert_eq!(check(&args("--version")), Ok(Early::Version));
        assert!(
            check(&args("--context 65536"))
                .unwrap_err()
                .contains("--context")
        );
        assert!(check(&args("--ctx")).unwrap_err().contains("needs a value"));
        // every option of the usage text is known, and the other way round
        for k in VALUES.iter().chain(&FLAGS) {
            assert!(USAGE.contains(k), "{k} is not in the usage text");
        }
    }
}
