//! Optional CPU placement for single-threaded GPU benchmarks.

use std::io::{self, ErrorKind};

fn parse(value: Option<&str>) -> io::Result<Option<usize>> {
    match value {
        None | Some("off") => Ok(None),
        Some(s) => s.parse().map(Some).map_err(|_| {
            io::Error::new(
                ErrorKind::InvalidInput,
                "AMD_ENGINE_CPU expects a CPU number or off",
            )
        }),
    }
}

/// Call after creating the GPU and initializing worker pools. Only this benchmark thread is
/// pinned, until process exit. Never expand the inherited affinity mask.
pub fn pin_from_env() -> io::Result<Option<usize>> {
    let value = std::env::var("AMD_ENGINE_CPU");
    if matches!(value, Err(std::env::VarError::NotUnicode(_))) {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "invalid AMD_ENGINE_CPU",
        ));
    }
    let cpu = parse(value.ok().as_deref())?;
    if let Some(n) = cpu {
        pin(n)?;
    }
    Ok(cpu)
}

#[cfg(target_os = "linux")]
fn pin(n: usize) -> io::Result<()> {
    use libc::{CPU_ISSET, CPU_SET, CPU_SETSIZE, CPU_ZERO, cpu_set_t};
    let size = size_of::<cpu_set_t>();
    // SAFETY: pid 0 is the calling thread. The mask is a zero-initialized cpu_set_t, both
    // calls receive its actual size and the CPU index is checked before either access.
    unsafe {
        let mut mask: cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, size, &mut mask) != 0 {
            return Err(io::Error::last_os_error());
        }
        if n >= CPU_SETSIZE as usize || !CPU_ISSET(n, &mask) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("CPU {n} outside inherited mask"),
            ));
        }
        CPU_ZERO(&mut mask);
        CPU_SET(n, &mut mask);
        if libc::sched_setaffinity(0, size, &mask) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn pin(_: usize) -> io::Result<()> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        "AMD_ENGINE_CPU requires Linux",
    ))
}

#[test]
fn affinity_values() {
    assert_eq!(parse(None).unwrap(), None);
    assert_eq!(parse(Some("off")).unwrap(), None);
    assert_eq!(parse(Some("0")).unwrap(), Some(0));
    for v in ["", "-1", "all", "0,1"] {
        assert!(parse(Some(v)).is_err());
    }
    #[cfg(target_os = "linux")]
    assert_eq!(pin(usize::MAX).unwrap_err().kind(), ErrorKind::InvalidInput);
}
