use benchrun::{quantile, spread};
use serde_json::json;

#[test]
fn quantiles_as_numpy() {
    // numpy.percentile([1, 2, 3, 4], [10, 50, 90]) = 1.3, 2.5, 3.7
    let v = [1.0, 2.0, 3.0, 4.0];
    for (q, want) in [(0.1, 1.3), (0.5, 2.5), (0.9, 3.7), (0.0, 1.0), (1.0, 4.0)] {
        assert!((quantile(&v, q) - want).abs() < 1e-12, "q {q}");
    }
    assert_eq!(quantile(&[7.0], 0.9), 7.0);
}

#[test]
fn spread_sorts_and_drops_non_finite() {
    let s = spread(&[245.7, f64::NAN, 240.0, 250.0, 243.0, 247.0]);
    assert_eq!(s["n"], 5);
    assert_eq!(s["min"], json!(240.0));
    assert_eq!(s["median"], json!(245.7));
    assert_eq!(s["max"], json!(250.0));
    assert!((s["p10"].as_f64().unwrap() - 241.2).abs() < 1e-9);
    assert!((s["p90"].as_f64().unwrap() - 248.8).abs() < 1e-9);
    assert!(spread(&[]).is_null());
}
