use super::*;
use serde_json::json;

#[test]
fn reconstructed_pixels_are_identical_and_consume_context() {
    let vision = VisionApi {
        tower: VisionTower::Grid(vision::Config {
            patch: 16,
            merge: 2,
            width: 1152,
            ff: 4304,
            layers: 27,
            heads: 16,
            head_dim: 72,
            proj: 2048,
            pos_side: 48,
            eps: 1e-6,
            mean: [0.5; 3],
            std: [0.5; 3],
        }),
        min_tokens: 16,
        max_tokens: 16,
        strict_max: true,
        cap: 16,
    };
    let part = json!({"type": "image_url", "image_url": "R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="});
    let mut budget = Budget {
        turn: 48,
        context: 32,
        ready: 16,
    };
    let (a, id) = load(&vision, &part, &mut budget).unwrap();
    let (b, other) = load(&vision, &part, &mut budget).unwrap();
    assert!(matches!(a, ImagePixels::Ready(_)));
    assert!(matches!(b, ImagePixels::Encoded { .. }));
    assert_eq!(id, other);
    assert_eq!(a.get().unwrap().data, b.get().unwrap().data);
    assert_eq!(
        load(&vision, &part, &mut budget).err().unwrap().kind,
        "exceed_context_size_error"
    );
}
