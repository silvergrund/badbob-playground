use badbob_camera::geometry::{Box2, decode, letterbox, unproject};
use badbob_camera::labels::parse_labels;

#[test]
fn rounded_letterbox_inverts_and_clips() {
    let t = letterbox(1920, 1081).unwrap();
    assert_eq!((t.width, t.height, t.left, t.top), (640, 360, 0, 140));
    let b = unproject(
        Box2 {
            x: 0.0,
            y: 140.0,
            width: 640.0,
            height: 360.0,
        },
        t,
    )
    .unwrap();
    assert_eq!(
        b,
        Box2 {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1081.0
        }
    );
    assert!(letterbox(0, 2).is_err());
    assert!(
        unproject(
            Box2 {
                x: f64::NAN,
                y: 0.0,
                width: 1.0,
                height: 1.0
            },
            t
        )
        .is_err()
    );
}

#[test]
fn decoder_is_class_aware_and_rejects_invalid_contracts() {
    let t = letterbox(640, 640).unwrap();
    let values = [
        320., 320., 320., 320., 320., 320., 100., 100., 100., 100., 100., 100., 0.9, 0.8, 0.1, 0.1,
        0.1, 0.85,
    ];
    let found = decode(&values, 2, 3, t).unwrap();
    assert_eq!(found.len(), 2);
    assert_eq!((found[0].label, found[1].label), (0, 1));
    for bad in [f32::NAN, -0.1, 1.1] {
        let mut wrong = values;
        wrong[12] = bad;
        assert!(decode(&wrong, 2, 3, t).is_err());
    }
    assert!(decode(&values, 1, 3, t).is_err());
    assert!(decode(&values, 2, 100_001, t).is_err());
}

#[test]
fn nms_bounds_results_and_preserves_ties() {
    let count = 4000;
    let mut data = vec![0.; 5 * count];
    for i in 0..count {
        data[i] = (i % 64) as f32 * 10. + 1.;
        data[count + i] = (i / 64) as f32 * 10. + 1.;
        data[2 * count + i] = 1.;
        data[3 * count + i] = 1.;
        data[4 * count + i] = 0.9;
    }
    let boxes = decode(&data, 1, count, letterbox(640, 640).unwrap()).unwrap();
    assert_eq!(boxes.len(), 300);
    assert_eq!(boxes[0].bounds.x, 0.5);
}

#[test]
fn labels_keep_order_and_reject_blanks_duplicates_controls() {
    assert_eq!(parse_labels(" cat \r\ndog\n").unwrap(), vec!["cat", "dog"]);
    for bad in ["", "cat\n\n", "cat\ncat", "a\tb", "a\0b"] {
        assert!(parse_labels(bad).is_err(), "{bad:?}");
    }
    assert!(parse_labels(&"x".repeat(121)).is_err());
}
