use badbob_camera::opencv_adapter::prepare_input;
use opencv::{
    core::{self, Mat, Scalar},
    prelude::*,
};

#[test]
fn preprocess_is_rgb_float32_nchw_with_114_letterbox() {
    let image =
        Mat::new_rows_cols_with_default(1, 2, core::CV_8UC3, Scalar::new(0., 127., 255., 0.))
            .unwrap();
    let (blob, t) = prepare_input(&image).unwrap();
    assert_eq!(&*blob.mat_size(), &[1, 3, 640, 640]);
    assert_eq!(blob.typ(), core::CV_32F);
    assert_eq!((t.left, t.top), (0, 160));
    let data = blob.data_typed::<f32>().unwrap();
    let area = 640 * 640;
    let inside = 200 * 640 + 100;
    assert!((data[inside] - 1.).abs() < 1e-6);
    assert!((data[area + inside] - 127. / 255.).abs() < 1e-6);
    assert_eq!(data[2 * area + inside], 0.);
    for channel in 0..3 {
        assert!((data[channel * area] - 114. / 255.).abs() < 1e-6);
    }
}

#[test]
fn output_shape_is_bounded_before_copying_native_tensor() {
    use badbob_camera::opencv_adapter::validate_output_shape;
    assert_eq!(
        validate_output_shape(&[1, 5, 100_000], core::CV_32F, 1).unwrap(),
        100_000
    );
    for (shape, datatype, classes) in [
        (vec![1, 5, 100_001], core::CV_32F, 1),
        (vec![1, 1, 5], core::CV_32F, 1),
        (vec![1, 5, 1], core::CV_64F, 1),
        (vec![1, 5, 1], core::CV_32F, 2),
    ] {
        assert!(validate_output_shape(&shape, datatype, classes).is_err());
    }
}
