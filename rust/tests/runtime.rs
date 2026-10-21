use badbob_camera::geometry::Detection;
use badbob_camera::{
    Result,
    runtime::{Detector, FrameSource, Latest, Worker},
};
use opencv::core::Mat;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct FakeSource(Arc<AtomicUsize>);
impl FrameSource for FakeSource {
    fn next_frame(&mut self) -> Result<Mat> {
        Err("fake capture ended".into())
    }
}
impl Drop for FakeSource {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}
struct FakeDetector(Arc<AtomicUsize>);
impl Detector for FakeDetector {
    fn detect(&mut self, _: &Mat) -> Result<Vec<Detection>> {
        Ok(vec![])
    }
}
impl Drop for FakeDetector {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn latest_replaces_and_stop_rejects_stale_work() {
    let slot = Latest::default();
    slot.publish((1, "first"));
    slot.publish((2, "second"));
    assert_eq!(slot.take(), Some((2, "second")));
    assert_eq!(slot.take(), None);
    slot.publish((3, "third"));
    slot.close();
    slot.publish((4, "late"));
    assert_eq!(slot.take(), None);
}

#[test]
fn failure_releases_owned_source_and_detector_and_joins() {
    let released = Arc::new(AtomicUsize::new(0));
    let a = released.clone();
    let b = released.clone();
    let mut worker = Worker::start(
        move || Ok(Box::new(FakeSource(a))),
        move || Ok(Box::new(FakeDetector(b))),
    );
    worker.join().unwrap();
    assert_eq!(released.load(Ordering::SeqCst), 2);
    assert!(worker.take().unwrap().is_err());
    worker.stop();
    assert!(worker.take().is_none());
}

#[test]
fn failed_model_never_acquires_camera() {
    let opened = Arc::new(AtomicUsize::new(0));
    let a = opened.clone();
    let mut worker = Worker::start(
        move || {
            a.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeSource(a)))
        },
        || Err("incompatible model".into()),
    );
    worker.join().unwrap();
    assert_eq!(opened.load(Ordering::SeqCst), 0);
    assert!(worker.take().unwrap().is_err());
}

#[test]
fn stopping_during_inference_discards_pair_and_joins() {
    use opencv::core::{self, Scalar};
    use std::sync::mpsc;
    struct OneFrame;
    impl FrameSource for OneFrame {
        fn next_frame(&mut self) -> Result<Mat> {
            Ok(Mat::new_rows_cols_with_default(
                2,
                2,
                core::CV_8UC3,
                Scalar::all(42.),
            )?)
        }
    }
    struct SlowDetector(mpsc::Sender<()>, mpsc::Receiver<()>);
    impl Detector for SlowDetector {
        fn detect(&mut self, _: &Mat) -> Result<Vec<Detection>> {
            self.0.send(())?;
            self.1.recv()?;
            Ok(vec![])
        }
    }
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let mut worker = Worker::start(
        || Ok(Box::new(OneFrame)),
        move || Ok(Box::new(SlowDetector(started_tx, release_rx))),
    );
    started_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap();
    worker.stop();
    release_tx.send(()).unwrap();
    worker.join().unwrap();
    assert!(worker.take().is_none());
}
