use badbob_camera::window::{Visibility, WindowEvents};

#[test]
fn unavailable_property_after_confirmed_window_means_closed() {
    for unavailable in [None, Some(-1.), Some(f64::NAN)] {
        let mut events = WindowEvents::default();
        assert_eq!(events.observe(Some(1.)), Visibility::Open);
        assert_eq!(events.observe(unavailable), Visibility::Closed);
    }
}

#[test]
fn initially_unsupported_property_uses_keyboard_fallback() {
    assert_eq!(
        WindowEvents::default().observe(None),
        Visibility::Unsupported
    );
    assert_eq!(
        WindowEvents::default().observe(Some(-1.)),
        Visibility::Unsupported
    );
    assert_eq!(
        WindowEvents::default().observe(Some(0.)),
        Visibility::Closed
    );
}

#[test]
fn closing_during_model_start_stops_before_camera_or_first_frame() {
    use badbob_camera::{
        Result,
        geometry::Detection,
        runtime::{Detector, FrameResult, Worker},
        window::{CameraView, present_frames},
    };
    use opencv::core::Mat;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };
    use std::time::Duration;

    struct SlowModel(Arc<AtomicUsize>);
    impl Detector for SlowModel {
        fn detect(&mut self, _: &Mat) -> Result<Vec<Detection>> {
            Err("No frame should reach inference".into())
        }
    }
    impl Drop for SlowModel {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    struct ClosingView {
        polls: usize,
        reads: usize,
        shows: usize,
    }
    impl CameraView for ClosingView {
        fn poll_key(&mut self) -> Result<i32> {
            self.polls += 1;
            if self.polls > 1 {
                return Err("Window closure was ignored before the first frame".into());
            }
            Ok(-1)
        }
        fn visibility(&mut self) -> Visibility {
            self.reads += 1;
            if self.reads == 1 {
                return Visibility::Open;
            }
            Visibility::Closed
        }
        fn show(&mut self, _: FrameResult) -> Result<()> {
            self.shows += 1;
            Err("A closed window must not be recreated".into())
        }
    }

    let opened = Arc::new(AtomicUsize::new(0));
    let released = Arc::new(AtomicUsize::new(0));
    let source_opened = opened.clone();
    let model_released = released.clone();
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let mut worker = Worker::start(
        move || {
            source_opened.fetch_add(1, Ordering::SeqCst);
            Err("Camera must remain unopened".into())
        },
        move || {
            started_tx.send(())?;
            release_rx.recv()?;
            Ok(Box::new(SlowModel(model_released)))
        },
    );
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let mut view = ClosingView {
        polls: 0,
        reads: 0,
        shows: 0,
    };
    let result = present_frames(&worker, &mut view);
    worker.stop();
    release_tx.send(()).unwrap();
    worker.join().unwrap();

    assert!(result.is_ok(), "{result:?}");
    assert_eq!((view.polls, view.reads, view.shows), (1, 2, 0));
    assert_eq!(opened.load(Ordering::SeqCst), 0);
    assert_eq!(released.load(Ordering::SeqCst), 1);
    assert!(worker.take().is_none());
}
