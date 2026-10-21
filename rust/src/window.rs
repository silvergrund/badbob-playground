use crate::{
    Result,
    runtime::{FrameResult, Worker},
};

#[derive(Debug, PartialEq)]
pub enum Visibility {
    Open,
    Closed,
    Unsupported,
}

#[derive(Default)]
pub struct WindowEvents {
    confirmed: bool,
}

impl WindowEvents {
    pub fn observe(&mut self, value: Option<f64>) -> Visibility {
        let Some(value) = value.filter(|v| v.is_finite() && *v >= 0.) else {
            return if self.confirmed {
                Visibility::Closed
            } else {
                Visibility::Unsupported
            };
        };

        self.confirmed = true;
        if value == 0. {
            return Visibility::Closed;
        }
        Visibility::Open
    }
}

pub trait CameraView {
    fn poll_key(&mut self) -> Result<i32>;
    fn visibility(&mut self) -> Visibility;
    fn show(&mut self, frame: FrameResult) -> Result<()>;
}

pub fn present_frames(worker: &Worker, view: &mut impl CameraView) -> Result<()> {
    // Probe before pumping events: namedWindow may already display a window.
    let mut visibility_supported = match view.visibility() {
        Visibility::Closed => return Ok(()),
        Visibility::Open => true,
        Visibility::Unsupported => {
            report_keyboard_exit();
            false
        }
    };

    while !worker.is_done() {
        let key = view.poll_key()? & 0xff;
        if key == 27 || key == i32::from(b'q') || key == i32::from(b'Q') {
            return Ok(());
        }

        if visibility_supported {
            match view.visibility() {
                Visibility::Closed => return Ok(()),
                Visibility::Open => {}
                Visibility::Unsupported => {
                    report_keyboard_exit();
                    visibility_supported = false;
                }
            }
        }

        // A close event must be handled before showing any pending first frame.
        if let Some(result) = worker.take() {
            view.show(result?)?;
        }
    }

    if let Some(result) = worker.take() {
        result?;
    }
    Err("Capture/inference worker stopped".into())
}

fn report_keyboard_exit() {
    eprintln!("This HighGUI backend cannot report window closure; press Q/Escape to stop.");
}
