use badbob_camera::{
    Result,
    labels::parse_labels,
    opencv_adapter::{OpenCvCamera, OpenCvDetector, annotate, encode_png},
    output::write_new_png,
    runtime::{Detector, FrameResult, Worker},
    window::{CameraView, Visibility, WindowEvents, present_frames},
};
use opencv::{highgui, imgcodecs, prelude::*};
use std::{env, path::PathBuf};

const WINDOW: &str = "BadBob Playground - Rust";
const USAGE: &str = "Usage: badbob-camera --model detector.onnx --labels labels.txt (--image frame.png --output new.png | --camera 0)\nCamera access is explicit. Q/Escape stops the camera.";

struct Options {
    model: PathBuf,
    labels: PathBuf,
    image: Option<PathBuf>,
    output: Option<PathBuf>,
    camera: Option<i32>,
}

fn parse_options() -> Result<Options> {
    let mut values = std::collections::HashMap::new();
    let mut arguments = env::args().skip(1);
    while let Some(key) = arguments.next() {
        if !["--model", "--labels", "--image", "--output", "--camera"].contains(&key.as_str())
            || values.contains_key(&key)
        {
            return Err(format!("Unknown/duplicate option: {key}\n{USAGE}").into());
        }
        let value = arguments.next().ok_or("Missing option value")?;
        values.insert(key, value);
    }
    let model = values.remove("--model").ok_or(USAGE)?.into();
    let labels = values.remove("--labels").ok_or(USAGE)?.into();
    let image = values.remove("--image").map(PathBuf::from);
    let output = values.remove("--output").map(PathBuf::from);
    let camera = values
        .remove("--camera")
        .map(|s| s.parse::<i32>())
        .transpose()?;
    if camera.is_some_and(|i| i < 0)
        || image.is_some() == camera.is_some()
        || image.is_some() != output.is_some()
    {
        return Err(USAGE.into());
    }
    if output
        .as_ref()
        .is_some_and(|p| p.extension().and_then(|s| s.to_str()) != Some("png"))
    {
        return Err("Output must be a new .png file".into());
    }
    Ok(Options {
        model,
        labels,
        image,
        output,
        camera,
    })
}

fn run_image(options: Options, labels: &[String]) -> Result<()> {
    let path = options.image.ok_or("Missing image path")?;
    let mut image = imgcodecs::imread(
        path.to_str().ok_or("Image path must be UTF-8")?,
        imgcodecs::IMREAD_COLOR,
    )?;
    if image.empty() {
        return Err("Cannot decode input image".into());
    }
    let mut detector = OpenCvDetector::load(&options.model, labels.len())?;
    let detections = detector.detect(&image)?;
    annotate(&mut image, &detections, labels)?;
    write_new_png(
        &options.output.ok_or("Missing output path")?,
        &encode_png(&image)?,
    )?;
    println!("{} detections", detections.len());
    Ok(())
}

struct OpenCvView<'a> {
    events: WindowEvents,
    labels: &'a [String],
}

impl CameraView for OpenCvView<'_> {
    fn poll_key(&mut self) -> Result<i32> {
        Ok(highgui::wait_key(10)?)
    }

    fn visibility(&mut self) -> Visibility {
        self.events
            .observe(highgui::get_window_property(WINDOW, highgui::WND_PROP_VISIBLE).ok())
    }

    fn show(&mut self, mut frame: FrameResult) -> Result<()> {
        annotate(&mut frame.image, &frame.detections, self.labels)?;
        highgui::imshow(WINDOW, &frame.image)?;
        Ok(())
    }
}

fn present_camera(worker: &Worker, labels: &[String]) -> Result<()> {
    highgui::named_window(WINDOW, highgui::WINDOW_AUTOSIZE)?;
    let mut view = OpenCvView {
        events: WindowEvents::default(),
        labels,
    };
    present_frames(worker, &mut view)
}

fn run_camera(options: Options, labels: Vec<String>) -> Result<()> {
    let classes = labels.len();
    let index = options.camera.ok_or("Missing camera index")?;
    let model_path = options.model;
    let mut worker = Worker::start(
        move || Ok(Box::new(OpenCvCamera::open(index)?)),
        move || Ok(Box::new(OpenCvDetector::load(&model_path, classes)?)),
    );
    // All HighGUI calls stay on the original main OS thread.
    let result = present_camera(&worker, &labels);
    worker.stop();
    let window_result = highgui::destroy_all_windows();
    let join_result = worker.join();
    result?;
    window_result?;
    join_result
}

fn run() -> Result<()> {
    if env::args().skip(1).eq(["--help"]) {
        println!("{USAGE}");
        return Ok(());
    }
    let options = parse_options()?;
    let labels = parse_labels(&std::fs::read_to_string(&options.labels)?)?;
    if options.image.is_some() {
        return run_image(options, &labels);
    }
    run_camera(options, labels)
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
