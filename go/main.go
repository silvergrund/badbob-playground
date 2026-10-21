// Original MIT reference by Johan Silvergrund.
package main

import (
    "errors"
    "fmt"
    "gocv.io/x/gocv"
    "math"
    "os"
    "path/filepath"
    "runtime"
    "strconv"
)

const usage = "Usage: badbob-camera --model detector.onnx --labels labels.txt (--image frame.png --output new.png | --camera 0)\nCamera access is explicit. Q/Escape stops the camera."

type Options struct {
    Model, Labels, Image, Output string
    Camera                       *int
}

func init() {
    // Keep HighGUI on the original main OS thread, including macOS Cocoa.
    runtime.LockOSThread()
}

func parseOptions(arguments []string) (Options, error) {
    values := make(map[string]string)
    for index := 0; index < len(arguments); index += 2 {
        key := arguments[index]
        if key != "--model" && key != "--labels" && key != "--image" && key != "--output" && key != "--camera" {
            return Options{}, fmt.Errorf("unknown option: %s\n%s", key, usage)
        }

        if _, exists := values[key]; exists || index+1 >= len(arguments) || arguments[index+1] == "" {
            return Options{}, errors.New("duplicate option or missing value")
        }

        values[key] = arguments[index+1]
    }

    options := Options{Model: values["--model"], Labels: values["--labels"], Image: values["--image"], Output: values["--output"]}
    if value, exists := values["--camera"]; exists {
        index, err := strconv.Atoi(value)
        if err != nil || index < 0 || index > math.MaxInt32 {
            return Options{}, errors.New("camera index must be an integer in [0,2147483647]")
        }

        options.Camera = &index
    }

    if options.Model == "" || options.Labels == "" || (options.Image != "") == (options.Camera != nil) || (options.Image != "") != (options.Output != "") {
        return Options{}, errors.New(usage)
    }

    if options.Output != "" && filepath.Ext(options.Output) != ".png" {
        return Options{}, errors.New("output must be a new .png file")
    }

    return options, nil
}

func runImage(options Options, labels []string) (failure error) {
    frame := gocv.IMRead(options.Image, gocv.IMReadColor)
    defer frame.Close()
    if err := checkCV("read image"); err != nil {
        return err
    }

    if frame.Empty() {
        return errors.New("cannot decode input image")
    }

    model, err := loadDetector(options.Model, len(labels))
    if err != nil {
        return err
    }

    defer func() { failure = errors.Join(failure, model.Close()) }()
    detections, err := model.Detect(frame)
    if err != nil {
        return err
    }

    if err := annotate(&frame, detections, labels); err != nil {
        return err
    }

    encoded, err := encodePNG(frame)
    if err != nil {
        return err
    }

    if err := writeNewPNG(options.Output, encoded); err != nil {
        return err
    }

    fmt.Printf("%d detections\n", len(detections))
    return nil
}

func showResult(window CameraView, result *FrameResult, labels []string) error {
    defer result.Close()
    if result.Err != nil {
        return result.Err
    }

    if err := annotate(&result.Image, result.Detections, labels); err != nil {
        return err
    }

    return window.Show(&result.Image)
}

func presentCamera(worker *Worker, labels []string) (failure error) {
    window, err := openWindow("BadBob Playground - Go")
    if err != nil {
        return err
    }

    defer func() { failure = errors.Join(failure, window.Close()) }()
    return presentFrames(worker, labels, window)
}

type CameraView interface {
    PollKey() (int, error)
    Visibility() visibility
    Show(image *gocv.Mat) error
}

func presentFrames(worker *Worker, labels []string, window CameraView) error {
    // Probe before pumping events: namedWindow may already display a window.
    visibilitySupported := true
    switch window.Visibility() {
    case windowClosed:
        return nil
    case windowUnsupported:
        reportKeyboardExit()
        visibilitySupported = false
    }

    for !worker.IsDone() {
        key, err := window.PollKey()
        if err != nil {
            return err
        }

        key &= 0xff
        if key == 27 || key == 'q' || key == 'Q' {
            return nil
        }

        if visibilitySupported {
            switch window.Visibility() {
            case windowClosed:
                return nil
            case windowUnsupported:
                reportKeyboardExit()
                visibilitySupported = false
            }
        }

        // A close event must be handled before showing any pending first frame.
        if result := worker.Take(); result != nil {
            if err := showResult(window, result, labels); err != nil {
                return err
            }
        }
    }

    if result := worker.Take(); result != nil {
        defer result.Close()
        if result.Err != nil {
            return result.Err
        }
    }

    return errors.New("capture/inference worker stopped")
}

func reportKeyboardExit() {
    fmt.Fprintln(os.Stderr, "This HighGUI backend cannot report window closure; press Q/Escape to stop.")
}

func runCamera(options Options, labels []string) error {
    worker := startWorker(func() (FrameSource, error) { return openCamera(*options.Camera) }, func() (Detector, error) { return loadDetector(options.Model, len(labels)) })
    defer worker.Close()
    return presentCamera(worker, labels)
}

func run(arguments []string) error {
    if len(arguments) == 1 && arguments[0] == "--help" {
        fmt.Println(usage)
        return nil
    }

    options, err := parseOptions(arguments)
    if err != nil {
        return err
    }

    text, err := os.ReadFile(options.Labels)
    if err != nil {
        return err
    }

    labels, err := parseLabels(string(text))
    if err != nil {
        return err
    }

    if options.Image != "" {
        return runImage(options, labels)
    }

    return runCamera(options, labels)
}

func main() {
    if err := run(os.Args[1:]); err != nil {
        fmt.Fprintln(os.Stderr, err)
        os.Exit(1)
    }
}
