package main

import (
    "errors"
    "sync/atomic"
    "testing"
    "time"

    "github.com/silvergrund/badbob-playground/go/internal/detection"
    "github.com/silvergrund/badbob-playground/go/internal/opencv"
    "github.com/silvergrund/badbob-playground/go/internal/pipeline"

    "gocv.io/x/gocv"
)

type startupDetector struct {
    released *atomic.Int32
}

func (detector *startupDetector) Detect(_ gocv.Mat) ([]detection.Detection, error) {
    return nil, nil
}

func (detector *startupDetector) Close() error {
    detector.released.Add(1)
    return nil
}

type closingStartupView struct {
    polls int
    reads int
    shows int
}

func (view *closingStartupView) PollKey() (int, error) {
    view.polls++
    if view.polls > 1 {
        return 0, errors.New("window closure was ignored before the first frame")
    }
    return -1, nil
}

func (view *closingStartupView) Visibility() opencv.Visibility {
    view.reads++
    if view.reads == 1 {
        return opencv.WindowVisible
    }
    return opencv.WindowClosed
}

func (view *closingStartupView) Show(_ *gocv.Mat) error {
    view.shows++
    return errors.New("a closed window must not be recreated")
}

func TestClosingDuringModelStartStopsBeforeCameraOrFirstFrame(t *testing.T) {
    var opened, released atomic.Int32
    started, release := make(chan struct{}), make(chan struct{})
    worker := pipeline.StartWorker(
        func() (pipeline.FrameSource, error) {
            opened.Add(1)
            return nil, errors.New("camera must remain unopened")
        },
        func() (pipeline.Detector, error) {
            close(started)
            <-release
            return &startupDetector{released: &released}, nil
        },
    )
    select {
    case <-started:
    case <-time.After(2 * time.Second):
        t.Fatal("model initialization never started")
    }
    view := &closingStartupView{}
    err := presentFrames(worker, nil, view)
    worker.Stop()
    close(release)
    worker.Wait()

    if err != nil {
        t.Fatal(err)
    }
    if view.polls != 1 || view.reads != 2 || view.shows != 0 || opened.Load() != 0 || released.Load() != 1 || worker.Take() != nil {
        t.Fatalf("polls=%d reads=%d shows=%d cameras=%d released=%d", view.polls, view.reads, view.shows, opened.Load(), released.Load())
    }
}
