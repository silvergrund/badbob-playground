package main

import (
    "errors"
    "gocv.io/x/gocv"
    "sync/atomic"
    "testing"
    "time"
)

func TestWindowVisibilityPolicy(t *testing.T) {
    if classifyVisibility(1, nil, false) != windowVisible || classifyVisibility(0, nil, false) != windowClosed || classifyVisibility(-1, nil, false) != windowUnsupported || classifyVisibility(0, errors.New("unsupported backend"), false) != windowUnsupported {
        t.Fatal("window closure and unsupported status must stay distinct")
    }
}

func TestConfirmedWindowBecomingUnavailableMeansClosed(t *testing.T) {
    if classifyVisibility(-1, nil, true) != windowClosed || classifyVisibility(0, errors.New("closed"), true) != windowClosed {
        t.Fatal("confirmed window closure would reopen instead of stopping")
    }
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

func (view *closingStartupView) Visibility() visibility {
    view.reads++
    if view.reads == 1 {
        return windowVisible
    }
    return windowClosed
}

func (view *closingStartupView) Show(_ *gocv.Mat) error {
    view.shows++
    return errors.New("a closed window must not be recreated")
}

func TestClosingDuringModelStartStopsBeforeCameraOrFirstFrame(t *testing.T) {
    var opened, released atomic.Int32
    started, release := make(chan struct{}), make(chan struct{})
    worker := startWorker(
        func() (FrameSource, error) { opened.Add(1); return nil, errors.New("camera must remain unopened") },
        func() (Detector, error) { close(started); <-release; return &fakeDetector{released: &released}, nil },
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
