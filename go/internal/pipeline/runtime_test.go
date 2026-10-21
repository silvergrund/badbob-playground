package pipeline

import (
    "errors"
    "sync/atomic"
    "testing"
    "time"

    "github.com/silvergrund/badbob-playground/go/internal/detection"

    "gocv.io/x/gocv"
)

type fakeSource struct {
    released *atomic.Int32
    fail     bool
}

func (source *fakeSource) NextFrame() (gocv.Mat, error) {
    if source.fail {
        return gocv.Mat{}, errors.New("capture ended")
    }
    return gocv.NewMatWithSize(2, 2, gocv.MatTypeCV8UC3), nil
}
func (source *fakeSource) Close() error {
    source.released.Add(1)
    return nil
}

type fakeDetector struct {
    released *atomic.Int32
    started  chan struct{}
    release  chan struct{}
}

func (detector *fakeDetector) Detect(_ gocv.Mat) ([]detection.Detection, error) {
    if detector.started != nil {
        detector.started <- struct{}{}
        <-detector.release
    }
    return []detection.Detection{{Bounds: detection.Box{X: 0, Y: 0, Width: 1, Height: 1}, Label: 0, Score: .9}}, nil
}
func (detector *fakeDetector) Close() error {
    detector.released.Add(1)
    return nil
}

func TestLatestDisposesReplacedAndRejectedResults(t *testing.T) {
    slot := &Latest{}
    first := &FrameResult{Image: gocv.NewMatWithSize(1, 1, gocv.MatTypeCV8UC3)}
    second := &FrameResult{Image: gocv.NewMatWithSize(2, 2, gocv.MatTypeCV8UC3), Detections: []detection.Detection{{Score: .9}}}
    slot.Publish(first)
    slot.Publish(second)
    if !first.Image.Closed() {
        t.Fatal("replaced image leaked")
    }
    received := slot.Take()
    if received != second || received.Image.Rows() != 2 || len(received.Detections) != 1 {
        t.Fatal("unpaired result")
    }
    received.Close()
    slot.Close()
    rejected := &FrameResult{Image: gocv.NewMatWithSize(1, 1, gocv.MatTypeCV8UC3)}
    slot.Publish(rejected)
    if !rejected.Image.Closed() || slot.Take() != nil {
        t.Fatal("stale result survived stop")
    }
}

func TestWorkerFailureClosesResourcesAndJoins(t *testing.T) {
    var released atomic.Int32
    worker := StartWorker(func() (FrameSource, error) { return &fakeSource{&released, true}, nil }, func() (Detector, error) { return &fakeDetector{released: &released}, nil })
    worker.Wait()
    if released.Load() != 2 {
        t.Fatal("resources were not closed")
    }
    result := worker.Take()
    if result == nil || result.Err == nil {
        t.Fatal("missing terminal failure")
    }
    result.Close()
    worker.Close()
}

func TestFailedModelNeverAcquiresCamera(t *testing.T) {
    var opened atomic.Int32
    worker := StartWorker(func() (FrameSource, error) { opened.Add(1); return nil, errors.New("must not open") }, func() (Detector, error) { return nil, errors.New("bad model") })
    worker.Wait()
    defer worker.Close()
    if opened.Load() != 0 {
        t.Fatal("camera acquired before model validation")
    }
    if result := worker.Take(); result == nil || result.Err == nil {
        t.Fatal("missing model failure")
    }
}

func TestStopDuringInferenceRejectsLatePair(t *testing.T) {
    var released atomic.Int32
    started, release := make(chan struct{}), make(chan struct{})
    worker := StartWorker(func() (FrameSource, error) { return &fakeSource{&released, false}, nil }, func() (Detector, error) { return &fakeDetector{&released, started, release}, nil })
    select {
    case <-started:
    case <-time.After(2 * time.Second):
        t.Fatal("inference never started")
    }
    worker.Stop()
    close(release)
    worker.Wait()
    if worker.Take() != nil || released.Load() != 2 {
        t.Fatal("late work or unreleased resources")
    }
}

func TestLatestConcurrentStopDisposesEveryImage(t *testing.T) {
    slot := &Latest{}
    completed := make(chan struct{})
    go func() {
        defer close(completed)
        for i := 0; i < 50; i++ {
            slot.Publish(&FrameResult{Image: gocv.NewMatWithSize(1, 1, gocv.MatTypeCV8UC3)})
        }
    }()
    for i := 0; i < 50; i++ {
        if result := slot.Take(); result != nil {
            result.Close()
        }
    }
    slot.Close()
    <-completed
    if slot.Take() != nil {
        t.Fatal("result after concurrent close")
    }
}
