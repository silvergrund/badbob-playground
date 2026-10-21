package main

import (
    "math"
    "testing"
)

func TestRoundedLetterboxAndClipping(t *testing.T) {
    transform, err := letterbox(1920, 1081)
    if err != nil {
        t.Fatal(err)
    }
    if transform.Width != 640 || transform.Height != 360 || transform.Top != 140 {
        t.Fatal(transform)
    }
    box, err := unproject(Box{0, 140, 640, 360}, transform)
    if err != nil || box != (Box{0, 0, 1920, 1081}) {
        t.Fatalf("%+v %v", box, err)
    }
    if _, err = letterbox(0, 1); err == nil {
        t.Fatal("accepted invalid dimensions")
    }
    if _, err = unproject(Box{math.NaN(), 0, 1, 1}, transform); err == nil {
        t.Fatal("accepted nonfinite geometry")
    }
}

func TestClassAwareDecodeRejectsInvalidContracts(t *testing.T) {
    transform, _ := letterbox(640, 640)
    values := []float32{320, 320, 320, 320, 320, 320, 100, 100, 100, 100, 100, 100, .9, .8, .1, .1, .1, .85}
    found, err := decode(values, 2, 3, transform)
    if err != nil || len(found) != 2 || found[0].Label != 0 || found[1].Label != 1 {
        t.Fatalf("%+v %v", found, err)
    }
    for _, invalid := range []float32{float32(math.NaN()), -.1, 1.1} {
        wrong := append([]float32(nil), values...)
        wrong[12] = invalid
        if _, err = decode(wrong, 2, 3, transform); err == nil {
            t.Fatal("accepted invalid probability")
        }
    }
    if _, err = decode(values, 1, 3, transform); err == nil {
        t.Fatal("accepted wrong class count")
    }
    if _, err = decode(values, 2, 100001, transform); err == nil {
        t.Fatal("accepted unbounded candidate count")
    }
}

func TestNMSBoundsResultsAndRetainsTies(t *testing.T) {
    const count = 4000
    values := make([]float32, 5*count)
    for i := 0; i < count; i++ {
        values[i] = float32(i%64)*10 + 1
        values[count+i] = float32(i/64)*10 + 1
        values[2*count+i] = 1
        values[3*count+i] = 1
        values[4*count+i] = .9
    }
    transform, _ := letterbox(640, 640)
    found, err := decode(values, 1, count, transform)
    if err != nil || len(found) != 300 || found[0].Bounds.X != .5 {
        t.Fatalf("count=%d %v", len(found), err)
    }
}

func TestLabelsPreserveOrderAndRejectInvalidNames(t *testing.T) {
    names, err := parseLabels(" cat \r\ndog\n")
    if err != nil || len(names) != 2 || names[0] != "cat" || names[1] != "dog" {
        t.Fatalf("%v %v", names, err)
    }
    for _, wrong := range []string{"", "cat\n\n", "cat\ncat", "a\tb", "a\x00b", string([]byte{0xff})} {
        if _, err := parseLabels(wrong); err == nil {
            t.Fatalf("accepted %q", wrong)
        }
    }
}
