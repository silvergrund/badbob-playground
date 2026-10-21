package main

import "testing"

func TestExplicitInputModeAndStrictOptions(t *testing.T) {
    base := []string{"--model", "m.onnx", "--labels", "labels.txt"}
    for _, tail := range [][]string{nil, {"--image", "a.png"}, {"--camera", "-1"}, {"--camera", "no"}, {"--camera", "4294967296"}, {"--image", "a.png", "--output", "b.png", "--camera", "0"}, {"--unknown", "x"}, {"--camera", "0", "--camera", "1"}, {"--image", "a.png", "--output", "b.jpg"}} {
        args := append(append([]string(nil), base...), tail...)
        if _, err := parseOptions(args); err == nil {
            t.Fatalf("accepted %v", args)
        }
    }
    valid := append(append([]string(nil), base...), "--image", "a.png", "--output", "b.png")
    options, err := parseOptions(valid)
    if err != nil || options.Camera != nil || options.Image != "a.png" {
        t.Fatalf("%+v %v", options, err)
    }
    camera, err := parseOptions(append(base, "--camera", "0"))
    if err != nil || camera.Camera == nil || *camera.Camera != 0 {
        t.Fatalf("%+v %v", camera, err)
    }
}
