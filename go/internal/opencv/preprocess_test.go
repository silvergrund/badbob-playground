package opencv

import (
    "math"
    "testing"

    "gocv.io/x/gocv"
)

func TestExactRGBNCHWPreprocessing(t *testing.T) {
    image := gocv.NewMatWithSizeFromScalar(gocv.NewScalar(0, 127, 255, 0), 1, 2, gocv.MatTypeCV8UC3)
    defer image.Close()
    blob, transform, err := prepareInput(image)
    if err != nil {
        t.Fatal(err)
    }
    defer blob.Close()
    shape := blob.Size()
    if len(shape) != 4 || shape[0] != 1 || shape[1] != 3 || shape[2] != 640 || shape[3] != 640 || blob.Type() != gocv.MatTypeCV32F || transform.Top != 160 {
        t.Fatalf("%v %+v", shape, transform)
    }
    values, err := blob.DataPtrFloat32()
    if err != nil {
        t.Fatal(err)
    }
    area, inside := 640*640, 200*640+100
    for _, pair := range [][2]float32{{values[inside], 1}, {values[area+inside], 127.0 / 255}, {values[2*area+inside], 0}, {values[0], 114.0 / 255}} {
        if math.Abs(float64(pair[0]-pair[1])) > 1e-6 {
            t.Fatal(pair)
        }
    }
}
