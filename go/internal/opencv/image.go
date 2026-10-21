package opencv

import (
    "errors"

    "gocv.io/x/gocv"
)

// ReadImage decodes a BGR image and transfers ownership of the matrix to the caller.
func ReadImage(path string) (gocv.Mat, error) {
    frame := gocv.IMRead(path, gocv.IMReadColor)
    if err := checkCV("read image"); err != nil {
        _ = frame.Close()
        return gocv.Mat{}, err
    }

    if frame.Empty() {
        _ = frame.Close()
        return gocv.Mat{}, errors.New("cannot decode input image")
    }

    return frame, nil
}
