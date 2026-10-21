package opencv

/*
#cgo !customenv,!windows pkg-config: opencv4
#cgo CXXFLAGS: --std=c++11
#include <stdlib.h>
#include "window_native.h"
*/
import "C"

import (
    "errors"
    "math"
    "unsafe"

    "gocv.io/x/gocv"
)

// The bridge avoids GoCV 0.43's process-global legacy exception state.
// Camera/DNN owns that state on the worker; HighGUI has per-call errors here.
type Window struct {
    name                *C.char
    visibilityConfirmed bool
}

type Visibility int

const (
    WindowVisible Visibility = iota
    WindowClosed
    WindowUnsupported
)

func classifyVisibility(value float64, err error, wasSupported bool) Visibility {
    if err != nil || math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
        if wasSupported {
            return WindowClosed
        }

        return WindowUnsupported
    }

    if value == 0 {
        return WindowClosed
    }

    return WindowVisible
}

func windowError(status *C.BBWindowStatus) error {
    if status.failed != 0 {
        return errors.New(C.GoString(&status.message[0]))
    }

    return nil
}

// OpenWindow must run on the main OS thread, as must every method on its result.
func OpenWindow(name string) (*Window, error) {
    nativeName := C.CString(name)
    status := C.bb_window_open(nativeName)
    if err := windowError(&status); err != nil {
        // A backend could have created a partial window before failing.
        C.bb_window_close(nativeName)
        C.free(unsafe.Pointer(nativeName))
        return nil, err
    }

    return &Window{name: nativeName}, nil
}

func (window *Window) Show(image *gocv.Mat) error {
    status := C.bb_window_show(window.name, unsafe.Pointer(image.Ptr()))
    return windowError(&status)
}

func (window *Window) PollKey() (int, error) {
    status := C.bb_window_poll()
    return int(status.value), windowError(&status)
}

func (window *Window) Visibility() Visibility {
    status := C.bb_window_visible(window.name)
    state := classifyVisibility(float64(status.value), windowError(&status), window.visibilityConfirmed)
    if state == WindowVisible {
        window.visibilityConfirmed = true
    }
    return state
}

func (window *Window) Close() error {
    if window.name == nil {
        return nil
    }

    status := C.bb_window_close(window.name)
    C.free(unsafe.Pointer(window.name))
    window.name = nil
    return windowError(&status)
}
