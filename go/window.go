package main

/*
#cgo CXXFLAGS: --std=c++11
#include <stdlib.h>
#include "window_native.h"
*/
import "C"

import (
    "errors"
    "gocv.io/x/gocv"
    "unsafe"
)

// The bridge avoids GoCV 0.43's process-global legacy exception state.
// Camera/DNN owns that state on the worker; HighGUI has per-call errors here.
type Window struct {
    name                *C.char
    visibilityConfirmed bool
}

type visibility int

const (
    windowVisible visibility = iota
    windowClosed
    windowUnsupported
)

func classifyVisibility(value float64, err error, wasSupported bool) visibility {
    if err != nil || !finite(value) || value < 0 {
        if wasSupported {
            return windowClosed
        }

        return windowUnsupported
    }

    if value == 0 {
        return windowClosed
    }

    return windowVisible
}

func windowError(status *C.BBWindowStatus) error {
    if status.failed != 0 {
        return errors.New(C.GoString(&status.message[0]))
    }

    return nil
}

func openWindow(name string) (*Window, error) {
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

func (window *Window) Visibility() visibility {
    status := C.bb_window_visible(window.name)
    state := classifyVisibility(float64(status.value), windowError(&status), window.visibilityConfirmed)
    if state == windowVisible {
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
