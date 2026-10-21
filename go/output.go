package main

import (
    "errors"
    "os"
    "path/filepath"
)

func writeNewPNG(path string, data []byte) (failure error) {
    if filepath.Ext(path) != ".png" {
        return errors.New("output must be a new .png file")
    }

    file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
    if err != nil {
        return err
    }

    defer func() { failure = errors.Join(failure, file.Close()) }()
    if _, err := file.Write(data); err != nil {
        return err
    }

    return file.Sync()
}
