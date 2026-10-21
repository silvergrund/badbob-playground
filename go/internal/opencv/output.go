package opencv

import (
    "errors"
    "os"
    "path/filepath"
)

// WriteNewPNG exclusively creates a PNG path and reports write, sync and close errors.
func WriteNewPNG(path string, data []byte) (failure error) {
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
