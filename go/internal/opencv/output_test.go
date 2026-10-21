package opencv

import (
    "bytes"
    "os"
    "path/filepath"
    "sync"
    "sync/atomic"
    "testing"
)

func TestExclusiveOutputHasOneWinner(t *testing.T) {
    path := filepath.Join(t.TempDir(), "new.png")
    var winners atomic.Int32
    var workers sync.WaitGroup
    for i := 0; i < 8; i++ {
        workers.Go(func() {
            if WriteNewPNG(path, []byte("fixture")) == nil {
                winners.Add(1)
            }
        })
    }
    workers.Wait()
    if winners.Load() != 1 {
        t.Fatal(winners.Load())
    }
    before, err := os.ReadFile(path)
    if err != nil {
        t.Fatal(err)
    }
    if WriteNewPNG(path, []byte("replacement")) == nil {
        t.Fatal("overwrote output")
    }
    after, err := os.ReadFile(path)
    if err != nil || !bytes.Equal(before, after) {
        t.Fatal("changed existing output")
    }
    if WriteNewPNG(filepath.Join(t.TempDir(), "wrong.jpg"), nil) == nil {
        t.Fatal("accepted wrong extension")
    }
}
