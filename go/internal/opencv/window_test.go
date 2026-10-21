package opencv

import (
    "errors"
    "testing"
)

func TestWindowVisibilityPolicy(t *testing.T) {
    if classifyVisibility(1, nil, false) != WindowVisible || classifyVisibility(0, nil, false) != WindowClosed || classifyVisibility(-1, nil, false) != WindowUnsupported || classifyVisibility(0, errors.New("unsupported backend"), false) != WindowUnsupported {
        t.Fatal("window closure and unsupported status must stay distinct")
    }
}

func TestConfirmedWindowBecomingUnavailableMeansClosed(t *testing.T) {
    if classifyVisibility(-1, nil, true) != WindowClosed || classifyVisibility(0, errors.New("closed"), true) != WindowClosed {
        t.Fatal("confirmed window closure would reopen instead of stopping")
    }
}
