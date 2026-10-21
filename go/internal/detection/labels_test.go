package detection

import "testing"

func TestLabelsPreserveOrderAndRejectInvalidNames(t *testing.T) {
    names, err := ParseLabels(" cat \r\ndog\n")
    if err != nil || len(names) != 2 || names[0] != "cat" || names[1] != "dog" {
        t.Fatalf("%v %v", names, err)
    }
    for _, wrong := range []string{"", "cat\n\n", "cat\ncat", "a\tb", "a\x00b", string([]byte{0xff})} {
        if _, err := ParseLabels(wrong); err == nil {
            t.Fatalf("accepted %q", wrong)
        }
    }
}
