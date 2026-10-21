package detection

import (
    "errors"
    "strings"
    "unicode"
    "unicode/utf8"
)

// ParseLabels validates class names and preserves the model output order.
func ParseLabels(text string) ([]string, error) {
    if !utf8.ValidString(text) {
        return nil, errors.New("labels must be valid UTF-8")
    }

    lines := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
    labels := make([]string, 0, len(lines))
    unique := make(map[string]bool)
    for _, line := range lines {
        label := strings.Trim(line, " \t\r")
        if label == "" || len(label) > 120 || unique[label] || strings.ContainsFunc(label, unicode.IsControl) {
            return nil, errors.New("labels must be unique nonempty names, no controls, at most 120 UTF-8 bytes")
        }

        unique[label] = true
        labels = append(labels, label)
        if len(labels) > 1024 {
            return nil, errors.New("at most 1024 labels are supported")
        }
    }

    return labels, nil
}
