use crate::Result;
use std::collections::HashSet;

pub fn parse_labels(text: &str) -> Result<Vec<String>> {
    let mut labels = Vec::new();
    let mut unique = HashSet::new();
    for line in text.lines() {
        let label = line.trim_matches([' ', '\t', '\r']);
        if label.is_empty()
            || label.len() > 120
            || label.chars().any(char::is_control)
            || !unique.insert(label)
        {
            return Err(
                "Labels must be unique nonempty names, no controls, at most 120 UTF-8 bytes".into(),
            );
        }
        labels.push(label.to_owned());
        if labels.len() > 1024 {
            return Err("At most 1024 labels are supported".into());
        }
    }
    if labels.is_empty() {
        return Err("Labels must not be empty".into());
    }
    Ok(labels)
}
