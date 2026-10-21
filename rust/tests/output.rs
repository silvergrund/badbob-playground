use badbob_camera::output::write_new_png;
use std::{sync::Arc, thread};

#[test]
fn exclusive_output_has_one_winner_and_never_overwrites() {
    let path = Arc::new(
        std::env::temp_dir().join(format!("badbob-rust-{}-exclusive.png", std::process::id())),
    );
    let _ = std::fs::remove_file(&*path);
    let writers: Vec<_> = (0..8)
        .map(|value| {
            let path = path.clone();
            thread::spawn(move || write_new_png(&path, &[value; 32]).is_ok())
        })
        .collect();
    assert_eq!(
        writers
            .into_iter()
            .map(|writer| writer.join().unwrap())
            .filter(|won| *won)
            .count(),
        1
    );
    let original = std::fs::read(&*path).unwrap();
    assert!(write_new_png(&path, b"replacement").is_err());
    assert_eq!(std::fs::read(&*path).unwrap(), original);
    std::fs::remove_file(&*path).unwrap();
    assert!(write_new_png(std::path::Path::new("not-png.jpg"), b"no").is_err());
}
