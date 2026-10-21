use crate::Result;
use std::{fs::OpenOptions, io::Write, path::Path};

pub fn write_new_png(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.extension().and_then(|s| s.to_str()) != Some("png") {
        return Err("Output must be a new .png file".into());
    }
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_all()?;
    Ok(())
}
