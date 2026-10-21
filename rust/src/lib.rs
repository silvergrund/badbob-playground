//! Original MIT reference by Johan Silvergrund.
pub mod geometry;
pub mod labels;
pub mod opencv_adapter;
pub mod output;
pub mod runtime;
pub mod window;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
