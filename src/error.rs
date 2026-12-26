use std::fmt;

/// Why an image could not be decoded or encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The data does not start with a JPEG XL signature.
    NotJxl,
    /// The data ends before the image is complete.
    Truncated,
    /// The data breaks the rules of the format.
    Invalid(&'static str),
    /// The data uses something this decoder does not support.
    Unsupported(&'static str),
    /// The image is larger, or needs more memory, than [`crate::Options`] allows.
    TooLarge,
    /// The samples or options passed to the encoder make no sense.
    InvalidInput(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotJxl => f.write_str("not a JPEG XL file"),
            Error::Truncated => f.write_str("the file is incomplete"),
            Error::Invalid(what) => write!(f, "invalid JPEG XL data: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported JPEG XL feature: {what}"),
            Error::InvalidInput(what) => write!(f, "invalid input for the encoder: {what}"),
            Error::TooLarge => f.write_str("the image exceeds the configured limits"),
        }
    }
}

impl std::error::Error for Error {}

/// The result of an operation that can fail.
pub type Result<T> = std::result::Result<T, Error>;

/// Shorthand for an [`Error::Invalid`] result.
pub(crate) fn invalid<T>(what: &'static str) -> Result<T> {
    Err(Error::Invalid(what))
}
