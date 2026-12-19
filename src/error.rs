use std::io;
use thiserror::Error;

pub const EXIT_OK: i32 = 0;
pub const EXIT_CLI: i32 = 1;
pub const EXIT_MISMATCH: i32 = 2;
pub const EXIT_TRUST: i32 = 3;
pub const EXIT_IO: i32 = 4;

#[derive(Debug, Error)]
pub enum AppError {
    #[error("{0}")]
    Cli(String),

    #[error("{0}")]
    Mismatch(String),

    #[error("{0}")]
    Trust(String),

    #[error("{0}")]
    IoMessage(String),

    #[error(transparent)]
    Io(#[from] io::Error),
}

impl AppError {
    pub fn exit_code(&self) -> i32 {
        match self {
            AppError::Cli(_) => EXIT_CLI,
            AppError::Mismatch(_) => EXIT_MISMATCH,
            AppError::Trust(_) => EXIT_TRUST,
            AppError::IoMessage(_) | AppError::Io(_) => EXIT_IO,
        }
    }

    pub fn is_mismatch(&self) -> bool {
        matches!(self, AppError::Mismatch(_))
    }

    pub fn cli(msg: impl Into<String>) -> Self {
        AppError::Cli(msg.into())
    }

    pub fn mismatch(msg: impl Into<String>) -> Self {
        AppError::Mismatch(msg.into())
    }

    pub fn trust(msg: impl Into<String>) -> Self {
        AppError::Trust(msg.into())
    }

    pub fn io_msg(msg: impl Into<String>) -> Self {
        AppError::IoMessage(msg.into())
    }
}

pub type AppResult<T> = std::result::Result<T, AppError>;
