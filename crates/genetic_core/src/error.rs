use thiserror::Error;

#[derive(Debug, Error)]
pub enum GeneticError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("CSV parse error at line {line}: {message}")]
    CsvParse { line: usize, message: String },

    #[error("Invalid data: {0}")]
    InvalidData(String),

    #[error("Unknown indicator: {0}")]
    UnknownIndicator(String),

    #[error("Invalid indicator parameters for {indicator}: {message}")]
    InvalidParams { indicator: String, message: String },

    #[error("Invalid genome: {0}")]
    InvalidGenome(String),

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, GeneticError>;
