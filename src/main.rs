mod cli;
mod commands;
mod error;
mod fs_util;
mod hashing;
mod manifest;
mod paths;
mod progress;
mod safetensors;
mod signing;

use std::process::ExitCode;

use clap::Parser;

use crate::cli::{Cli, Command};
use crate::error::EXIT_OK;

fn run() -> error::AppResult<()> {
    let cli = Cli::parse();
    let quiet = cli.quiet;
    match cli.command {
        Command::Keygen(args) => commands::keygen::run(args, quiet),
        Command::Sign(args) => commands::sign::run(args, quiet),
        Command::Check(args) => commands::check::run(args, quiet),
        Command::Verify(args) => commands::verify::run(args, quiet),
        Command::Extract(args) => commands::extract::run(args, quiet),
        Command::Import(args) => commands::import::run(args, quiet),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::from(EXIT_OK as u8),
        Err(err) => {
            eprintln!("错误: {err}");
            ExitCode::from(err.exit_code() as u8)
        }
    }
}
