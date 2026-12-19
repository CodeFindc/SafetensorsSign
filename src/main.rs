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
use crate::error::{EXIT_CLI, EXIT_OK};

fn run(cli: Cli) -> error::AppResult<()> {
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
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) => {
            let _ = err.print();
            let code = if err.exit_code() == 0 {
                EXIT_OK
            } else {
                EXIT_CLI
            };
            return ExitCode::from(code as u8);
        }
    };

    match run(cli) {
        Ok(()) => ExitCode::from(EXIT_OK as u8),
        Err(err) => {
            eprintln!("错误: {err}");
            ExitCode::from(err.exit_code() as u8)
        }
    }
}
