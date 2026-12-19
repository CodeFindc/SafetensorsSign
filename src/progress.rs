use std::io::{self, IsTerminal};
use std::sync::Arc;

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};

#[derive(Clone)]
pub struct TransferProgress {
    bar: Arc<ProgressBar>,
    enabled: bool,
    quiet: bool,
}

impl TransferProgress {
    pub fn new(total_bytes: u64, total_files: usize, label: &str, quiet: bool) -> Self {
        let is_tty = io::stderr().is_terminal();
        let enabled = is_tty && !quiet;
        if !enabled {
            return Self {
                bar: Arc::new(ProgressBar::hidden()),
                enabled: false,
                quiet,
            };
        }

        let bar = ProgressBar::with_draw_target(Some(total_bytes), ProgressDrawTarget::stderr());
        let style = ProgressStyle::with_template(
            "{prefix:.cyan.bold} [{elapsed_precise}] [{wide_bar:.green/dim}] {bytes}/{total_bytes} ({binary_bytes_per_sec}, ETA {eta}) {msg}",
        )
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .progress_chars("=>-");
        bar.set_style(style);
        bar.set_prefix(format!("{label} ({total_files} files)"));
        Self {
            bar: Arc::new(bar),
            enabled: true,
            quiet,
        }
    }

    pub fn inc(&self, delta: u64) {
        if self.enabled {
            self.bar.inc(delta);
        }
    }

    pub fn set_message(&self, msg: impl Into<String>) {
        if self.enabled {
            self.bar.set_message(msg.into());
        }
    }

    pub fn println(&self, msg: &str) {
        if self.quiet {
            return;
        }
        if self.enabled {
            self.bar.println(msg);
        } else {
            eprintln!("{msg}");
        }
    }

    pub fn finish(&self, msg: impl Into<String>) {
        if self.enabled {
            self.bar.finish_with_message(msg.into());
        }
    }
}

pub fn default_jobs() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 4))
        .unwrap_or(2)
}
