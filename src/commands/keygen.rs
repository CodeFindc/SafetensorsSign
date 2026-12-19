use std::path::PathBuf;

use crate::cli::KeygenArgs;
use crate::error::{AppError, AppResult};
use crate::signing::keygen;

pub fn run(args: KeygenArgs, quiet: bool) -> AppResult<()> {
    let (priv_path, pub_path) = match (&args.out_dir, &args.private, &args.public) {
        (Some(dir), None, None) => (
            dir.join("stsign_ed25519.key"),
            dir.join("stsign_ed25519.pub"),
        ),
        (None, Some(priv_p), Some(pub_p)) => (priv_p.clone(), pub_p.clone()),
        (None, None, None) => (
            PathBuf::from("stsign_ed25519.key"),
            PathBuf::from("stsign_ed25519.pub"),
        ),
        _ => {
            return Err(AppError::cli(
                "请使用 --out-dir 或成对指定 --private 与 --public（不要混用）",
            ));
        }
    };

    let fp = keygen(&priv_path, &pub_path, args.force)?;
    if !quiet {
        println!("已生成 Ed25519 密钥对:");
        println!("  私钥: {}（请妥善保管，勿随模型分发）", priv_path.display());
        println!("  公钥: {}", pub_path.display());
        println!("  公钥指纹: {fp}");
    }
    Ok(())
}
