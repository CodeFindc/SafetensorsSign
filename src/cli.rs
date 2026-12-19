use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

use crate::fs_util::DEFAULT_IO_BUFFER_MB;
use crate::hashing::HashAlgo;
use crate::manifest::FileStatus;

pub const DEFAULT_MAX_HEADER_MB: u64 = 256;

#[derive(Debug, Parser)]
#[command(
    name = "stsign",
    version,
    about = "离线大模型权重完整性校验、清单签名、补丁筛选提取与增量原子导入工具"
)]
pub struct Cli {
    /// 静默模式（关闭交互进度条与冗余提示/警告）
    #[arg(long, global = true)]
    pub quiet: bool,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// 生成 Ed25519 密钥对（用于可选清单防篡改签名）
    Keygen(KeygenArgs),
    /// 在源端扫描权重目录，校验结构并生成完整性清单
    Sign(SignArgs),
    /// 无需清单，直接校验 safetensors 文件头与 index.json 索引一致性
    Check(CheckArgs),
    /// 在离线目标端对比清单，识别缺失、截断、头损坏与静默比特翻转
    Verify(VerifyArgs),
    /// 按校验报告、文件列表或通配符从源目录筛选并拷贝出补丁目录
    Extract(ExtractArgs),
    /// 将补丁目录以同盘原子替换方式增量导入离线目标目录
    Import(ImportArgs),
}

#[derive(Debug, Args)]
pub struct FilterArgs {
    /// 仅包含匹配 glob 的相对路径（可多次指定）
    #[arg(long = "include")]
    pub include: Vec<String>,

    /// 排除匹配 glob 的相对路径（可多次指定）
    #[arg(long = "exclude")]
    pub exclude: Vec<String>,

    /// 禁用默认忽略规则（如 .git/.cache/*.tmp/*.stsign.tmp/报告文件等）
    #[arg(long)]
    pub no_default_excludes: bool,

    /// 跟随符号链接（兼容 HuggingFace cache 快照布局）
    #[arg(long)]
    pub follow_symlinks: bool,
}

#[derive(Debug, Args)]
pub struct IoArgs {
    /// 并行工作线程数（用于哈希/检查/预检；extract 与 import 拷贝默认顺序执行以避免机械盘抖动）
    #[arg(short = 'j', long)]
    pub jobs: Option<usize>,

    /// 流式读写缓冲区大小（MiB，范围 1..=1024）
    #[arg(long, default_value_t = DEFAULT_IO_BUFFER_MB)]
    pub buffer_mb: usize,

    /// Safetensors 文件头允许的最大字节数（MiB，范围 1..=4096）
    #[arg(long, default_value_t = DEFAULT_MAX_HEADER_MB)]
    pub max_header_mb: u64,

    /// 对未内置字节宽度的量化/扩展 dtype 也视为错误（默认仅警告）
    #[arg(long)]
    pub strict_dtypes: bool,
}

#[derive(Debug, Args)]
pub struct TrustArgs {
    /// Ed25519 公钥路径（传入后在解析清单前强制验签）
    #[arg(long)]
    pub verify_key: Option<PathBuf>,

    /// 强制要求存在 .sha256 自校验文件
    #[arg(long)]
    pub require_self_checksum: bool,

    /// 强制要求 Ed25519 签名验证通过
    #[arg(long)]
    pub require_sig: bool,
}

#[derive(Debug, Args)]
pub struct KeygenArgs {
    /// 输出目录（自动生成 stsign_ed25519.key 与 stsign_ed25519.pub）
    #[arg(long)]
    pub out_dir: Option<PathBuf>,

    /// 私钥输出路径（需与 --public 成对使用）
    #[arg(long, requires = "public")]
    pub private: Option<PathBuf>,

    /// 公钥输出路径（需与 --private 成对使用）
    #[arg(long, requires = "private")]
    pub public: Option<PathBuf>,

    /// 允许覆盖已存在的密钥文件
    #[arg(long)]
    pub force: bool,
}

#[derive(Debug, Args)]
pub struct SignArgs {
    /// 源模型权重目录
    #[arg(short, long)]
    pub dir: PathBuf,

    /// 输出清单路径（默认 <dir>/stsign-manifest.json）
    #[arg(short, long)]
    pub out: Option<PathBuf>,

    /// 模型名称标签（默认取目录名）
    #[arg(long)]
    pub model_name: Option<String>,

    /// 哈希算法
    #[arg(long, value_enum, default_value_t = HashAlgo::Sha256)]
    pub algo: HashAlgo,

    /// 同时导出兼容 sha256sum 的 SHA256SUMS 文件（仅 sha256 模式）
    #[arg(long)]
    pub sha256sums: Option<PathBuf>,

    /// 使用 Ed25519 私钥对清单生成分离签名 (.sig)
    #[arg(long)]
    pub sign_key: Option<PathBuf>,

    /// 复用旧清单中纳秒级 mtime、大小与 header_sha256 均未变的 safetensors 分片哈希
    #[arg(long)]
    pub reuse_unchanged: Option<PathBuf>,

    /// 源端若存在 safetensors 结构或索引异常，仍然记录并继续签出（默认中止）
    #[arg(long)]
    pub allow_invalid: bool,

    #[command(flatten)]
    pub filter: FilterArgs,

    #[command(flatten)]
    pub io: IoArgs,
}

#[derive(Debug, Args)]
pub struct CheckArgs {
    /// 待检查的模型权重目录
    #[arg(short, long)]
    pub dir: PathBuf,

    /// 导出结构检查 JSON 报告路径
    #[arg(long)]
    pub report: Option<PathBuf>,

    /// 导出异常文件相对路径列表
    #[arg(long)]
    pub bad_list: Option<PathBuf>,

    /// 跳过 *.safetensors.index.json 交叉校验
    #[arg(long)]
    pub skip_index: bool,

    #[command(flatten)]
    pub filter: FilterArgs,

    #[command(flatten)]
    pub io: IoArgs,
}

#[derive(Debug, Args)]
pub struct VerifyArgs {
    /// 目标模型权重目录
    #[arg(short, long)]
    pub dir: PathBuf,

    /// 清单文件路径（stsign-manifest.json）
    #[arg(short, long)]
    pub manifest: PathBuf,

    /// 快检模式：仅校验大小、safetensors 文件头哈希/结构与索引，不读取完整文件体
    #[arg(long)]
    pub quick: bool,

    /// 即使文件大小不符，也强制计算其完整哈希
    #[arg(long)]
    pub hash_mismatched: bool,

    /// 跳过 safetensors 文件头结构检查
    #[arg(long)]
    pub skip_header: bool,

    /// 跳过 *.safetensors.index.json 交叉校验
    #[arg(long)]
    pub skip_index: bool,

    /// 存在清单外多余文件时也返回非零退出码 (2)
    #[arg(long)]
    pub strict_extra: bool,

    /// 导出详细校验报告 JSON（用于回传源端执行 extract）
    #[arg(long)]
    pub report: Option<PathBuf>,

    /// 导出需重拷的文件列表（每行一个 POSIX 相对路径）
    #[arg(long)]
    pub bad_list: Option<PathBuf>,

    #[command(flatten)]
    pub trust: TrustArgs,

    #[command(flatten)]
    pub filter: FilterArgs,

    #[command(flatten)]
    pub io: IoArgs,
}

#[derive(Debug, Args)]
pub struct ExtractArgs {
    /// 源模型权重目录（健康完整端）
    #[arg(short, long)]
    pub source: PathBuf,

    /// 补丁包输出目录
    #[arg(short, long)]
    pub out: PathBuf,

    /// 来自目标端 stsign verify 的差异报告 JSON
    #[arg(long)]
    pub report: Option<PathBuf>,

    /// 待提取文件的纯文本相对路径列表（每行一个，支持 # 注释）
    #[arg(long)]
    pub list: Option<PathBuf>,

    /// 主清单文件路径（建议提供，用于校验 manifest_id 与源端哈希）
    #[arg(short, long)]
    pub manifest: Option<PathBuf>,

    /// 从 --report 中筛选哪些状态（逗号分隔）
    #[arg(
        long,
        value_delimiter = ',',
        value_enum,
        default_value = "missing,size_mismatch,header_invalid,hash_mismatch,index_mismatch,io_error"
    )]
    pub statuses: Vec<FileStatus>,

    /// 未使用 --manifest/--report 时用于生成 patch-manifest 的哈希算法
    #[arg(long, value_enum, default_value_t = HashAlgo::Sha256)]
    pub algo: HashAlgo,

    /// 使用 Ed25519 私钥对生成的 patch-manifest.json 签名
    #[arg(long)]
    pub sign_key: Option<PathBuf>,

    /// 覆盖补丁目录中已存在的有效文件（默认跳过已验证文件以支持断点续提）
    #[arg(long)]
    pub overwrite: bool,

    /// 仅预演筛选结果、字节数和磁盘空间，不写入任何文件
    #[arg(long)]
    pub dry_run: bool,

    /// 跳过 safetensors 文件头结构检查
    #[arg(long)]
    pub skip_header: bool,

    #[command(flatten)]
    pub trust: TrustArgs,

    #[command(flatten)]
    pub filter: FilterArgs,

    #[command(flatten)]
    pub io: IoArgs,
}

#[derive(Debug, Args)]
pub struct ImportArgs {
    /// 补丁包目录（包含 patch-manifest.json 或待导入权重文件）
    #[arg(short, long)]
    pub patch: PathBuf,

    /// 离线目标模型权重目录
    #[arg(short, long)]
    pub target: PathBuf,

    /// 自定义补丁清单路径（默认 <patch>/patch-manifest.json）
    #[arg(long)]
    pub patch_manifest: Option<PathBuf>,

    /// 主清单文件路径（用于校对 base_manifest_id 与逐文件哈希，或配合 --verify-after 全量复验）
    #[arg(short, long)]
    pub manifest: Option<PathBuf>,

    /// 替换前将旧的目标文件移动到备份目录（保留相对路径）
    #[arg(long)]
    pub backup_dir: Option<PathBuf>,

    /// 仅预演 add / replace / skip 计划与峰值空间占用，不修改目标目录
    #[arg(long)]
    pub dry_run: bool,

    /// 导入完成后自动执行校验（配合 --manifest 执行全量复验；否则执行结构检查）
    #[arg(long)]
    pub verify_after: bool,

    /// 配合 --verify-after 导出复验报告 JSON
    #[arg(long)]
    pub report: Option<PathBuf>,

    /// 在既无 patch-manifest 也无 manifest 时允许非校验导入（不推荐）
    #[arg(long)]
    pub allow_unverified: bool,

    /// 跳过 safetensors 文件头结构检查
    #[arg(long)]
    pub skip_header: bool,

    #[command(flatten)]
    pub trust: TrustArgs,

    #[command(flatten)]
    pub io: IoArgs,
}
