# SafetensorsSign (`stsign`)

面向百 GB ~ TB 级大模型权重（如 DeepSeek-V4.1 等 `.safetensors` 分片 + `index.json` + 配置文件）从互联网下载并拷贝到离线/气隙 GPU 服务器的 **Rust 单二进制 CLI 工具**。

覆盖完整的离线校验与增量修复闭环：

1. **生成清单（`sign`）**：扫描健康源目录，校验 Safetensors 结构与索引，生成 SHA-256（默认，兼容 `sha256sum`）或 BLAKE3 清单，附带 `.sha256` 自校验与可选 Ed25519 防篡改签名。
2. **无清单快检（`check`）**：直接校验 `*.safetensors` 文件头（长度、`dtype`/`shape`/`data_offsets` 边界、无重叠/无空洞）与 `*.safetensors.index.json` 一致性。
3. **目标端校验（`verify`）**：精准区分 `missing`、`size_mismatch`、`header_invalid`、`hash_mismatch`、`index_mismatch`、`io_error`、`extra`，导出 `verify-report.json` 与 `bad-files.txt`。
4. **筛选提取补丁（`extract`）**：按 `verify-report.json`、文本文件列表（`--list`）或通配符（`--include`/`--exclude`）从源目录找出对应文件，单遍流式边拷边校验并生成 `patch-manifest.json`。
5. **增量原子导入（`import`）**：在离线目标端先预检磁盘空间与版本 `manifest_id`，再以 **同盘临时文件 + 边写边算哈希 + `sync_all` + 原子重命名** 增量导入；已健康文件自动跳过，支持 `--dry-run`、`--backup-dir` 与 `--verify-after`。

---

## 快速开始：离线闭环流程

假设联网下载机上有完整源权重 `/data/DeepSeek-V4.1`，离线 GPU 服务器目标目录为 `/models/DeepSeek-V4.1`。

### 0. （可选）生成 Ed25519 签名密钥对

```bash
stsign keygen --out-dir ./keys
# 私钥 keys/stsign_ed25519.key 留在联网端妥善保存（Unix 下自动设为 0600）
# 公钥 keys/stsign_ed25519.pub 随工具拷入离线端用于验签
```

### 1. 联网端：校验源权重并生成清单

```bash
stsign sign \
  --dir /data/DeepSeek-V4.1 \
  --out ./transfer/stsign-manifest.json \
  --algo sha256 \
  --sign-key ./keys/stsign_ed25519.key \
  --sha256sums ./transfer/SHA256SUMS
```

> 可选：使用 `--algo blake3` 提升多核/无 SHA-NI 环境吞吐；中断续扫或模型增量更新可配合 `--reuse-unchanged <old-manifest.json>`。

### 2. 离线端：校验已拷贝的权重

先将 `stsign`、`stsign-manifest.json`（及 `.sha256`、可选 `.sig` 与 `.pub`）拷入离线机：

```bash
# 秒级初筛（仅校验大小、safetensors 文件头哈希/结构与 index.json，不读完整体）
stsign verify \
  --dir /models/DeepSeek-V4.1 \
  --manifest ./transfer/stsign-manifest.json \
  --verify-key ./keys/stsign_ed25519.pub \
  --quick

# 完整严格校验并导出差异报告（检测静默比特翻转）
stsign verify \
  --dir /models/DeepSeek-V4.1 \
  --manifest ./transfer/stsign-manifest.json \
  --verify-key ./keys/stsign_ed25519.pub \
  --require-self-checksum \
  --require-sig \
  --report ./transfer/verify-report.json \
  --bad-list ./transfer/bad-files.txt
```

> 无清单时也可直接执行 `stsign check --dir /models/DeepSeek-V4.1` 做结构与索引快检。

### 3. 联网端：根据报告从源目录筛选并提取补丁包

将 `verify-report.json` 带回联网端：

```bash
# 先预演确认待拷贝文件清单与空间
stsign extract \
  --source /data/DeepSeek-V4.1 \
  --report ./transfer/verify-report.json \
  --manifest ./transfer/stsign-manifest.json \
  --verify-key ./keys/stsign_ed25519.pub \
  --out /mnt/usb/patch-v4.1 \
  --dry-run

# 实际提取（边拷边校验，支持断点续提）
stsign extract \
  --source /data/DeepSeek-V4.1 \
  --report ./transfer/verify-report.json \
  --manifest ./transfer/stsign-manifest.json \
  --verify-key ./keys/stsign_ed25519.pub \
  --sign-key ./keys/stsign_ed25519.key \
  --out /mnt/usb/patch-v4.1
```

也支持脱离校验报告直接按列表或通配符提取：

```bash
# 按文件列表（每行一个相对路径，支持 # 注释与 Windows 反斜杠）
stsign extract --source /data/DeepSeek-V4.1 --list ./bad-files.txt --out /mnt/usb/patch

# 按 glob 规则筛选
stsign extract --source /data/DeepSeek-V4.1 --include "*.safetensors" --exclude "*00001*" --out /mnt/usb/patch
```

### 4. 离线端：增量原子导入补丁包并复验

```bash
# 预演 add / replace / skip 与峰值临时空间占用
stsign import \
  --patch /mnt/usb/patch-v4.1 \
  --target /models/DeepSeek-V4.1 \
  --manifest ./transfer/stsign-manifest.json \
  --verify-key ./keys/stsign_ed25519.pub \
  --dry-run

# 正式导入（可选 --backup-dir 备份旧损坏文件，完成后自动执行全量复验）
stsign import \
  --patch /mnt/usb/patch-v4.1 \
  --target /models/DeepSeek-V4.1 \
  --manifest ./transfer/stsign-manifest.json \
  --verify-key ./keys/stsign_ed25519.pub \
  --require-self-checksum \
  --require-sig \
  --backup-dir /models/DeepSeek-V4.1.bak \
  --verify-after \
  --report ./transfer/final-verify-report.json
```

---

## 退出码

| 退出码 | 含义 |
|---|---|
| `0` | 全部校验通过 / 操作成功 |
| `1` | CLI 参数或配置错误 |
| `2` | 检测到损坏 / 缺失 / 大小不符 / 文件头或索引异常（`--strict-extra` 下含多余文件） |
| `3` | 清单自校验或 Ed25519 签名验证失败 / `manifest_id` 版本不匹配 |
| `4` | IO / 权限 / 磁盘空间不足 / 运行时错误 |

---

## 关键安全与兼容性设计

- **确定性 `manifest_id`**：基于排序后的 `(path, size, algorithm, hash)` 计算长度前缀 SHA-256 摘要，防止跨模型版本混用 `verify-report.json` 或补丁包。
- **分离自校验与 Ed25519 签名**：直接对清单 JSON 原始字节校验与签名，避免 JSON 规范化歧义；`.sha256` 可直接使用系统 `sha256sum -c` 验证。
- **跨平台路径安全**：清单内统一 POSIX `/` 相对路径，严格拒绝绝对路径、`..`、盘符、反斜杠、控制字符以及 Windows 大小写碰撞。
- **新型量化 dtype 兼容**：默认对未内置字节宽度的扩展/量化 dtype（如新型 FP4/FP6 等）给出 `warning` 而非误判损坏，同时继续校验偏移越界与区间重叠；如需严格模式可加 `--strict-dtypes`。
- **原子替换不损原文件**：`import` 先写入目标文件同目录隐藏临时文件 `.<name>.stsign.tmp` 并完成哈希及文件头校验，失败立即删除临时文件并保留原目标文件。
- **默认忽略规则**：自动排除 `.git/**`、`.cache/**`、`*.tmp`、`*.part`、`*.stsign.tmp`、`stsign-manifest.json*`、`patch-manifest.json*`、`verify-report*.json`、`bad-files*.txt`、`.DS_Store`、`Thumbs.db`（可用 `--no-default-excludes` 关闭）。
- **并发调优**：`-j / --jobs` 默认取 `clamp(CPU核数, 1, 4)`；机械盘建议设 `-j 1` 或 `-j 2`，NVMe/RAID 可按需调至 `-j 4` ~ `-j 8`。

---

## 构建与 CI

本仓库通过 GitHub Actions（[.github/workflows/ci.yml](.github/workflows/ci.yml)）在推送到 `main` 和 `v*` 标签时自动执行：

- `ubuntu-latest` 与 `windows-latest` 全量单元及端到端测试（`cargo test --locked --all-targets`）与 `clippy -D warnings`
- 自动构建零依赖单二进制产物及 `.sha256` 校验文件：
  - `stsign-linux-x86_64-musl`
  - `stsign-linux-aarch64-musl`
  - `stsign-windows-x86_64.exe`

本地构建命令：

```bash
# 当前平台（默认启用纯 Rust blake3，无需系统 C 编译器）
cargo build --release

# Linux 静态 musl 构建（需 musl-tools）
rustup target add x86_64-unknown-linux-musl
cargo build --release --target x86_64-unknown-linux-musl

# 若在装有 C 编译器/汇编器的 Linux 环境追求极限 BLAKE3 AVX2/AVX-512 吞吐
cargo build --release --no-default-features
```
