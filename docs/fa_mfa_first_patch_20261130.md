# MFA-first FA 默认补丁（2026-11-30）

补丁文件为 [`patches/mfa_first_chunk_qwen.patch`](../patches/mfa_first_chunk_qwen.patch)，基线提交为 `80716a0ff5de98202919b98dc09b45e9e0be7d9a`。应用方法及 SHA256 清单见 [`patches/README.md`](../patches/README.md) 和 [`mfa_first_chunk_qwen.manifest.json`](../patches/mfa_first_chunk_qwen.manifest.json)。当前工作区已经包含补丁，应用命令用于另一份干净原始仓库。

## 默认入口和实现

以下入口统一使用 `sz-fa/src/run_hybrid_fa.py`，不需要添加开关：

- `sz-fa/run_fa_pipeline.py`
- `sz-fa/src/qwen3-fa+mfa/process.py --input ... --output ...`
- `models/qwen3-fa-mfa/source/qwen3-fa+mfa/process.py --input ... --output ...`
- V3 `align` 的 `adapter.py`、`chinese_adapter.py`、`multilingual_adapter.py`

共享兼容层是 `sz-fa/src/hybrid_bridge.py`，语言分段和压缩算法是 `sz-fa/src/hybrid_policy.py`。旧 CLI 仅在显式 `--fa-policy legacy` 时使用原 Qwen-first 修句逻辑；V3 对照模块为 `legacy_adapter.py`。低层纯 Qwen 组件保留独立用途。

## 处理逻辑

1. 所有非空 chunk 先跑对应主语言 MFA。
2. 扫描每个 chunk 的文本和语言证据，仅多语言 chunk 使用 Qwen FA 替换 MFA 基线。不同单语言 chunk 组成的多语言 speech 不会整体送入 Qwen。
3. Qwen 出现零时长词时，按其词序列划分连续语言子 chunk，分别使用正确的语言 MFA，再拼回原 chunk。
4. 若 Qwen 锚点重合、倒序或非有限，不能切出正时长子段，则按各语言段的字母/数字字符数比例重新分配整个 chunk 的音频裁剪范围，并继续调用语言 MFA。记录 `language_partition_method=text_weighted_after_invalid_qwen_anchors` 和 `estimated_audio_partition=true`。这只是估计音频裁剪边界，最终词时间仍由 MFA 生成。
5. 插入结果固定；相邻正常 MFA 词先缩短接触端点，必要时移动另一端点，并向外传播。间隙优先吸收位移，不设固定邻词数量。每个端点相对原始词最多移动 20 ms，每词至少保留原时长的 90%，同时满足自身 chunk 边界。不可行时明确失败。

本版仍会报告缺失语言资源、MFA 无词区间及不可行边界；不能把“进入 MFA 回退”当作“最终对齐成功”。估计分区的来源会保留在输出中。

## 兼容和输出

保留原 CLI 的 `--input`/`--output` 及标准导出格式，兼容完整录音和带全局偏移的物理裁剪 WAV。内部时间戳统一使用 recording 坐标，物理音频原点通过 `audio_time_origin` 显式传递；reconcile 不再重复添加偏移。

V3 保留 `{text, chunk, words}`，增加 `fa_*` 审计字段；失败结果通过 `_item_error` 交给 worker 记录。V3 原生 Qwen-only stage wrapper 不再绕过默认 adapter。录音导出统一处理跨批次接触，以 `align/recordings/*.json` 为最终录音级时间轴，单条 worker 结果是录音拼接前版本。

缓存指纹包含共享实现、语言 adapters 和录音边界处理代码，防止复用旧算法结果。英文、中文、日文、韩文、泰文、越南文资源按语言选择，其他资源可显式提供；模型权重、MFA 环境和字典不放进代码补丁。

## 验证结果

- 31 项测试全部通过，包括 29 个真实锚点失败案例的切分回归、默认入口分发、跨批次传播、不可行边界、日文汉字提示及物理裁音频原点。
- 补丁在干净基线上通过 `git apply --check`、实际应用和全部 31 项测试。无关 ASR/ROVER 工作区改动没有打入补丁。
- 两个旧 CLI 和 V3 默认 adapter 使用真实英语音频、CPU MFA 冒烟测试通过，输出为 `mfa_first_chunk_qwen`，词时间保持源录音坐标。
- GPU 2 实测 34 个样本：1 个单语言对照、4 个多语言对照、原 29 个锚点失败案例；33 个多语言 chunk 实际调用 Qwen，5 个对照全部成功。
- 原 29 个案例全部进入 MFA 子段回退，13 个最终成功；剩余 16 个为 7 个缺 Hindi 资源、9 个 MFA 未返回词区间。此次真实 Qwen 输出中 25 个使用估计音频分区，其余锚点有效。
- 共 18 个成功、16 个明确失败；成功结果零时长词为 0，时间戳/压缩审计违规为 0。小样本 FA 耗时约 203 秒，包含模型加载和多次 MFA 启动，不能作为全量吞吐估计。

本机验证记录保存在仓库相邻 `temp/` 目录：

- `hybrid_default_patch_tests.log`
- `hybrid_patch_clean_apply_20261130/tests.log`
- `hybrid_default_smoke_20261130/report.json`
- `hybrid_default_qwen_validation_20261130/validation_summary.json`
- `hybrid_default_qwen_validation_20261130/results/benchmark_report.json`

本轮没有重跑全量数据，也没有覆盖原 FA 或 annotation 产物。用户要求停止的四卡 annotation、自动重启、进度和收尾进程均已停止；GPU 2 验证随后结束，四张 GPU 已释放。
