# 默认 MFA-first FA 补丁

`mfa_first_chunk_qwen.patch` 基于提交 `80716a0ff5de98202919b98dc09b45e9e0be7d9a`，包括完整混合逻辑、原入口默认接入、旧逻辑显式对照入口、边界压缩和锚点失效回退、测试与组件说明。所需的 Qwen `auto` 语言支持一起包含在补丁中。没有包含无关 ASR/ROVER 工作区改动、模型权重、环境或运行结果。

当前仓库已应用这些源码变更。在另一份干净原始仓库的根目录执行：

```bash
git apply --check /path/to/mfa_first_chunk_qwen.patch
git apply /path/to/mfa_first_chunk_qwen.patch
PYTHONDONTWRITEBYTECODE=1 /path/to/qwen-python -m unittest discover \
  -s sz-fa/tests -p 'test_hybrid*.py' -v
```

默认调用覆盖：

- `sz-fa/run_fa_pipeline.py`
- `sz-fa/src/qwen3-fa+mfa/process.py --input ... --output ...`
- `models/qwen3-fa-mfa/source/qwen3-fa+mfa/process.py --input ... --output ...`
- V3 `align` 的 English、Chinese 和 multilingual adapters

它们使用同一份 `sz-fa/src/run_hybrid_fa.py`。原低层纯 Qwen 组件仍可独立使用。原 Qwen-first 修句模式需要旧 CLI 显式传入 `--fa-policy legacy`，或 V3 显式选择 `legacy_adapter.py`。

Qwen 环境需要 soundfile、soxr 及原 Qwen 依赖；MFA Python、各语言字典/声学模型和 Qwen checkpoint 按现有外部资源配置提供。缺失语言模型和无法对齐的短音频仍会明确失败。估计的语言音频切分只用于 MFA 裁剪，最终词时间由 MFA 给出。

V3 录音级输出会统一处理跨批次边界，以 `align/recordings/*.json` 为最终录音时间轴；单条 worker 输出为录音拼接前的结果。FA 缓存指纹包含共享实现，避免将旧 Qwen-first 缓存当作本版结果。

补丁已在干净基线完成应用与 31 项回归测试；两个原 CLI 和 V3 adapter 已完成真实 CPU MFA 冒烟测试。GPU Qwen 验证结果另保存在本机 `temp/hybrid_default_qwen_validation_20261130/`。
