# MFA-first chunk FA pipeline

`run_fa_pipeline.py` 保留上游 ingest → DNSMOS → VAD → enhance → ASR → ROVER，并将两个 speaker 的 chunks 组织到 speech archive。FA 现在按 chunk 处理：

1. 所有 chunk 先调用 MFA，按文本脚本和语言证据选择对应语言模型；多语言 chunk 的基线使用主语言。
2. 只有单个 chunk 包含多种语言时才调用 Qwen FA，结果替换该 chunk 的 MFA 基线。不同单语言 chunk 组成的多语言 speech 不会整体进入 Qwen。
3. Qwen 返回任意零时长词时，使用 Qwen 的词序列和时间锚点，将整个 chunk 划分为连续的语言子 chunk，各自使用对应的 MFA 字典、声学模型及语言预分词，再合回原 chunk。若锚点重合、倒序或非有限，导致无法得到正时长语言子段，则按各连续语言段的字母/数字字符数比例重新分配整个 chunk 的音频裁剪范围，继续调用对应语言 MFA。此时记录 `language_partition_method=text_weighted_after_invalid_qwen_anchors`、`estimated_audio_partition=true`；这是估计的裁音频边界，最终词时间仍完全由 MFA 产生，不直接补写 Qwen 词时间。父 chunk 无效或缺失语言资源仍明确失败。
4. 插入结果保持固定；相邻 MFA 正常词按需传播压缩。每个端点相对原始 MFA 时间戳最多移动 20 ms，每词至少保留原时长的 90%；先缩短接触端点，再平移另一端点，已有空隙优先吸收位移。无固定邻词数量，并同时满足各词自己的音频 chunk 边界。超过约束则保留审计记录并标记失败，不强行拼接。

`src/hybrid_policy.py` 实现语言子 chunk 和边界约束；`src/run_hybrid_fa.py` 调用现有 MFA/Qwen 后端。MFA 在独立 CPU 子进程中运行；使用绝对工作目录避免中间软链接失效，并在 Linux 使用 fork 进程模式。中文按汉字、日语用 nagisa 预分词，MFA 使用预分好的文本，避免依赖 MFA 环境内缺失的 spaCy 模型。Qwen 按需加载，使用裁剪后的单声道音频；所有最终时间戳均为源录音坐标。

原有 `src/qwen3-fa+mfa/process.py --input ... --output ...`、仓库 `models/qwen3-fa-mfa/source/qwen3-fa+mfa/process.py` 和 V3 的三个语言 adapter 现在均默认调用同一份混合实现，不需添加开关。兼容桥 `src/hybrid_bridge.py` 保留旧输入及导出格式，并支持带录音偏移的物理裁剪 WAV。旧 CLI 仅在显式 `--fa-policy legacy` 时使用原 Qwen-first 修句逻辑；V3 对照入口为 `legacy_adapter.py`。V3 录音导出会再次检查跨批次边界，最终时间戳以 `align/recordings/*.json` 为准。

```bash
python3 run_fa_pipeline.py --output-root runs/example \
  --mapping /path/to/with_rover_manifest.json \
  --gpus 2 --qwen-device cuda:0 --qwen-batch-size 2 --mfa-jobs 8

# 对已准备好的 ROVER recordings 独立运行 FA：
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=../vendor /path/to/qwen-python \
  src/run_hybrid_fa.py --recordings /path/to/recordings --output runs/hybrid \
  --mfa-jobs 8 --mfa-batch-size 5000 --batch-size 2

# 直接处理 modified_chunks/per_dataset/*.jsonl，使用 modified_text：
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=../vendor /path/to/qwen-python \
  src/run_hybrid_fa.py --modified-chunks /path/to/modified_chunks \
  --output runs/modified_hybrid --mfa-jobs 8 --mfa-batch-size 5000 --batch-size 2

PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

MFA 资源默认从仓库 `models/mfa-<language>/` 读取（可用 `--model-root` 覆盖）；英语、普通话、日语、韩语、泰语、越南语资源名称见 `RESOURCE_NAMES`。其他语言或缺失模型会记录明确错误，不回退到英语。MFA 环境可用 `--mfa-python` 指定；Qwen Python 环境需要 `soundfile`、`soxr`、`torch` 和仓库 vendor 中的 `qwen_asr`。

输出：

- `baseline_mfa/`：所有 chunk 的 MFA 基线，按语言及批次缓存；输入或 MFA 配置改变时拒绝复用。
- `fallback_mfa/`：Qwen 零时长触发的语言子 chunk MFA 结果。
- `raw_qwen_predictions.jsonl`：替换前的原始 Qwen 结果（源录音时间坐标）。
- `alignment_predictions.jsonl`、`batch_results/*.jsonl.gz`：最终 chunk 结果，包括 backend、回退信息、问题和失败原因。
- `boundary_repairs.json`：边界压缩及不可行情况的审计。
- `input_inventory.json`、`summary.json`：输入检查、语言/后端计数、失败、零时长、OOV、分阶段耗时和 RTF。RTF 为 FA 阶段墙钟秒数 / 输入 chunk 音频秒数，包含模型加载与裁剪，不包含输入目录扫描；共享 GPU 的竞争时间包含在墙钟耗时内。
- 主流水线继续输出 `speech_fa_reconciled/`、`fa_data/`、`fa_anomalies/`、`fa_report.json`。多语言本身不作为异常，实际对齐失败和时间戳问题仍进入异常记录。

modified_chunks 模式只处理清单内的 chunk，并检查清单内同录音、同声道的相邻结果；不改写原始数据，也不推断未列出 chunk 的词时间戳。

结果与速度审计（同时验证端点预算、90% 时长、插入时间戳不变及语言子 chunk 后端）：

```bash
python3 src/benchmark_hybrid_fa.py --output runs/modified_hybrid --physical-gpu 2
```

输出 `benchmark_report.json`、`dataset_results.csv` 和 `validation_failures.jsonl`。对齐模型失败与约束验证失败分开计数；可用 `--source-inventory` 提供原始预检查的 `input_inventory.json`，另报包含预检查的 RTF。

CPU 批次可用 `--mfa-batch-workers 2` 并发，总 MFA job 数为该值乘以 `--mfa-jobs`。已完成的批次会按输入与模型配置校验后复用；中断的 gzip 输出会隔离后重跑。`--input-manifest` 可复用经过音频检查的输入；仅在基线阶段中断后续跑时，可用 `--previous-baseline-seconds` 传入前次已用时间，将其计入累计 FA 耗时和 RTF。

可通过 `--mfa-resource-config /path/to/resources.json` 为其他语言提供匹配的字典和声学模型；主流水线也支持同名参数。相对路径以配置文件目录为基准，例如：

```json
{"hi": {"dictionary": "hindi.dict", "acoustic_model": "hindi.zip"}}
```

该参数不安装或生成模型。未配置的语言继续使用内置资源表；资源缺失时明确记录失败。
