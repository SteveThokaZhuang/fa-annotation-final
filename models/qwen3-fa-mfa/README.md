# Default MFA-first hybrid FA patch

The original V3 adapter paths now use `sz-fa/src/run_hybrid_fa.py` by default:

1. Run language-specific MFA on every nonempty chunk.
2. Replace multilingual chunks with Qwen FA.
3. If Qwen emits zero-duration words, split into contiguous language runs and
   align each audio subchunk with the matching MFA model. Invalid/collapsed
   Qwen anchors use explicitly marked text-weighted audio crop boundaries;
   final word times always come from MFA.
4. Keep inserted results fixed and compress neighbouring MFA words within
   20 ms endpoint movement and 90% duration retention. Propagation consumes
   gaps and has no fixed neighbour count. Every word keeps its own chunk bounds.

`final_script/adapter.py`, `chinese_adapter.py`, and `multilingual_adapter.py`
all use this shared implementation. Language adapters select baseline resources;
they no longer select a separate Qwen-first algorithm. Inputs and V3
`{text, chunk, words}` outputs remain compatible, with additional `fa_*` audit
fields and `_item_error` on failed chunks. Timestamps use recording coordinates.

The original FA+MFA command also defaults to hybrid without a new flag:

```bash
python models/qwen3-fa-mfa/source/qwen3-fa+mfa/process.py \
  --input chunks.jsonl --output output
# The sz-fa/src/qwen3-fa+mfa/process.py entry behaves identically.
```

Both physical chunk WAVs with nonzero recording offsets and whole-recording V3
audio are supported. Use the Qwen Python environment (soundfile/soxr available);
MFA runs in its configured CPU environment. Checkpoints/dictionaries remain
external. Base V3 config uses `sz-fa/models/mfa/bin/python` and inherits language
resources from `stage_models.align.mfa_by_language`/`mfa_by_dataset`.

V3's native Qwen-only stage wrapper is disabled for these adapters, including
when an old resources YAML enables it. Recording export reapplies the shared
boundary policy across inference batches; `align/recordings/*.json` contains
the final recording-level timestamps and `fa_boundary_repair` audit. Individual
worker results precede that recording-level reconciliation. Cache identity
includes the shared hybrid code and all language adapters.

For explicit legacy comparison, the old CLI supports `--fa-policy legacy` and
V3 can select `final_script/legacy_adapter.py`. Padding/sentence-repair and
complex-handling options of the old CLI apply to that explicit legacy mode.
The low-level standalone Qwen component remains available as a component.

See [sz-fa/README.md](../../sz-fa/README.md) for policy details, resource overrides,
full-recording execution, output files and validation. Resource installers remain
`scripts/setup_mfa_mandarin.py` and `scripts/setup_mfa_multilingual.py`.
