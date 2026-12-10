"""Compatibility bridge for original CLI and V3 adapters to the shared FA policy.

Run the engine in its own interpreter to avoid collisions with the original
adapters' generic ``core``/``process`` modules. MFA remains a CPU subprocess.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
METHOD = 'mfa_first_chunk_qwen'


def audio_row(row):
    """Support both whole recordings and physical crops with recording offsets."""
    import soundfile as sf
    value = dict(row)
    value['channel'] = int(value.get('channel') or 0)
    info = sf.info(value['audio'])
    value.setdefault('audio_time_origin', 0.)
    value.setdefault('audio_channel', 0 if info.channels == 1 else value['channel'])
    value.setdefault('audio_start_sample', None)
    value.setdefault('audio_end_sample', None)
    physical = (value['audio_start_sample'] in (None, 0) and
                value['audio_end_sample'] in (None, info.frames) and
                math.isclose(info.duration, value['duration'], abs_tol=.08))
    if physical:
        value['audio_time_origin'] = value['chunk_start']
        value['audio_start_sample'], value['audio_end_sample'] = 0, info.frames
    return value


def run_rows(rows, output, *, checkpoint, mfa_python, model_root=ROOT/'models',
             device='cuda:0', backend='public', batch_size=4, mfa_jobs=8, mfa_timeout=1800,
             resource_overrides=None, python=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/'bridge_input.jsonl'
    prepared = [audio_row(r) for r in rows]
    manifest.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in prepared))
    command = [str(python or sys.executable), str(ROOT/'sz-fa/src/run_hybrid_fa.py'),
               '--input-manifest', str(manifest), '--output', str(output),
               '--checkpoint', str(checkpoint), '--device', str(device), '--backend', backend,
               '--batch-size', str(batch_size), '--model-root', str(model_root),
               '--mfa-python', str(mfa_python), '--mfa-jobs', str(mfa_jobs),
               '--mfa-timeout', str(mfa_timeout)]
    if resource_overrides:
        config = output/'mfa_resource_overrides.json'
        config.write_text(json.dumps(resource_overrides))
        command += ['--mfa-resource-config', str(config)]
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT/'vendor')+os.pathsep+env.get('PYTHONPATH', '')
    log = output/'hybrid.log'
    with log.open('w') as handle:
        result = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Hybrid FA failed: '+log.read_text()[-6000:])
    predictions = [json.loads(l) for l in (output/'alignment_predictions.jsonl').open() if l.strip()]
    if [r['id'] for r in predictions] != [r['id'] for r in rows]:
        raise ValueError('Hybrid FA returned incomplete or reordered results')
    return predictions


def cli_run(args):
    """Preserve --input and standard exports of the original FA+MFA CLI."""
    # These imports belong to the original CLI's already selected source tree.
    from process import load_rows
    from prediction_format import write_predictions, export_json
    from process_speeches import normalize_language
    rows = load_rows(args.input)
    overrides = {}
    code = normalize_language(args.language)
    if code in ('ja', 'vi'):
        for row in rows:
            if not row.get('language'):
                row['language'] = code
    if code and code != 'unknown':
        overrides[code] = dict(dictionary=str(args.dictionary.resolve()), acoustic_model=str(args.acoustic_model.resolve()))
    predictions = run_rows(rows, args.output, checkpoint=args.checkpoint,
        mfa_python=args.mfa_python, device=args.device, backend=args.backend, batch_size=args.batch_size,
        mfa_jobs=args.mfa_jobs, mfa_timeout=args.mfa_timeout, resource_overrides=overrides)
    write_predictions(args.output, predictions)
    if args.export_unit:
        normalized = [json.loads(l) for l in (args.output/'predictions.jsonl').open() if l.strip()]
        export_json(args.output, normalized, args.export_unit)
