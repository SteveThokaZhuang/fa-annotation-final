#!/usr/bin/env python3
"""MFA baseline on all chunks; replace multilingual chunks with Qwen FA.

Runs in the Qwen Python environment; MFA is isolated in its own CPU subprocess.
Results retain recording timestamps. Input failures remain auditable records.
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from mandarin_tokenization import tokenize as tokenize_mandarin
from hybrid_policy import chunk_languages, primary_language, fit_words, language_subchunks, stitch_chunks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'sz-fa/src/qwen3-fa'))
from core import QwenAligner
from process import word_issues
from run_recordings_mfa import load_rows, run_batch

RESOURCE_NAMES = {
    'en': ('english', 'english_us_arpa', 'english_us_arpa', None),
    'zh': ('mandarin', 'mandarin_china_mfa', 'mandarin_mfa', 'mandarin'),
    'ja': ('japanese', 'japanese_mfa', 'japanese_mfa', 'japanese'),
    'ko': ('korean', 'korean_mfa', 'korean_mfa', 'korean'),
    'th': ('thai', 'thai_mfa', 'thai_mfa', 'thai'),
    'vi': ('vietnamese', 'vietnamese_mfa', 'vietnamese_mfa', 'vietnamese'),
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def read_rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def modified_rows(root, limit=None):
    """Sample offsets in the source manifest refer to its native sample rate."""
    import soundfile as sf
    rows = []
    infos = {}
    for path in sorted((root / 'per_dataset').glob('*.jsonl')):
        for item in read_rows(path):
            audio = item['source_path']
            row = dict(item, id=item['chunk_id'], audio=audio, text=item['modified_text'],
                       channel=int(re.search(r'_c(\d+)_', item['chunk_id']).group(1)),
                       audio_start_sample=item['start_sample'], audio_end_sample=item['end_sample'])
            try:
                if audio not in infos:
                    infos[audio] = sf.info(audio)
                info = infos[audio]
                lo, hi = item['start_sample'], item['end_sample']
                if lo is None or hi is None or not 0 <= lo < hi <= info.frames:
                    raise ValueError('invalid source sample bounds')
                if row['channel'] >= info.channels:
                    raise ValueError('source channel out of range')
                row.update(chunk_start=lo/info.samplerate, chunk_end=hi/info.samplerate,
                           duration=(hi-lo)/info.samplerate, source_sample_rate=info.samplerate)
            except Exception as exc:
                row.update(error='input audio: ' + str(exc), chunk_start=0.,
                           chunk_end=float(item.get('duration') or 0.), duration=float(item.get('duration') or 0.))
            rows.append(row)
            if limit and len(rows) >= limit:
                return rows
        print(json.dumps(dict(stage='scan', dataset=path.stem, chunks=len(rows), audio_files=len(infos))), flush=True)
    return rows


def resources(code, model_root, overrides=None):
    if overrides and code in overrides:
        entry = overrides[code]
        paths = Path(entry['dictionary']), Path(entry['acoustic_model'])
        tokenizer = None
    else:
        if code not in RESOURCE_NAMES:
            raise ValueError('unsupported MFA language: ' + code)
        folder, dictionary, acoustic, tokenizer = RESOURCE_NAMES[code]
        base = model_root / ('mfa-' + folder)
        paths = base / 'dictionary' / (dictionary + '.dict'), base / (acoustic + '.zip')
    for path in paths:
        if not path.exists():
            raise ValueError('missing MFA resource: ' + str(path))
    return *paths, tokenizer


def bounded_normalizer(words, lo, hi, epsilon):
    return fit_words(words, lo, hi)


def mfa_text(text, code, dictionary=None):
    """Pre-tokenize outside MFA's Python 3.14 environment.

    Chinese uses Han character units (the model's dictionary includes them),
    Japanese uses nagisa as in the Qwen frontend; whitespace languages retain
    their existing units. MFA still uses the language-specific phone lexicon.
    """
    if code == 'zh' and dictionary is not None:
        return tokenize_mandarin(text, dictionary)
    if code == 'zh':
        return re.sub(r'([\u3400-\u4dbf\u4e00-\u9fff])', r' \1 ', text)
    if code == 'ja':
        import nagisa
        return ' '.join(nagisa.tagging(text).words)
    if code == 'th':
        from pythainlp.tokenize import word_tokenize
        return ' '.join(word_tokenize(text, keep_whitespace=False))
    return text


def align_mfa(rows, output, args):
    """Group by actual language; cache raw batches against exact input/config."""
    groups = collections.defaultdict(list)
    result = {}
    for row in rows:
        code = row.get('mfa_language') or primary_language(row)
        try:
            prepared = dict(row, original_text=row.get('original_text', row['text']),
                            text=mfa_text(row['text'], code,
                                resources(code, args.model_root, getattr(args, 'mfa_resource_overrides', None))[0]
                                if code == 'zh' else None))
            groups[code].append(prepared)
        except Exception as exc:
            result[row['id']] = dict(row, words=[], error='MFA tokenizer: ' + str(exc))
    for code, group in sorted(groups.items()):
        try:
            dictionary, acoustic, tokenizer = resources(code, args.model_root, getattr(args, 'mfa_resource_overrides', None))
        except ValueError as exc:
            result.update((r['id'], dict(r, words=[], error=str(exc))) for r in group)
            continue
        work = output / code
        (work / 'logs').mkdir(parents=True, exist_ok=True)
        (work / 'batch_results').mkdir(exist_ok=True)
        # Modifying input or resources cannot accidentally reuse old batches.
        signature = hashlib.sha256(json.dumps(dict(rows=group, jobs=args.mfa_jobs,
            mfa_python=str(Path(args.mfa_python).resolve()), mfa_batch_size=args.mfa_batch_size,
            dictionary=str(dictionary.resolve()), acoustic=str(acoustic.resolve()),
            mfa_runner_sha256=hashlib.sha256(Path(__file__).with_name('run_recordings_mfa.py').read_bytes()).hexdigest(),
            validation_sha256=hashlib.sha256(Path(__file__).with_name('alignment_validation.py').read_bytes()).hexdigest(),
            tokenizer_sha256=hashlib.sha256(Path(__file__).with_name('mandarin_tokenization.py').read_bytes()).hexdigest(),
            multiprocessing_start='fork', no_tokenization=True, dictionary_mtime=dictionary.stat().st_mtime_ns, acoustic_mtime=acoustic.stat().st_mtime_ns),
            sort_keys=True).encode()).hexdigest()
        state_path = work / 'input_sha256.txt'
        if state_path.exists() and state_path.read_text() != signature:
            raise ValueError('MFA resume input/config changed: ' + str(work))
        state_path.write_text(signature)
        def process_batch(start):
            batch = group[start:start+args.mfa_batch_size]
            batch_root = work / f'part{start:07d}'
            (batch_root / 'logs').mkdir(parents=True, exist_ok=True)
            (batch_root / 'batch_results').mkdir(exist_ok=True)
            cache = batch_root / 'batch_results/b0000000.jsonl.gz'
            cached = cache.exists()
            if cached:
                try:
                    values = read_rows(cache)
                    if [r['id'] for r in values] != [r['id'] for r in batch]:
                        raise ValueError('cached batch IDs disagree with input')
                    return start, values, True
                except (OSError, EOFError, ValueError):
                    # An interrupted gzip write is not a completed batch.
                    cache.rename(cache.with_name(cache.name + f'.invalid.{time.time_ns()}'))
            try:
                run_batch(batch, 0, batch_root, args.mfa_jobs, args.mfa_python,
                          dictionary, acoustic, 1e-5, None,
                          no_tokenization=True, no_threading=True, timeout=args.mfa_timeout,
                          normalizer=bounded_normalizer, start_method='fork')
                return start, read_rows(cache), False
            except Exception as exc:
                write_rows(batch_root / 'batch_failure.jsonl', [dict(id=r['id'], error=str(exc)) for r in batch])
                return start, [dict(r, words=[], error=str(exc)) for r in batch], False

        completed = 0
        # Only CPU MFA batches overlap. Qwen remains a single small GPU batch.
        # map yields in input order, keeping exports and counts deterministic.
        with ThreadPoolExecutor(max_workers=getattr(args, 'mfa_batch_workers', 1)) as pool:
            for start, values, cached in pool.map(process_batch, range(0, len(group), args.mfa_batch_size)):
                result.update((r['id'], r) for r in values)
                completed += len(values)
                print(json.dumps(dict(stage='mfa', language=code, start=start, done=completed,
                                      total=len(group), cached=cached,
                                      failed=sum(bool(r.get('error')) for r in values))), flush=True)
    return result


def crop(row, path):
    import soundfile as sf
    import soxr
    with sf.SoundFile(row['audio']) as handle:
        lo, hi = row.get('audio_start_sample'), row.get('audio_end_sample')
        if lo is None or hi is None:
            origin = row.get('audio_time_origin', 0.)
            lo, hi = round((row['chunk_start']-origin)*handle.samplerate), round((row['chunk_end']-origin)*handle.samplerate)
        handle.seek(lo)
        audio = handle.read(hi-lo, dtype='float32', always_2d=True)
        if len(audio) != hi-lo or not len(audio):
            raise ValueError('short/empty audio crop')
        audio = audio[:, row.get('audio_channel', row['channel'])]
        if handle.samplerate != 16000:
            audio = soxr.resample(audio, handle.samplerate, 16000)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, audio, 16000)
    return dict(row, audio=str(path), chunk_start=0., chunk_end=row['duration'], language='auto')


def run(rows, output, args):
    started = time.perf_counter()
    for row in rows:
        row['languages'] = chunk_languages(row)
    baseline = align_mfa([r for r in rows if not r.get('error') and r['text'].strip()], output/'baseline_mfa', args)
    previous_baseline_seconds = getattr(args, 'previous_baseline_seconds', 0.)
    timings = dict(baseline_mfa_seconds=time.perf_counter()-started+previous_baseline_seconds)
    # modified_chunks.original_text is provenance from before text repair,
    # whereas the supplied text is the authoritative FA transcript.
    final = {r['id']: dict(baseline.get(r['id'], r), backend='mfa', text=r['text']) for r in rows}
    for r in final.values():
        r.setdefault('words', [])
    retry_ids = {r['id'] for r in rows if not r.get('error') and r['text'].strip()
                 and (baseline.get(r['id'], {}).get('error') or
                      word_issues(baseline.get(r['id'], {}).get('words', []), r['chunk_start'], r['chunk_end'], text=r['text']))}
    # A valid-language MFA failure needs a genuine second alignment attempt too.
    # CPU-only callers retain explicit review results without loading a GPU model.
    retry_invalid = str(args.device).startswith('cuda')
    multi = [r for r in rows if (len(r['languages']) > 1 or (retry_invalid and r['id'] in retry_ids)) and not r.get('error')]
    raw_qwen, pending = [], []
    aligner = None
    qstarted = time.perf_counter()
    if multi:
        aligner = QwenAligner(args.checkpoint, device=args.device, language='auto',
                              backend=getattr(args, 'backend', 'public'))
    for start in range(0, len(multi), args.batch_size):
        active = multi[start:start+args.batch_size]
        crops = []
        for row in active:
            try:
                crops.append((row, crop(row, output/'qwen_audio'/f'{hashlib.sha256(row["id"].encode()).hexdigest()}.wav')))
            except Exception as exc:
                final[row['id']] = dict(row, backend='qwen-fa', words=[], error=str(exc))
        # Isolate failures so one bad example cannot discard its batch peers.
        try:
            values = aligner.batch([local for _, local in crops], strict=False) if crops else []
        except Exception:
            values = []
            for row, local in crops:
                try:
                    values.extend(aligner.batch([local], strict=False))
                except Exception as exc:
                    values.append(((None, str(exc)), local))
        for ((words, lang), local), (row, _) in zip(values, crops):
            value = dict(row, backend='qwen-fa', words=[], qwen_language=lang)
            try:
                if words is None:
                    raise ValueError(lang)
                offset = row['chunk_start']
                value['words'] = [dict(w, start=w['start']+offset, end=w['end']+offset, source='qwen-fa') for w in words]
                raw_qwen.append(dict(value))
                if row['text'].strip() and not words:
                    raise ValueError('Qwen produced no words')
                if any(abs(w['end']-w['start']) <= 1e-7 for w in value['words']):
                    parts = language_subchunks(row, value['words'])
                    for part in parts:
                        part['mfa_language'] = part['language']
                    pending.append((row, parts))
                    value['backend'] = 'mfa-subchunks'
                    value['fallback_reason'] = 'qwen_zero_duration'
                    value['language_partition_method'] = parts[0]['language_partition_method']
                    value['estimated_audio_partition'] = parts[0]['estimated_audio_partition']
                else:
                    value['words'], value['boundary_repair'] = fit_words(value['words'], row['chunk_start'], row['chunk_end'])
            except Exception as exc:
                value['error'] = str(exc)
            final[row['id']] = value
        for _, local in crops:
            Path(local['audio']).unlink(missing_ok=True)
        print(json.dumps(dict(stage='qwen', done=min(start+len(active),len(multi)), total=len(multi))), flush=True)
    # Release only this process's GPU model before CPU fallback work.
    if aligner is not None:
        del aligner
        import torch
        torch.cuda.empty_cache()
    timings['qwen_seconds'] = time.perf_counter()-qstarted
    fstarted = time.perf_counter()
    fallback = align_mfa([part for _, parts in pending for part in parts], output/'fallback_mfa', args)
    for row, parts in pending:
        value = final[row['id']]
        values = [fallback[p['id']] for p in parts]
        value['language_subchunks'] = [dict(id=p['id'], language=p['language'], start=p['chunk_start'], end=p['chunk_end'],
                                           language_partition_method=p['language_partition_method'],
                                           estimated_audio_partition=p['estimated_audio_partition'],
                                           error=v.get('error')) for p, v in zip(parts, values)]
        if any(v.get('error') for v in values):
            value['error'] = 'MFA language subchunk failed: ' + '; '.join(v['error'] for v in values if v.get('error'))
        else:
            value['words'] = [dict(w, language=p['language']) for p, v in zip(parts, values) for w in v['words']]
    timings['fallback_mfa_seconds'] = time.perf_counter()-fstarted
    results = [final[r['id']] for r in rows]
    repairs = stitch_chunks(results)
    write_rows(output/'raw_qwen_predictions.jsonl', raw_qwen)
    write_rows(output/'alignment_predictions.jsonl', results)
    write_rows(output/'batch_results/b0000000.jsonl.gz', results)
    dump(output/'boundary_repairs.json', repairs)
    for r in results:
        r['issues'] = word_issues(r['words'], r['chunk_start'], r['chunk_end'],
                                  text=r.get('alignment_text', r['text']))
    # Write after audit, so all export formats contain the same issues.
    write_rows(output/'alignment_predictions.jsonl', results)
    write_rows(output/'batch_results/b0000000.jsonl.gz', results)
    write_rows(output/'failures.jsonl', [dict(id=r['id'], error=r.get('error'), issues=r['issues']) for r in results if r.get('error') or r['issues']])
    audio = sum(r['duration'] for r in rows)
    attempt_elapsed = time.perf_counter()-started
    elapsed = attempt_elapsed+previous_baseline_seconds
    def stats(values):
        words = [w for r in values for w in r['words']]
        return dict(chunks=len(values), words=len(words),
                    failed_chunks=sum(bool(r.get('error')) for r in values),
                    review_chunks=sum(bool(r.get('error') or r.get('issues')) for r in values),
                    zero_duration_words=sum(abs(w['end']-w['start'])<=1e-7 for w in words),
                    oov_words=sum(w['text'] in {'<unk>', 'spn'} for w in words),
                    audio_seconds=sum(r['duration'] for r in values))
    summary = dict(method='mfa_first_chunk_qwen', complete=True, status='complete', device=args.device,
                   totals=stats(results), backend_chunks=dict(collections.Counter(r['backend'] for r in results)),
                   multilingual_chunks=sum(len(r['languages']) > 1 for r in rows),
                   invalid_mfa_qwen_retry_chunks=sum(r['id'] in retry_ids for r in multi), fallback_chunks=len(pending),
                   fallback_subchunks=sum(len(parts) for _,parts in pending),
                   baseline_failed_chunks=sum(bool(r.get('error')) for r in baseline.values()),
                   raw_qwen_zero_duration_words=sum(abs(w['end']-w['start'])<=1e-7 for r in raw_qwen for w in r['words']),
                   timings_seconds=timings, elapsed_seconds=elapsed,
                   attempt_elapsed_seconds=attempt_elapsed, previous_baseline_seconds=previous_baseline_seconds,
                   mfa_batch_workers=getattr(args, 'mfa_batch_workers', 1), mfa_jobs_per_batch=args.mfa_jobs if hasattr(args, 'mfa_jobs') else None,
                   rtf_wall=elapsed/audio if audio else None,
                   datasets={dataset: stats([r for r in results if r.get('dataset', 'recordings') == dataset]) for dataset in sorted({r.get('dataset','recordings') for r in results})})
    summary['totals']['rtf_wall'] = summary['rtf_wall']
    dump(output/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--recordings', type=Path)
    inputs.add_argument('--modified-chunks', type=Path)
    inputs.add_argument('--input-manifest', type=Path, help='Resume from a previously validated input_manifest.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-root', type=Path, default=ROOT/'models')
    parser.add_argument('--mfa-resource-config', type=Path, help='JSON language -> dictionary/acoustic_model path overrides')
    parser.add_argument('--mfa-python', type=Path, default=ROOT/'sz-fa/models/mfa/bin/python')
    parser.add_argument('--mfa-jobs', type=int, default=8)
    parser.add_argument('--mfa-batch-size', type=int, default=2000)
    parser.add_argument('--mfa-batch-workers', type=int, default=1, help='Concurrent CPU MFA batches; total jobs = workers * mfa-jobs')
    parser.add_argument('--previous-baseline-seconds', type=float, default=0., help='Elapsed seconds from interrupted baseline attempts, included in cumulative RTF')
    parser.add_argument('--mfa-timeout', type=int, default=14400)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'sz-fa/models/qwen3-forced-aligner/checkpoints')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--backend', choices=['public', 'native'], default='public')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.previous_baseline_seconds < 0 or min(args.mfa_batch_workers, args.mfa_jobs, args.mfa_batch_size, args.batch_size) < 1 or args.mfa_batch_size > 5000:
        parser.error('batch/job sizes must be positive and MFA batch size <= 5000')
    args.mfa_resource_overrides = {}
    if args.mfa_resource_config:
        config_path = args.mfa_resource_config.resolve()
        args.mfa_resource_overrides = json.loads(config_path.read_text())
        for entry in args.mfa_resource_overrides.values():
            for key in ('dictionary', 'acoustic_model'):
                path = Path(entry[key])
                entry[key] = str(path if path.is_absolute() else (config_path.parent/path).resolve())
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows = (read_rows(args.input_manifest) if args.input_manifest else
            modified_rows(args.modified_chunks, args.limit) if args.modified_chunks else
            load_rows(args.recordings) if any(args.recordings.glob('*.json')) else [])
    if args.limit:
        rows = rows[:args.limit]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('duplicate chunk IDs')
    dump(args.output/'input_inventory.json', dict(chunks=len(rows), audio_seconds=sum(r['duration'] for r in rows),
        input_errors=sum(bool(r.get('error')) for r in rows), input_scan_seconds=time.perf_counter()-started,
        languages=dict(collections.Counter('+'.join(chunk_languages(r)) for r in rows))))
    write_rows(args.output/'input_manifest.jsonl', rows)
    run(rows, args.output, args)


if __name__ == '__main__':
    main()
