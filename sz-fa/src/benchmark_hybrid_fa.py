#!/usr/bin/env python3
"""Audit final hybrid FA output and export result/RTF statistics.

Model alignment failures are counted separately from policy/coverage violations.
Only chunks present in the supplied input manifest are compared at boundaries.
"""
import argparse
import collections
import csv
import hashlib
import gzip
import json
import math
from pathlib import Path


def read_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def statistics(rows):
    counts = collections.Counter()
    audio = 0.
    for row in rows:
        audio += row['duration']
        failed = bool(row.get('error'))
        counts['chunks'] += 1
        counts['failed_chunks'] += failed
        counts['review_chunks'] += bool(failed or row.get('issues'))
        counts['successful_chunks'] += not failed
        counts['successful_issue_free_chunks'] += not failed and not row.get('issues')
        counts['words'] += len(row['words'])
        counts['oov_words'] += sum(w['text'] in {'<unk>', 'spn'} for w in row['words'])
        zeros = sum(abs(w['end']-w['start']) <= 1e-7 for w in row['words'])
        counts['zero_duration_chunks'] += bool(zeros)
        counts['successful_zero_duration_chunks'] += bool(zeros) if not failed else 0
        counts['zero_duration_words'] += zeros
        counts['successful_zero_duration_words'] += zeros if not failed else 0
    return dict(counts, audio_seconds=audio)


def audit(root, source_inventory=None, physical_gpu='2'):
    summary = json.loads((root/'summary.json').read_text())
    inputs = list(read_rows(root/'input_manifest.jsonl'))
    rows = list(read_rows(root/'alignment_predictions.jsonl'))
    raw_qwen = list(read_rows(root/'raw_qwen_predictions.jsonl'))
    problems = []
    raw_by = {r['id']: r for r in raw_qwen}
    fallback_by = {}
    for path in (root/'fallback_mfa').glob('*/part*/batch_results/*.jsonl.gz'):
        with gzip.open(path,'rt',encoding='utf-8') as stream:
            for line in stream:
                value=json.loads(line); fallback_by[value['id']]=value
    input_by = {r['id']: r for r in inputs}
    output_by = {r['id']: r for r in rows}
    if len(input_by) != len(inputs) or len(output_by) != len(rows):
        problems.append(dict(reason='duplicate_ids'))
    if input_by.keys() != output_by.keys():
        problems.append(dict(reason='coverage_mismatch', missing=sorted(input_by.keys()-output_by.keys()),
                             extra=sorted(output_by.keys()-input_by.keys())))
    tracks = collections.defaultdict(list)
    errors = collections.Counter()
    for row in rows:
        expected = input_by.get(row['id'])
        if expected is not None:
            if row['text'] != expected['text']:
                problems.append(dict(id=row['id'],reason='input_transcript_changed'))
            multi = len(expected.get('languages') or []) > 1
            # The input manifest is saved before language scanning; final rows
            # retain the scanner's evidence when the input lacks this field.
            if not expected.get('languages'):
                multi = len(row.get('languages') or []) > 1
            if multi == (row['backend'] == 'mfa') and not expected.get('error'):
                problems.append(dict(id=row['id'],reason='incorrect_chunk_backend'))
        tracks[(row.get('dataset'),row.get('recording_id') or row['audio'],row.get('channel',0))].append(row)
        if row.get('error'):
            errors[row['error']] += 1
            continue
        previous = row['chunk_start']
        for index, w in enumerate(row['words']):
            if (not all(math.isfinite(w[k]) for k in ('start','end')) or
                    w['end']-w['start'] <= 1e-7 or w['start'] < previous-1e-7 or
                    w['start'] < row['chunk_start']-1e-7 or w['end'] > row['chunk_end']+1e-7):
                problems.append(dict(id=row['id'],word=index,reason='invalid_successful_timestamp'))
            previous = w['end']
        if row['backend'] == 'mfa' and row.get('original_words') is not None:
            original = row['original_words']
            if len(original) != len(row['words']):
                problems.append(dict(id=row['id'],reason='compression_word_count_changed'))
            for index, (old,new) in enumerate(zip(original,row['words'])):
                if (old['text'] != new['text'] or
                        abs(old['start']-new['start']) > .02000001 or
                        abs(old['end']-new['end']) > .02000001 or
                        new['end']-new['start'] < .9*(old['end']-old['start'])-1e-8):
                    problems.append(dict(id=row['id'],word=index,reason='compression_constraint_violation'))
        if row['backend'] == 'qwen-fa':
            from hybrid_policy import fit_words
            raw = raw_by.get(row['id'])
            if raw is None:
                problems.append(dict(id=row['id'],reason='missing_raw_qwen_audit'))
            else:
                try:
                    expected_words,_=fit_words(raw['words'],row['chunk_start'],row['chunk_end'])
                    if len(expected_words)!=len(row['words']) or any(
                            a['text']!=b['text'] or abs(a['start']-b['start'])>1e-7 or abs(a['end']-b['end'])>1e-7
                            for a,b in zip(expected_words,row['words'])):
                        problems.append(dict(id=row['id'],reason='replacement_timestamps_modified_during_stitch'))
                except ValueError as exc:
                    problems.append(dict(id=row['id'],reason='successful_qwen_outside_compression_constraints',error=str(exc)))
        if row['backend'] == 'mfa-subchunks':
            if any(w.get('source') != 'mfa' for w in row['words']):
                problems.append(dict(id=row['id'],reason='fallback_did_not_replace_qwen_words'))
            parts = row.get('language_subchunks',[])
            if (not parts or abs(parts[0]['start']-row['chunk_start'])>1e-7 or
                    abs(parts[-1]['end']-row['chunk_end'])>1e-7 or
                    any(p['end'] <= p['start'] for p in parts) or
                    any(abs(a['end']-b['start'])>1e-7 for a,b in zip(parts,parts[1:]))):
                problems.append(dict(id=row['id'],reason='invalid_language_partition'))
            expected_words=[]
            for part in parts:
                child=fallback_by.get(part['id'])
                if child is None or child.get('error') or child.get('mfa_language')!=part['language']:
                    problems.append(dict(id=row['id'],part_id=part['id'],reason='incorrect_or_missing_language_backend'))
                    continue
                for old,new in zip(child.get('original_words',[]),child['words']):
                    if (abs(old['start']-new['start'])>.02000001 or abs(old['end']-new['end'])>.02000001 or
                            new['end']-new['start']<.9*(old['end']-old['start'])-1e-8):
                        problems.append(dict(id=row['id'],part_id=part['id'],reason='subchunk_compression_constraint_violation'))
                expected_words.extend(child['words'])
            if len(expected_words)!=len(row['words']) or any(
                    a['text']!=b['text'] or abs(a['start']-b['start'])>1e-7 or abs(a['end']-b['end'])>1e-7
                    for a,b in zip(expected_words,row['words'])):
                problems.append(dict(id=row['id'],reason='fallback_timestamps_modified_during_stitch'))
    for track in tracks.values():
        track.sort(key=lambda r:(r['chunk_start'],r['chunk_end']))
        for left,right in zip(track,track[1:]):
            if (not left.get('error') and not right.get('error') and left['words'] and right['words'] and
                    left['words'][-1]['end'] > right['words'][0]['start']+1e-7):
                problems.append(dict(left=left['id'],right=right['id'],reason='successful_chunk_overlap'))
    failure_categories=collections.Counter()
    failed_rows=[r for r in rows if r.get('error')]
    for row in failed_rows:
        error=row['error']
        category=('missing_language_resources' if 'unsupported MFA language' in error or 'missing MFA resource' in error else
                  'unusable_qwen_time_anchors' if 'anchors do not define positive' in error else
                  'no_mfa_word_intervals' if 'no word intervals' in error else 'other')
        failure_categories[category]+=1
    (root/'failed_chunks.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in failed_rows))
    stats = statistics(rows)
    audio = stats['audio_seconds']
    mixed_audio = sum(r['duration'] for r in rows if r['backend'] != 'mfa')
    fallback_audio = sum(r['duration'] for r in rows if r.get('fallback_reason') == 'qwen_zero_duration')
    timings = summary['timings_seconds']
    raw_zero = sum(abs(w['end']-w['start'])<=1e-7 for r in raw_qwen for w in r['words'])
    report = dict(status='passed' if not problems else 'validation_failed',
        input_chunks=len(inputs), results=stats,
        backend_chunks=dict(collections.Counter(r['backend'] for r in rows)),
        raw_qwen_chunks=len(raw_qwen), raw_qwen_words=sum(len(r['words']) for r in raw_qwen),
        raw_qwen_zero_duration_words=raw_zero,
        raw_qwen_zero_duration_chunks=sum(any(abs(w['end']-w['start'])<=1e-7 for w in r['words']) for r in raw_qwen),
        fallback_partition_failed_chunks=sum(r.get('backend')!='mfa-subchunks' and
            any(abs(w['end']-w['start'])<=1e-7 for w in raw_by.get(r['id'],{}).get('words',[])) for r in rows),
        fallback_successful_chunks=sum(r['backend']=='mfa-subchunks' and not r.get('error') and not r.get('issues') for r in rows),
        fallback_failed_chunks=sum(r['backend']=='mfa-subchunks' and bool(r.get('error') or r.get('issues')) for r in rows),
        fallback_chunks=summary['fallback_chunks'], fallback_subchunks=summary['fallback_subchunks'],
        baseline_failed_chunks=summary['baseline_failed_chunks'],
        failure_reasons=dict(errors), failure_categories=dict(failure_categories), validation_violations=len(problems),
        timing=dict(fa_wall_seconds=summary['elapsed_seconds'],
                    fa_rtf=summary['elapsed_seconds']/audio if audio else None,
                    realtime_speedup=audio/summary['elapsed_seconds'] if summary['elapsed_seconds'] else None,
                    baseline_mfa_seconds=timings['baseline_mfa_seconds'],
                    baseline_mfa_rtf=timings['baseline_mfa_seconds']/audio if audio else None,
                    qwen_seconds=timings['qwen_seconds'], qwen_audio_seconds=mixed_audio,
                    qwen_rtf=timings['qwen_seconds']/mixed_audio if mixed_audio else None,
                    fallback_mfa_seconds=timings['fallback_mfa_seconds'], fallback_audio_seconds=fallback_audio,
                    fallback_mfa_rtf=timings['fallback_mfa_seconds']/fallback_audio if fallback_audio else None,
                    definition='wall seconds / input audio seconds, including model loading and crops; directory preflight excluded'),
        physical_gpu=physical_gpu,
        mfa_batch_workers=summary.get('mfa_batch_workers',1),
        mfa_jobs_per_batch=summary.get('mfa_jobs_per_batch'),
        previous_baseline_seconds=summary.get('previous_baseline_seconds',0.),
        attempt_elapsed_seconds=summary.get('attempt_elapsed_seconds',summary['elapsed_seconds']),
        datasets={name:statistics([r for r in rows if r.get('dataset','recordings')==name])
                  for name in sorted({r.get('dataset','recordings') for r in rows})},
        input_manifest_sha256=hashlib.sha256((root/'input_manifest.jsonl').read_bytes()).hexdigest(),
        boundary_scope='listed input chunks only, grouped by dataset/recording/channel')
    resume_path=root/'resume_metadata.json'
    if resume_path.exists():
        report['resume_metadata']=json.loads(resume_path.read_text())
    if source_inventory:
        inventory=json.loads(source_inventory.read_text())
        report['input_preflight']=inventory
        report['timing']['fa_plus_preflight_seconds']=summary['elapsed_seconds']+inventory['input_scan_seconds']
        report['timing']['fa_plus_preflight_rtf']=report['timing']['fa_plus_preflight_seconds']/audio if audio else None
    (root/'benchmark_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (root/'validation_failures.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in problems))
    with (root/'dataset_results.csv').open('w',newline='') as stream:
        # Counter fields appear only when records exist; use the union instead.
        fields=['dataset',*dict.fromkeys(k for s in report['datasets'].values() for k in s)]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for name,stats in report['datasets'].items():writer.writerow(dict(dataset=name,**stats))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source-inventory',type=Path)
    parser.add_argument('--physical-gpu',default='2')
    args=parser.parse_args()
    report=audit(args.output,args.source_inventory,args.physical_gpu)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if report['validation_violations']:
        raise SystemExit(1)


if __name__=='__main__':main()
