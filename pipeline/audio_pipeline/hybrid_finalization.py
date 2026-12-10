"""Apply the shared boundary constraints after all V3 recording batches arrive."""
import copy
from pathlib import Path
import sys

METHOD = 'mfa_first_chunk_qwen'


def reconcile(values):
    if not any(v.get('fa_method') == METHOD for v in values):
        return values, None
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'sz-fa/src'))
    from hybrid_policy import stitch_chunks
    output = copy.deepcopy(values)
    rows = []
    for value in output:
        chunk = value['chunk']
        rows.append(dict(id=chunk['id'], audio=chunk.get('audio_path') or chunk.get('path'),
            recording_id=chunk['recording_id'], channel=chunk['channel'],
            chunk_start=chunk['start'], chunk_end=chunk['end'], words=value.get('words', []),
            original_words=value.get('fa_original_words', value.get('words', [])),
            backend=value.get('fa_backend', 'mfa'),
            **({'error':value['fa_error']} if value.get('fa_error') else {})))
    repairs = stitch_chunks(rows)
    for value, row in zip(output, rows):
        value['words'] = row['words']
        value['fa_recording_reconciled'] = True
        if row.get('error'):
            value['fa_error'] = row['error']
            value['alignment_status'] = 'failed'
    return output, dict(method=METHOD, repairs=repairs,
        failed_chunks=sum(bool(r.get('error')) for r in rows))
