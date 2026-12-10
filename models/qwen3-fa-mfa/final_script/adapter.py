"""Default V3 FA: MFA baseline, multilingual Qwen replacement, language MFA fallback."""
from pathlib import Path
import sys
import tempfile
from audio_pipeline.common import ROOT

sys.path.insert(0, str(ROOT/'sz-fa/src'))
from hybrid_bridge import METHOD, run_rows
from process_speeches import normalize_language


class Adapter:
    def __init__(self, job):
        self.job = job
        self.cfg = dict(job.get('settings', {}))
        self.root = ROOT
        self.device = 'cuda:0' if job.get('device') is not None else 'cpu'
        self.mfa_python = self._configured_path('mfa_python', 'sz-fa/models/mfa/bin/python')
        self.dictionary = self._configured_path('dictionary', 'models/mfa-english/dictionary/english_us_arpa.dict')
        self.acoustic_model = self._configured_path('acoustic_model', 'models/mfa-english/english_us_arpa.zip')
        self.mfa_jobs = int(job.get('mfa_jobs', 8))
        self.mfa_timeout = int(job.get('mfa_timeout', 1800))
        self.metrics = dict(fa_method=METHOD)

    def _configured_path(self, name, default):
        path = Path(self.job.get(name, default))
        return (path if path.is_absolute() else self.root/path).resolve()

    @staticmethod
    def _row(item):
        chunk = item['chunk']
        audio = chunk.get('audio_path') or chunk.get('path')
        if not audio:
            raise ValueError('Alignment chunk has no audio path')
        start = float(chunk.get('start', 0.))
        end = float(chunk.get('end', start+chunk.get('duration', 0.)))
        return dict(id=item['id'], audio=str(Path(audio).resolve()), text=item['text'],
            duration=end-start, chunk_start=start, chunk_end=end,
            audio_start_sample=chunk.get('audio_start_sample'), audio_end_sample=chunk.get('audio_end_sample'),
            recording_id=chunk.get('recording_id'), channel=int(chunk.get('channel') or 0),
            language=item.get('language'), language_evidence=item.get('language_evidence') or
                [h.get('language') for h in (item.get('hypotheses') or []) if h])

    def process(self, item):
        return self.process_batch([item])[0]

    def process_batch(self, items):
        if not items:
            return []
        declared = normalize_language(self.cfg.get('language', 'English'))
        code = declared or normalize_language(self.job.get('mfa_language')) or 'en'
        overrides = {}
        if code and code != 'unknown':
            overrides[code] = dict(dictionary=str(self.dictionary), acoustic_model=str(self.acoustic_model))
        rows = [self._row(i) for i in items]
        for row in rows:
            # Han-only Japanese and ASCII Vietnamese require the dataset hint.
            if not row.get('language') and declared in ('ja', 'vi'):
                row['language'] = declared
        with tempfile.TemporaryDirectory(prefix='hybrid-fa-v3-') as directory:
            predictions = run_rows(rows, Path(directory),
                checkpoint=self.job['checkpoint'], mfa_python=self.mfa_python,
                device=self.device, backend=self.job.get('backend', 'public'), batch_size=int(self.cfg.get('batch_size', 4)),
                mfa_jobs=self.mfa_jobs, mfa_timeout=self.mfa_timeout, resource_overrides=overrides)
        values = []
        for item, prediction in zip(items, predictions):
            value = dict(text=item['text'], chunk=item['chunk'], words=prediction['words'],
                fa_method=METHOD, fa_backend=prediction['backend'],
                fa_original_words=prediction.get('original_words', prediction['words']),
                fa_issues=prediction.get('issues', []),
                fa_language_subchunks=prediction.get('language_subchunks', []),
                fa_estimated_audio_partition=prediction.get('estimated_audio_partition', False))
            if prediction.get('error') or prediction.get('issues'):
                value['_item_error'] = prediction.get('error') or 'Invalid hybrid FA word timestamps'
            if not item['text'].strip():
                value['empty_transcript'] = True
            if prediction.get('languages'):
                value['languages'] = prediction['languages']
                value['language'] = prediction['languages'][0] if len(prediction['languages']) == 1 else 'auto'
                value['language_evidence'] = prediction['languages']
            values.append(value)
        return values

    def close(self):
        pass

    def close_job(self):
        pass
