"""Regression: a timestamped OOV must not pass as aligned speech."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import redirect_stdout
import io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from alignment_validation import content_issues, granularity_issues
from mandarin_tokenization import tokenize


class AlignmentContentTests(unittest.TestCase):
    def test_coarse_units_preserve_single_words_and_backchannels(self):
        for text in ('mm-mm', 'uh-huh', 'français', 'm16s', 'quinceañera'):
            self.assertEqual(granularity_issues([dict(text=text, start=0., end=1.)]), [])
        for text in ('hello world', 'déjà vu', '这是超过八个字的整句'):
            reasons = {i['reason'] for i in granularity_issues([dict(text=text, start=0., end=1.)])}
            self.assertIn('coarse_word_unit', reasons)

    def test_hybrid_audits_oov_even_if_cached_backend_reports_success(self):
        import run_hybrid_fa as engine
        row = dict(id='bad', text='你好', language='zh', chunk_start=0., chunk_end=1.,
                   duration=1., audio='unused', channel=0)
        value = dict(row, words=[dict(text='<unk>', start=.1, end=.5)])
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(engine, 'align_mfa', return_value={'bad': value}), redirect_stdout(io.StringIO()):
                report = engine.run([row], Path(temp), SimpleNamespace(device='cpu', batch_size=1))
            self.assertEqual(report['totals']['review_chunks'], 1)
            reasons = {i['reason'] for i in engine.read_rows(Path(temp) / 'alignment_predictions.jsonl')[0]['issues']}
            self.assertIn('oov', reasons)
            self.assertIn('transcript_coverage_mismatch', reasons)

    def test_transcript_coverage_and_unknown_labels(self):
        self.assertEqual(content_issues([dict(text='你'), dict(text='好')], '你好！'), [])
        for label in ('<unk>', 'spn', '[UNK]'):
            reasons = {i['reason'] for i in content_issues([dict(text=label)], '你好')}
            self.assertIn('oov', reasons)
        self.assertTrue(content_issues([dict(text='你')], '你好'))
        self.assertTrue(content_issues([dict(text='你你好')], '你好'))

    def test_dictionary_words_cover_missing_single_characters(self):
        with tempfile.TemporaryDirectory() as temp:
            dictionary = Path(temp) / 'zh.dict'
            dictionary.write_text('苹果\tp i ng g u o\n你\tn i\n好\th ao\n', encoding='utf-8')
            text = tokenize('你好苹果，A你好', dictionary)
            self.assertIn('苹果', text.split())
            self.assertFalse(content_issues([dict(text=text)], '你好苹果，A你好'))

    def test_cached_oov_keeps_source_text_and_is_anomalous(self):
        source = Path(__file__).resolve().parents[1] / 'src'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root / 'mfa/batch_results').mkdir(parents=True)
            chunks = [dict(id='bad', text='不是零点六是什么', speaker='speaker_1', start=6.33, end=9.22),
                      dict(id='ok', text='好', speaker='speaker_2', start=0., end=1.)]
            speech = dict(speech_id='regression', route='mfa', speaker_count=2,
                          speakers={'speaker_1': ['bad'], 'speaker_2': ['ok']}, chunks=chunks)
            archive = root / 'speech.json'; archive.write_text(json.dumps([speech]))
            with gzip.open(root / 'mfa/batch_results/b0000000.jsonl.gz', 'wt') as handle:
                for cid, text, lo, hi in [('bad', '<unk>', 6.65, 6.82), ('ok', '好', .2, .5)]:
                    handle.write(json.dumps(dict(id=cid, words=[dict(text=text, start=lo, end=hi)], issues=[])) + '\n')
            subprocess.run([sys.executable, str(source / 'reconcile_mfa.py'), '--speech-archive', str(archive),
                            '--mfa-output', str(root / 'mfa'), '--output', str(root / 'reconciled')],
                           check=True, stdout=subprocess.DEVNULL)
            bad, ok = json.loads(archive.read_text())[0]['chunks']
            self.assertEqual(bad['text'], chunks[0]['text'])
            self.assertEqual(bad['alignment_status'], 'needs_review')
            self.assertEqual(bad['words'], [])
            self.assertEqual(ok['alignment_status'], 'aligned')
            subprocess.run([sys.executable, str(source / 'anomaly_filter.py'), '--speech-archive', str(archive),
                            '--output-data', str(root / 'clean'), '--output-anomalies', str(root / 'anomalies')],
                           check=True, stdout=subprocess.DEVNULL)
            summary = json.loads((root / 'anomalies/anomaly_summary.json').read_text())
            self.assertEqual(summary['anomalous_speeches'], 1)
