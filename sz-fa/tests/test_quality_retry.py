"""Bad monolingual MFA must get a real Qwen retry on a GPU allocation."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


class QualityRetryTests(unittest.TestCase):
    def test_monolingual_oov_and_coarse_units_retry_qwen(self):
        import run_hybrid_fa as engine
        for text, label in [('你好', '<unk>'), ('这是一个测试文本', '这是一个测试文本')]:
            row = dict(id='fixture', text=text, language='zh', chunk_start=0.,
                       chunk_end=2., duration=2., audio='unused', channel=0)
            baseline = dict(row, words=[dict(text=label, start=.1, end=1.8)])
            class FakeQwen:
                def __init__(self, *args, **kwargs): pass
                def batch(self, rows, strict=False):
                    words = [dict(text=c, start=.1+i*.15, end=.25+i*.15) for i,c in enumerate(text)]
                    return [((words, 'Chinese'), r) for r in rows]
            with tempfile.TemporaryDirectory() as tmp:
                args = SimpleNamespace(device='cuda:0', checkpoint='fake', batch_size=2)
                with patch.object(engine, 'align_mfa', return_value={'fixture': baseline}), \
                     patch.object(engine, 'QwenAligner', FakeQwen), \
                     patch.object(engine, 'crop', side_effect=lambda r,p: dict(r, audio=str(p))), \
                     redirect_stdout(io.StringIO()):
                    report = engine.run([row], Path(tmp), args)
                result = engine.read_rows(Path(tmp) / 'alignment_predictions.jsonl')[0]
                self.assertEqual(report['invalid_mfa_qwen_retry_chunks'], 1)
                self.assertEqual(report['totals']['review_chunks'], 0)
                self.assertEqual(result['backend'], 'qwen-fa')
                self.assertEqual(''.join(w['text'] for w in result['words']), text)
