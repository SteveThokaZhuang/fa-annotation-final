"""Integration checks with deterministic model substitutes (Qwen Python env)."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
HAS_AUDIO = importlib.util.find_spec('soxr') is not None and importlib.util.find_spec('soundfile') is not None


@unittest.skipUnless(HAS_AUDIO, 'run in the Qwen Python environment for backend integration')
class HybridRunnerTests(unittest.TestCase):
    def test_collapsed_qwen_anchors_call_language_specific_mfa(self):
        import run_hybrid_fa as engine
        row=dict(id='mixed',text='kind 个 time',chunk_start=10.,chunk_end=11.,duration=1.,audio='a',channel=0,recording_id='r')
        calls=[]
        def fake_mfa(rows,output,args):
            calls.append(copy.deepcopy(rows))
            return {r['id']:dict(r,words=[dict(text=r['text'],start=r['chunk_start'],end=r['chunk_end'],source='mfa')]) for r in rows}
        class FakeQwen:
            def __init__(self,*a,**k):pass
            def batch(self,rows,strict=False):
                return [(([dict(text='kind',start=0.,end=.8),dict(text='个',start=.8,end=.8),dict(text='time',start=.8,end=.8)],'auto'),r) for r in rows]
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary);args=SimpleNamespace(checkpoint='fake',device='cpu',batch_size=2)
            with patch.object(engine,'align_mfa',side_effect=fake_mfa),patch.object(engine,'QwenAligner',FakeQwen),patch.object(engine,'crop',side_effect=lambda r,p:dict(r,audio=str(p))),redirect_stdout(io.StringIO()):
                report=engine.run([row],output,args)
            result=engine.read_rows(output/'alignment_predictions.jsonl')[0]
            self.assertEqual([r['mfa_language'] for r in calls[1]],['en','zh','en'])
            self.assertEqual(result['backend'],'mfa-subchunks')
            self.assertTrue(result['estimated_audio_partition'])
            self.assertEqual(report['totals']['failed_chunks'],0)
            self.assertTrue(all(w['source']=='mfa' for w in result['words']))

    def test_qwen_only_on_mixed_chunk_zero_falls_back_and_replaces_baseline(self):
        import run_hybrid_fa as engine
        rows=[dict(id='en',text='hello',original_text='嗯',chunk_start=0.,chunk_end=1.,duration=1.,audio='a',channel=0,recording_id='r'),
              dict(id='zh',text='你好',chunk_start=1.,chunk_end=2.,duration=1.,audio='a',channel=0,recording_id='r'),
              dict(id='mixed',text='hello 你好 bye',chunk_start=10.,chunk_end=11.,duration=1.,audio='a',channel=0,recording_id='r')]
        calls=[]; qwen_calls=[]
        def fake_mfa(values, output, args):
            calls.append(copy.deepcopy(values))
            return {r['id']: dict(r,text=r.get('original_text',r['text']),words=[dict(text=r['text'],start=r['chunk_start']+.01,end=r['chunk_end']-.01,source='mfa')]) for r in values}
        class FakeQwen:
            def __init__(self,*args,**kwargs): pass
            def batch(self,values,strict=False):
                qwen_calls.extend(copy.deepcopy(values))
                return [(([dict(text='hello',start=0.,end=.2),dict(text='你',start=.3,end=.3),
                           dict(text='好',start=.3,end=.5),dict(text='bye',start=.6,end=.9)],'auto'),r) for r in values]
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)
            args=SimpleNamespace(checkpoint='fake',device='cpu',batch_size=2)
            with patch.object(engine,'align_mfa',side_effect=fake_mfa), patch.object(engine,'QwenAligner',FakeQwen), \
                 patch.object(engine,'crop',side_effect=lambda r,p:dict(r,audio=str(p),chunk_start=0.,chunk_end=r['duration'])), redirect_stdout(io.StringIO()):
                report=engine.run(copy.deepcopy(rows),output,args)
            final=engine.read_rows(output/'alignment_predictions.jsonl')
            self.assertEqual(len(calls[0]),3)
            self.assertEqual([r['id'] for r in qwen_calls],['mixed'])
            self.assertEqual([r['mfa_language'] for r in calls[1]],['en','zh','en'])
            self.assertEqual([r['backend'] for r in final],['mfa','mfa','mfa-subchunks'])
            self.assertEqual(report['totals']['zero_duration_words'],0)
            self.assertEqual(report['raw_qwen_zero_duration_words'],1)
            self.assertEqual(report['totals']['failed_chunks'],0)
            self.assertEqual(report['totals']['review_chunks'],0)
            self.assertTrue(all(10. <= w['start'] < w['end'] <= 11. for w in final[-1]['words']))
            self.assertEqual(final[-1]['text'],rows[-1]['text'])
            self.assertEqual(final[0]['text'],rows[0]['text'])
            self.assertEqual([r['language'] for r in final[-1]['language_subchunks']],['en','zh','en'])

    def test_cpu_batches_run_independently_and_resume_from_cache(self):
        import threading
        import run_hybrid_fa as engine
        barrier=threading.Barrier(2)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);model=root/'models/mfa-english';(model/'dictionary').mkdir(parents=True)
            (model/'dictionary/english_us_arpa.dict').write_text('dummy')
            (model/'english_us_arpa.zip').write_text('dummy')
            args=SimpleNamespace(model_root=root/'models',mfa_jobs=1,mfa_batch_size=1,mfa_batch_workers=2,
                                 mfa_python='unused',mfa_timeout=1)
            rows=[dict(id=str(i),text='hello',chunk_start=float(i),chunk_end=float(i+1),duration=1.) for i in range(2)]
            def fake_batch(batch,start,output,*args,**kwargs):
                barrier.wait(timeout=5)
                engine.write_rows(output/'batch_results/b0000000.jsonl.gz',[
                    dict(r,words=[dict(text='hello',start=r['chunk_start'],end=r['chunk_end'])]) for r in batch])
            with patch.object(engine,'run_batch',side_effect=fake_batch) as backend, redirect_stdout(io.StringIO()):
                first=engine.align_mfa(copy.deepcopy(rows),root/'out',args)
                second=engine.align_mfa(copy.deepcopy(rows),root/'out',args)
            self.assertEqual(backend.call_count,2)
            self.assertEqual(first,second)
            self.assertEqual(set(first),{'0','1'})
            args.mfa_python='different-runtime'
            with self.assertRaisesRegex(ValueError,'resume input/config changed'):
                engine.align_mfa(copy.deepcopy(rows),root/'out',args)

    def test_custom_language_resources_require_matching_supplied_files(self):
        import run_hybrid_fa as engine
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);dictionary=root/'hindi.dict';acoustic=root/'hindi.zip'
            dictionary.write_text('dummy');acoustic.write_text('dummy')
            override={'hi':dict(dictionary=str(dictionary),acoustic_model=str(acoustic))}
            selected=engine.resources('hi',root,override)
            self.assertEqual(selected[:2],(dictionary,acoustic))
            acoustic.unlink()
            with self.assertRaisesRegex(ValueError,'missing MFA resource'):
                engine.resources('hi',root,override)
            with self.assertRaisesRegex(ValueError,'unsupported MFA language'):
                engine.resources('hi',root)
