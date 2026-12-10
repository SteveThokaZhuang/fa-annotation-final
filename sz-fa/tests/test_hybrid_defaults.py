"""Original entry points must use the shared hybrid policy by default."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'pipeline'))
sys.path.insert(0,str(ROOT/'sz-fa/src'))


def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class DefaultEntryTests(unittest.TestCase):
    def test_both_original_clis_dispatch_to_hybrid_without_policy_flag(self):
        scripts=[ROOT/'sz-fa/src/qwen3-fa+mfa/process.py',ROOT/'models/qwen3-fa-mfa/source/qwen3-fa+mfa/process.py']
        for script in scripts:
            code="""import sys,runpy
sys.path.insert(0,sys.argv[1])
import hybrid_bridge
hybrid_bridge.cli_run=lambda args: print('HYBRID_DEFAULT:'+args.fa_policy)
script=sys.argv[2]
sys.argv=[script,'--input','unused.jsonl','--output','unused-output']
runpy.run_path(script,run_name='__main__')
"""
            result=subprocess.run([sys.executable,'-c',code,str(ROOT/'sz-fa/src'),str(script)],text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('HYBRID_DEFAULT:hybrid',result.stdout)

    def test_v3_adapter_calls_shared_engine_and_preserves_errors(self):
        adapter=load(ROOT/'models/qwen3-fa-mfa/final_script/adapter.py','test_default_adapter')
        job=dict(checkpoint='unused',device=None,settings=dict(language='English'))
        items=[dict(id='a',text='hello',chunk=dict(id='a',path='/unused.wav',recording_id='r',channel=0,start=10.,end=11.)),
               dict(id='b',text='hello 世界',chunk=dict(id='b',path='/unused.wav',recording_id='r',channel=0,start=12.,end=13.))]
        seen=[]
        def fake(rows,out,**kwargs):
            seen.extend(rows)
            return [dict(rows[0],words=[dict(text='hello',start=10.1,end=10.9)],backend='mfa',issues=[]),
                    dict(rows[1],words=[],backend='mfa-subchunks',issues=[],error='missing language resources')]
        with patch.object(adapter,'run_rows',side_effect=fake):
            obj=adapter.Adapter(job);result=obj.process_batch(items)
        self.assertEqual([r['id'] for r in seen],['a','b'])
        self.assertEqual(result[0]['fa_method'],'mfa_first_chunk_qwen')
        self.assertEqual(result[0]['words'][0]['start'],10.1)
        self.assertEqual(result[1]['_item_error'],'missing language resources')

    def test_chinese_and_asian_adapters_inherit_new_default(self):
        for filename,language in [('chinese_adapter.py','Chinese'),('multilingual_adapter.py','Japanese')]:
            module=load(ROOT/'models/qwen3-fa-mfa/final_script'/filename,'test_'+filename[:-3])
            obj=module.Adapter(dict(checkpoint='unused',device=None,settings=dict(language=language)))
            self.assertEqual(obj.metrics['fa_method'],'mfa_first_chunk_qwen')

    def test_v3_keeps_japanese_hint_for_kanji_only_chunks(self):
        from hybrid_policy import chunk_languages
        module=load(ROOT/'models/qwen3-fa-mfa/final_script/adapter.py','test_hint_adapter')
        item=dict(id='ja',text='世界',chunk=dict(id='ja',path='/unused.wav',recording_id='r',channel=0,start=0.,end=1.))
        def fake(rows,out,**kwargs):
            self.assertEqual(chunk_languages(rows[0]),['ja'])
            return [dict(rows[0],words=[dict(text='世界',start=0.,end=1.)],backend='mfa',issues=[],languages=['ja'])]
        with patch.object(module,'run_rows',side_effect=fake):
            value=module.Adapter(dict(checkpoint='unused',device=None,settings=dict(language='Japanese'))).process(item)
        self.assertEqual(value['language'],'ja')

    def test_recording_export_marks_infeasible_cross_batch_contact(self):
        from audio_pipeline.hybrid_finalization import reconcile
        values=[dict(text='x',fa_method='mfa_first_chunk_qwen',fa_backend='mfa',words=[dict(text='x',start=.1,end=.2)],chunk=dict(id='a',recording_id='r',channel=0,start=0.,end=.2)),
                dict(text='y',fa_method='mfa_first_chunk_qwen',fa_backend='qwen-fa',words=[dict(text='y',start=.15,end=.3)],chunk=dict(id='b',recording_id='r',channel=0,start=.15,end=.3))]
        result,report=reconcile(values)
        self.assertIn('compression infeasible',result[0]['fa_error'])
        self.assertGreater(report['failed_chunks'],0)
        self.assertEqual(result[0]['words'],values[0]['words'])

    def test_recording_export_repairs_contacts_across_batches(self):
        from audio_pipeline.finalization import export_recordings
        def item(uid,lo,hi,backend,words):
            return dict(text='x',fa_method='mfa_first_chunk_qwen',fa_backend=backend,words=words,
                fa_original_words=copy.deepcopy(words),chunk=dict(id=uid,recording_id='r',channel=0,start=lo,end=hi,start_sample=int(lo*16000)))
        values=[item('a',0.,.2,'mfa',[dict(text='x',start=0.,end=.1),dict(text='y',start=.1,end=.2)]),
                item('b',.185,.3,'qwen-fa',[dict(text='z',start=.185,end=.3)])]
        before=copy.deepcopy(values)
        with tempfile.TemporaryDirectory() as temp:
            export_recordings({'r_c0':values},Path(temp),lambda **kwargs:None)
            output=json.loads((Path(temp)/'r_c0.json').read_text())
        self.assertEqual(values,before)
        self.assertAlmostEqual(output['chunks'][0]['words'][0]['end'],.095)
        self.assertAlmostEqual(output['chunks'][0]['words'][1]['start'],.095)
        self.assertEqual(output['chunks'][1]['words'],before[1]['words'])
        self.assertEqual(output['alignment_status'],'aligned')

    def test_native_stage_wrapper_cannot_bypass_hybrid_adapter(self):
        from audio_pipeline.stage_pipelines import enabled
        job=dict(model='align',module=str(ROOT/'models/qwen3-fa-mfa/final_script/adapter.py'),allocation=dict(optimization=dict(stage_pipelines=dict(align=dict(enabled=True)))))
        self.assertFalse(enabled(job))
        job['module']=str(ROOT/'models/qwen3-fa-mfa/final_script/legacy_adapter.py')
        self.assertTrue(enabled(job))

    def test_physical_crop_origin_survives_language_fallback(self):
        import soundfile as sf
        from hybrid_bridge import audio_row
        from hybrid_policy import language_subchunks
        from run_hybrid_fa import crop
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);audio=root/'clip.wav';sf.write(audio,[.01]*16000,16000)
            for bounds in [(None,None),(0,16000)]:
                row=audio_row(dict(id='a',audio=str(audio),text='hello 世界',channel=1,chunk_start=100.,chunk_end=101.,duration=1.,audio_start_sample=bounds[0],audio_end_sample=bounds[1]))
                self.assertEqual(row['audio_time_origin'],100.)
                self.assertEqual(row['audio_channel'],0)
                parts=language_subchunks(row,[dict(text='hello',start=100.,end=100.4),dict(text='世界',start=100.6,end=101.)])
                result=crop(parts[1],root/'out.wav')
                self.assertAlmostEqual(sf.info(result['audio']).duration,.5)


if __name__=='__main__':unittest.main()
