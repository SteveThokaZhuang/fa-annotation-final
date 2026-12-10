import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from hybrid_policy import fit_words, language_subchunks, stitch_chunks, chunk_languages


def word(a, b, text='x'):
    return dict(text=text, start=a, end=b)


class CompressionTests(unittest.TestCase):
    def test_requested_two_word_propagation(self):
        original = [word(0,.1), word(.1,.2)]
        before = copy.deepcopy(original)
        output, _ = fit_words(original, 0, .185)
        self.assertEqual(original, before)
        for w, expected in zip(output, [(0,.095),(.095,.185)]):
            self.assertAlmostEqual(w['start'], expected[0]); self.assertAlmostEqual(w['end'], expected[1])

    def test_cannot_distribute_contact_budget_across_many_words(self):
        with self.assertRaises(ValueError):
            fit_words([word(-i*.1,(-i+1)*.1) for i in range(20,0,-1)]+[word(0,.1),word(.1,.2)], -2,.15)

    def test_right_symmetric(self):
        output,_ = fit_words([word(0,.1),word(.1,.2)], .015, .2)
        self.assertAlmostEqual(output[0]['end'], .105)
        self.assertAlmostEqual(output[1]['start'], .105)

    def test_gap_stops_propagation(self):
        original = [word(0,.08),word(.1,.2)]
        output,_ = fit_words(original, 0,.185)
        self.assertEqual(output[0], original[0])

    def test_chunk_bound_stricter_than_contact(self):
        output,_=fit_words([word(.1,.202)],0,.205,[(0,.2)])
        self.assertAlmostEqual(output[0]['end'],.2)

    def test_atomic_failure(self):
        original=[word(0,.1),word(.1,.2)]
        before=copy.deepcopy(original)
        with self.assertRaises(ValueError): fit_words(original,.02,.18)
        self.assertEqual(original,before)

    def test_zero_and_nonfinite_rejected(self):
        for w in [word(.1,.1),word(float('nan'),.2),word(.2,.1)]:
            with self.assertRaises(ValueError): fit_words([w],0,1)

    def test_unbounded_number_of_neighbours(self):
        original=[word(i*.001,(i+1)*.001) for i in range(100)]
        output,_=fit_words(original,0,.095)
        self.assertGreater(sum(a!=b for a,b in zip(original,output)),40)
        for old,new in zip(original,output):
            self.assertLessEqual(abs(old['start']-new['start']),.02000001)
            self.assertGreaterEqual(new['end']-new['start'], .9*(old['end']-old['start'])-1e-8)

    def test_inserted_qwen_fixed_and_track_isolation(self):
        rows=[dict(id='a',audio='x',recording_id='r',channel=0,chunk_start=0.,chunk_end=.2,
                   words=[word(0,.1),word(.1,.2)],backend='mfa'),
              dict(id='b',audio='x',recording_id='r',channel=0,chunk_start=.185,chunk_end=.3,
                   words=[word(.185,.3)],backend='qwen-fa'),
              dict(id='c',audio='x',recording_id='r',channel=1,chunk_start=0.,chunk_end=.3,
                   words=[word(0,.3)],backend='mfa')]
        fixed=copy.deepcopy(rows[1]);other=copy.deepcopy(rows[2]);stitch_chunks(rows)
        self.assertEqual(rows[1],fixed);self.assertEqual(rows[2],other)
        self.assertAlmostEqual(rows[0]['words'][0]['end'],.095)

    def test_cumulative_budget_uses_raw_original(self):
        rows=[dict(id='a',audio='x',chunk_start=0.,chunk_end=.19,words=[word(.0,.19)],
                   original_words=[word(0,.205)],backend='mfa'),
              dict(id='b',audio='x',chunk_start=.18,chunk_end=.3,words=[word(.18,.3)],backend='qwen-fa')]
        stitch_chunks(rows)
        self.assertIn('error',rows[0])


class LanguageTests(unittest.TestCase):
    def test_all_29_recorded_anchor_failures_produce_positive_language_crops(self):
        import json
        cases=json.loads((Path(__file__).parent/'fixtures/collapsed_qwen_anchors.json').read_text())
        self.assertEqual(len(cases),29)
        for case in cases:
            with self.subTest(chunk_id=case['row']['id']):
                parts=language_subchunks(case['row'],case['words'])
                self.assertTrue(all(p['estimated_audio_partition'] for p in parts))
                self.assertTrue(all(p['chunk_start']<p['chunk_end'] for p in parts))
                self.assertEqual(parts[0]['chunk_start'],case['row']['chunk_start'])
                self.assertEqual(parts[-1]['chunk_end'],case['row']['chunk_end'])
                self.assertEqual(' '.join(p['text'] for p in parts),' '.join(w['text'] for w in case['words']))

    def test_chunk_language_separation(self):
        self.assertEqual(chunk_languages(dict(text='hello')),['en'])
        self.assertEqual(chunk_languages(dict(text='你好')),['zh'])
        self.assertEqual(chunk_languages(dict(text='hello 你好')),['en','zh'])

    def test_zero_word_preserved_in_language_subchunk(self):
        row=dict(id='a',text='hello 你好 bye',chunk_start=1.,chunk_end=2.)
        out=language_subchunks(row,[word(1.,1.2,'hello'),word(1.3,1.3,'你'),word(1.3,1.5,'好'),word(1.6,1.9,'bye')])
        self.assertEqual([r['language'] for r in out],['en','zh','en'])
        self.assertEqual(out[1]['text'],'你 好')
        self.assertEqual(out[0]['chunk_start'],1.)
        self.assertEqual(out[-1]['chunk_end'],2.)
        self.assertTrue(all(a['chunk_end']==b['chunk_start'] for a,b in zip(out,out[1:])))

    def test_japanese_kanji_and_latin_separation(self):
        row=dict(id='a',text='こんにちは 世界 hello',chunk_start=0.,chunk_end=1.)
        out=language_subchunks(row,[word(0,.3,'こんにちは'),word(.3,.6,'世界'),word(.7,1.,'hello')])
        self.assertEqual([r['language'] for r in out],['ja','en'])

    def test_collapsed_language_anchors_still_reach_mfa(self):
        row=dict(id='a',text='kind 个 time',chunk_start=10.,chunk_end=11.)
        words=[word(10.,10.8,'kind'),word(10.8,10.8,'个'),word(10.8,10.8,'time')]
        before=copy.deepcopy(words)
        parts=language_subchunks(row,words)
        self.assertEqual([p['language'] for p in parts],['en','zh','en'])
        self.assertEqual([p['text'] for p in parts],['kind','个','time'])
        self.assertTrue(all(p['estimated_audio_partition'] for p in parts))
        self.assertTrue(all(p['chunk_start']<p['chunk_end'] for p in parts))
        self.assertEqual(parts[0]['chunk_start'],10.)
        self.assertEqual(parts[-1]['chunk_end'],11.)
        self.assertEqual(words,before)

    def test_all_zero_or_reversed_anchors_partition_audio_without_word_times(self):
        row=dict(id='a',text='hello 你好 bye',chunk_start=0.,chunk_end=2.)
        for anchors in [[word(0,0,'hello'),word(0,0,'你好'),word(0,0,'bye')],
                        [word(1,1.8,'hello'),word(.2,.3,'你好'),word(.1,.2,'bye')],
                        [word(0,float('nan'),'hello'),word(0,0,'你好'),word(0,0,'bye')]]:
            parts=language_subchunks(row,anchors)
            self.assertTrue(all(p['estimated_audio_partition'] for p in parts))
            self.assertTrue(all(p['chunk_start']<p['chunk_end'] for p in parts))
            self.assertTrue(all(a['chunk_end']==b['chunk_start'] for a,b in zip(parts,parts[1:])))
            self.assertTrue(all('words' not in p for p in parts))



class SpeechRoutingTests(unittest.TestCase):
    def test_mixed_speech_mfa_baseline_and_chunk_routing(self):
        import json
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);recordings=root/'recordings';recordings.mkdir()
            def item(cid, text, lo):
                return dict(id=cid,text=text,chunk=dict(id=cid,start=lo,end=lo+1,audio_path='/unused.wav',recording_id='r'))
            (recordings/'r.json').write_text(json.dumps(dict(chunks=[item('en','hello',0),item('zh','你好',1),item('mixed','hello 你好',2)])))
            (root/'mapping.json').write_text(json.dumps([dict(conversation_id='s',rover_speaker_1='r.json')]))
            (root/'backchannels.json').write_text('{}')
            subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'src/process_speeches.py'),
                            '--recordings',str(recordings),'--mapping',str(root/'mapping.json'),
                            '--english-backchannel-map',str(root/'backchannels.json'),'--output',str(root/'out')],
                           check=True,stdout=subprocess.DEVNULL)
            speech=json.loads((root/'out/speech_archive.json').read_text())[0]
            self.assertEqual(speech['route'],'mfa')
            self.assertEqual([r['route'] for r in speech['chunks']],['mfa','mfa','qwen-fa'])
            baseline=json.loads(next((root/'out/route_inputs/mfa_recordings').glob('*.json')).read_text())
            self.assertEqual(len(baseline['chunks']),3)

class ReconciliationTests(unittest.TestCase):
    def test_hybrid_recording_timestamps_and_recovered_mixed_chunk_stay_clean(self):
        import gzip
        import json
        import subprocess
        import tempfile
        source=Path(__file__).resolve().parents[1]/'src'
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);mfa=root/'mfa';(mfa/'batch_results').mkdir(parents=True)
            speech=dict(speech_id='s',route='mfa',speaker_count=2,speakers={'speaker_1':['a'],'speaker_2':['b']},chunks=[
                dict(id='a',text='hello 世界',start=10.,end=11.,languages=['en','zh'],speaker='speaker_1'),
                dict(id='b',text='bye',start=20.,end=21.,languages=['en'],speaker='speaker_2')])
            archive=root/'speech_archive.json';archive.write_text(json.dumps([speech]))
            with gzip.open(mfa/'batch_results/b0000000.jsonl.gz','wt') as handle:
                for cid,backend,lo in [('a','mfa-subchunks',10.),('b','mfa',20.)]:
                    handle.write(json.dumps(dict(id=cid,backend=backend,words=[dict(word(lo+.1,lo+.8), text='hello 世界' if cid == 'a' else 'bye')],issues=[]))+'\n')
            subprocess.run([sys.executable,str(source/'reconcile_mfa.py'),'--speech-archive',str(archive),
                            '--mfa-output',str(mfa),'--output',str(root/'reconciled')],check=True,stdout=subprocess.DEVNULL)
            retained=json.loads(archive.read_text())[0]
            self.assertEqual(retained['chunks'][0]['words'][0]['start'],10.1)
            self.assertEqual(retained['chunks'][0]['fa_backend'],'mfa-subchunks')
            subprocess.run([sys.executable,str(source/'anomaly_filter.py'),'--speech-archive',str(archive),
                            '--output-data',str(root/'clean'),'--output-anomalies',str(root/'anomalies')],
                           check=True,stdout=subprocess.DEVNULL)
            summary=json.loads((root/'anomalies/anomaly_summary.json').read_text())
            self.assertEqual(summary['clean_speeches'],1)
            self.assertEqual(summary['anomalous_speeches'],0)

class BenchmarkAuditTests(unittest.TestCase):
    def test_audit_detects_budget_and_duration_violation(self):
        import json
        import tempfile
        from benchmark_hybrid_fa import audit
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            row=dict(id='a',audio='x',text='hello',duration=1.,chunk_start=0.,chunk_end=1.,languages=['en'],
                     backend='mfa',words=[word(.021,.1)],original_words=[word(0.,.1)],issues=[])
            (root/'input_manifest.jsonl').write_text(json.dumps(row)+'\n')
            (root/'alignment_predictions.jsonl').write_text(json.dumps(row)+'\n')
            (root/'raw_qwen_predictions.jsonl').write_text('')
            (root/'summary.json').write_text(json.dumps(dict(elapsed_seconds=1.,fallback_chunks=0,fallback_subchunks=0,
                baseline_failed_chunks=0,timings_seconds=dict(baseline_mfa_seconds=1.,qwen_seconds=0.,fallback_mfa_seconds=0.))))
            report=audit(root)
            self.assertEqual(report['status'],'validation_failed')
            self.assertEqual(report['validation_violations'],1)
            self.assertIn('compression_constraint_violation',(root/'validation_failures.jsonl').read_text())

if __name__ == '__main__': unittest.main()
