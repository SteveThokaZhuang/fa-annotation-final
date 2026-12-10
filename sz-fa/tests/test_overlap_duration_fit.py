import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from overlap_duration_fit import fit_intervals,remap_words
class Tests(unittest.TestCase):
 def test_prior_compression_counts_toward_same_total_budget(self):
  r=fit_intervals([dict(id='a',start=0.,end=.96,reference_duration=1.),dict(id='b',start=.89,end=2.)],{'a'})
  self.assertFalse(r['feasible'])
 def test_balanced(self):
  r=fit_intervals([dict(id='a',start=0.,end=1.),dict(id='b',start=.9,end=1.9)],{'a','b'})
  self.assertTrue(r['feasible']);self.assertAlmostEqual(r['max_fraction'],.05,places=7)
  self.assertAlmostEqual(r['bounds']['a'][1],r['bounds']['b'][0],places=7)
 def test_fixed_neighbor(self):
  r=fit_intervals([dict(id='a',start=0.,end=1.),dict(id='b',start=.9,end=2.)],{'a'})
  self.assertTrue(r['feasible']);self.assertEqual(r['bounds']['b'],[.9,2.]);self.assertAlmostEqual(r['max_fraction'],.10)
 def test_impossible(self):
  r=fit_intervals([dict(id='a',start=0.,end=1.),dict(id='b',start=.7,end=1.7)],{'a','b'})
  self.assertFalse(r['feasible'])
 def test_shared_total_budget_across_both_neighbors(self):
  r=fit_intervals([dict(id='a',start=0.,end=1.),dict(id='b',start=.94,end=1.94),dict(id='c',start=1.88,end=2.88)],{'b'})
  self.assertFalse(r['feasible'])
 def test_words_uniform_and_positive(self):
  w=[dict(text='你',start=0.,end=.4),dict(text='好',start=.5,end=1.)]
  x=remap_words(w,.05,.95);self.assertEqual([r['text'] for r in x],['你','好']);self.assertAlmostEqual(x[0]['end'],.41);self.assertGreater(x[1]['end'],x[1]['start'])
 def test_unrelated_overlap_is_unchanged(self):
  intervals=[dict(id='a',start=0.,end=1.),dict(id='b',start=.7,end=1.7),dict(id='c',start=2.,end=3.)]
  r=fit_intervals(intervals,{'c'});self.assertTrue(r['feasible']);self.assertEqual(r['bounds']['a'],[0.,1.])
if __name__=='__main__':unittest.main()
