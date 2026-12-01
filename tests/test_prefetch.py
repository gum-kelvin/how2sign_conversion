import types
import unittest
from how2sign_pipeline.extraction import OrderedDecodePrefetch

class Container:
 def __enter__(self):
  self.streams=types.SimpleNamespace(video=[types.SimpleNamespace(width=100,height=100,average_rate=25)])
  return self
 def __exit__(self,*args): pass
class PrefetchTests(unittest.TestCase):
 def setUp(self):
  self.records=[{'folder':str(i),'original_info':{'START_REALIGNED':0.,'END_REALIGNED':2.}} for i in range(12)]
  self.av=types.SimpleNamespace(open=lambda path:Container())
 def test_order_and_bounded_queue(self):
  p=OrderedDecodePrefetch(self.records,lambda path,**kw:path,self.av,workers=8,budget=40_000_000)
  try:
   self.assertEqual(len(p.queue),8)
   self.assertLessEqual(p.queued_bytes,p.budget)
   self.assertEqual([p.read(str(i),0.,2.) for i in range(12)],[str(i) for i in range(12)])
  finally:p.close()
 def test_resume_with_remaining_records(self):
  rest=self.records[5:]
  p=OrderedDecodePrefetch(rest,lambda path,**kw:path,self.av,workers=8,budget=40_000_000)
  try:self.assertEqual([p.read(str(i),0.,2.) for i in range(5,12)],[str(i) for i in range(5,12)])
  finally:p.close()
 def test_reject_out_of_order(self):
  p=OrderedDecodePrefetch(self.records,lambda path,**kw:path,self.av,workers=8,budget=40_000_000)
  try:
   with self.assertRaisesRegex(ValueError,'order'):p.read('1',0.,2.)
  finally:p.close()
 def test_oversize_sample_synchronous(self):
  p=OrderedDecodePrefetch(self.records,lambda path,**kw:path,self.av,workers=8,budget=1)
  try:
   self.assertEqual(len(p.queue),0)
   self.assertEqual(p.read('0',0.,2.),'0')
  finally:p.close()
