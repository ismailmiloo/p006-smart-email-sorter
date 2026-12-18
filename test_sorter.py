import importlib.util,json,unittest
from pathlib import Path
spec=importlib.util.find_spec('sorter')
if spec:
    import sorter
else:
    sorter=None
DATA=json.loads(Path(__file__).with_name('fixture.json').read_text())

class SorterTests(unittest.TestCase):
    def test_train_holdout_multifolder_and_review_dry_plan(self):
        self.assertIsNotNone(sorter,'P006 implementation missing')
        model=sorter.train(DATA['train'])
        model=json.loads(json.dumps(model))
        metrics=sorter.evaluate(model,DATA['holdout'])
        self.assertGreaterEqual(metrics['macro_f1'],0.9)
        self.assertGreaterEqual(metrics['coverage'],0.8)
        self.assertNotIn('tomorrow',model['vocabulary'])
        for row in DATA['abstention']:
            plan=sorter.plan(model,row)
            self.assertEqual('review',plan['folder'])
            self.assertEqual('DRY_RUN_ONLY',plan['action'])
        self.assertEqual({'work','finance','social'},set(model['folders']))

    def test_split_and_malformed_inputs_are_rejected(self):
        self.assertIsNotNone(sorter)
        with self.assertRaises(ValueError): sorter.train(DATA['train']+[DATA['train'][0]])
        model=sorter.train(DATA['train'])
        with self.assertRaises(ValueError): sorter.evaluate(model,[DATA['train'][0]])
        with self.assertRaises(ValueError): sorter.plan(model,{'id':'bad','text':''})

    def test_unseen_compositions_and_unknown_safety(self):
        model=sorter.train(DATA['train'])
        for text,folder in [('deadline team agenda report','work'),('receipt bank billing payment','finance'),('birthday weekend friends family','social'),('quasar geology cactus','review'),('meeting payment birthday','review')]:
            with self.subTest(text=text): self.assertEqual(folder,sorter.plan(model,{'id':'unseen','text':text})['folder'])

if __name__=='__main__': unittest.main()
