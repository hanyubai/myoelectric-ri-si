import copy,importlib,pkgutil,tempfile,unittest
from pathlib import Path
from src.interfaces import PACKAGE,read_csv,validate_risk,load_config
from src.pipeline import require_full_group

class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.row=copy.deepcopy(read_csv(PACKAGE/'data/risk_inputs.csv')[0])

    def test_reject_percent_in_fraction_column(self):
        self.row['lda_error']='26.5'
        with self.assertRaises(ValueError):validate_risk([self.row])

    def test_reject_duplicate_condition(self):
        other=copy.deepcopy(self.row);other['rho']=format(float(self.row['rho']),'.3f')
        with self.assertRaises(ValueError):validate_risk([self.row,other])

    def test_reject_missing_and_nonfinite(self):
        for value in ['', 'nan', 'inf']:
            row=dict(self.row,si_value=value)
            with self.assertRaises(ValueError):validate_risk([row])

    def test_reject_unibo_two_seconds(self):
        with self.assertRaises(ValueError):validate_risk([dict(self.row,dataset='UniBo',budget_seconds='2')])

    def test_complete_design_coverage(self):
        rr=[r for r in read_csv(PACKAGE/'data/risk_inputs.csv') if r['dataset']=='DB6' and r['variant']=='TC' and float(r['rho'])==.1 and float(r['budget_seconds'])==1]
        self.assertEqual(len(rr),180)
        require_full_group(rr)
        rr[0]=dict(rr[0],target_session='S1_D99_T1')
        with self.assertRaises(ValueError):require_full_group(rr)

    def test_matched_count_must_equal_budget(self):
        row=read_csv(PACKAGE/'data/matched_risk_inputs.csv')[0]
        row['source_cov_windows_per_class']='17'
        with self.assertRaises(ValueError):validate_risk([row],matched=True)

    def test_config_relative_to_config_file(self):
        cfg=load_config()
        self.assertEqual(cfg['data_dir'],PACKAGE/'data')
        self.assertTrue(all(v is None for v in cfg['raw_data'].values()))

    def test_imports_do_not_generate_results(self):
        import src
        with tempfile.TemporaryDirectory() as d:
            before=set(PACKAGE.rglob('*.png'))
            for mod in pkgutil.walk_packages(src.__path__,'src.'):
                importlib.import_module(mod.name)
            self.assertEqual(before,set(PACKAGE.rglob('*.png')))

if __name__=='__main__':unittest.main()
