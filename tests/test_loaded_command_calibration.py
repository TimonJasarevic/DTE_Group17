import tempfile
import unittest
from pathlib import Path
import pandas as pd
from src.calibrate_loaded_command import collect_loaded_command_dwells, report_threshold

class TestLoadedCommandCalibration(unittest.TestCase):
    def test_completed_and_censored_and_chunks(self):
        rows = []
        t = pd.Timestamp('2022-01-05 00:00:00')
        # complete 3-second run, censored 2-second run (warning), complete 2-second run
        codes = [0,1,1,1,0,1,1,-1,0,1,1,0]
        for i, v in enumerate(codes):
            rows.append(dict(timestamp=t+pd.Timedelta(seconds=i), DV_eletric=max(0,v),
                             COMP=1-max(0,v), Motor_current=5.8, LPS=int(v==-1), Oil_level=0, TP3=9.0))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'data.csv'
            pd.DataFrame(rows).to_csv(p, index=False)
            a,q = collect_loaded_command_dwells(p, 3)
            b,_ = collect_loaded_command_dwells(p, 100)
            self.assertEqual(a,b)
            self.assertEqual(a['baseline'], [3,2])
            self.assertGreaterEqual(q['baseline']['censored_dwells'], 1)

    def test_time_gap_and_insufficient(self):
        rows = []
        t = pd.Timestamp('2022-01-05')
        for sec,v in [(0,0),(1,1),(2,1),(5,1),(6,0)]:
            rows.append(dict(timestamp=t+pd.Timedelta(seconds=sec),DV_eletric=v,COMP=1-v,
                             Motor_current=5.8,LPS=0,Oil_level=0,TP3=9.0))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.csv'
            pd.DataFrame(rows).to_csv(p,index=False)
            a,q=collect_loaded_command_dwells(p,2)
            self.assertEqual(a['baseline'],[])
            self.assertGreater(q['baseline']['time_gaps'],0)
            r=report_threshold(a,q)
            self.assertIsNone(r['long_command_threshold_s'])

if __name__ == '__main__': unittest.main()
