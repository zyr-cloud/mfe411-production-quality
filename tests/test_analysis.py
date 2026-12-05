"""Checks of metric semantics and the leakage guard on synthetic inputs only."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run_analysis import scores, bootstrap

class AnalysisChecks(unittest.TestCase):
    def test_known_confusion_and_metrics(self):
        r=scores(np.array([0,0,1,1]),np.array([.1,.6,.4,.9]))
        self.assertEqual(r['confusion'],[[1,1],[1,1]])
        self.assertEqual(r['recall'],.5)
        self.assertEqual(r['precision'],.5)

    def test_duplicate_groups_cannot_cross(self):
        x=pd.DataFrame({'a':np.repeat(np.arange(40),2)})
        y=np.repeat(np.arange(40)%2,2)
        g=pd.factorize(pd.MultiIndex.from_frame(x))[0]
        for train,test in StratifiedGroupKFold(5,shuffle=True,random_state=411).split(x,y,g):
            self.assertFalse(set(x.iloc[train].a)&set(x.iloc[test].a))

    def test_paired_bootstrap_identical_predictions(self):
        y=np.array([0,1,0,1]); p=np.array([.1,.8,.2,.7])
        r=bootstrap(y,p,np.arange(4),p,repeats=30)
        self.assertEqual(r['ap_difference_vs_logistic'],[0.0,0.0])

if __name__=='__main__': unittest.main()
