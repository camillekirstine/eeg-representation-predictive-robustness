"""Audit participant order, label provenance, reported decisions and manuscript contrasts."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib
from sklearn.metrics import f1_score
root=Path(__file__).resolve().parents[2]
v=root/'results/validation'
assert hashlib.sha256((v/'true_labels.zip').read_bytes()).hexdigest()=='a5e21dbd7e92d2959a3579d18de0defa9ca1a85eec17931118f81dbe141c6302'
trials=pd.read_csv(v/'session_trials.csv')
assert (trials.groupby(['participant','class']).size()==72).all()
assert len(trials)==2592
train=np.load(root/'results/robustness_v2/bci_predictions.npz')
for name in ['later_classical','later_net']+[f'seed_{n}' for n in range(43,48)]:
    z=np.load(v/(name+'.npz'))
    if name.startswith('later'):
        np.testing.assert_array_equal(z['truth'],trials['class'].map(dict(left_hand=1,right_hand=2,both_feet=0,tongue=3)))
        np.testing.assert_array_equal(z['people'],trials.participant)
    else:
        np.testing.assert_array_equal(z['truth'],train['y'])
        np.testing.assert_array_equal(z['people'],train['participant'])
    a=pd.read_csv(v/(name+'.csv'))
    np.testing.assert_allclose((z['p']==z['truth']).mean(1),a.accuracy)
    np.testing.assert_allclose([f1_score(z['truth'],p,average='macro') for p in z['p']],a.macro_f1)
    print('PASS',name,z['p'].shape)
p=pd.read_csv(v/'session_intervals.csv')
ref=pd.read_csv(root/'reports/examiner_review/contrasts.csv')
a=p.query("session=='T' and contrast in ['advantage_in_change','shift_in_gap']")
np.testing.assert_allclose(a[['mean','lo','hi']],ref[['mean_points','lo95','hi95']])
assert (pd.read_csv(v/'latency.csv').groupby(['model','level','method']).size()==30).all()
assert len(pd.read_csv(v/'latency.csv'))==1230
assert len(pd.read_csv(v/'preparation_time.csv'))==27
print('PASS first-session comparisons, timing counts and label archive')
