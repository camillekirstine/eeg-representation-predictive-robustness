"""Exploratory examiner check. Run from the project root using the project environment."""
from pathlib import Path
import numpy as np
import pandas as pd
out = Path(__file__).resolve().parent
x = pd.read_csv(out.parent.parent / 'results/robustness_v2/participant_points.csv')
people = [f'A{i:02}' for i in range(1,10)]
rng = np.random.default_rng(20261222)
def arr(m,t,k):
    clean = t == 'original'
    a = x[(x.model==m)&(x.method==t)&(x.level==(0 if clean else k))&
          (x.condition==('clean' if clean else 'loss'))].sort_values('draw')
    assert len(a)==(1 if clean else 30)
    if not clean:
        assert np.array_equal(a.draw,np.arange(30))
    return a[people].to_numpy()
s,e='Frequency_SVM_RBF','EEGNet'
rows=[]
for k in [5,11,16]:
    for nm,a in [
        ('SVM change from clean minus EEGNet change, both ridge',
         arr(s,'ridge',k)-arr(s,'original',k)-arr(e,'ridge',k)+arr(e,'original',k)),
        ('SVM minus EEGNet gap, ridge pair minus mean/zero pair',
         arr(s,'ridge',k)-arr(e,'ridge',k)-arr(s,'mean',k)+arr(e,'floor',k))]:
        p=rng.integers(0,9,(10000,1,9))
        d=rng.integers(0,30,(10000,30,1))
        lo,hi=np.percentile(a[d,p].mean((1,2)),[2.5,97.5])
        rows.append([k,nm,a.mean(),lo,hi])
pd.DataFrame(rows,columns=['missing','contrast','mean_points','lo95','hi95']).to_csv(out/'contrasts.csv',index=False)
