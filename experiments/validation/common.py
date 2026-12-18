from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'robustness'))
from bci import *
V=root/'results/validation'
def session():
    m=pd.read_csv(V/'session_trials.csv')
    x=np.load(V/'sessions.npy',mmap_mode='r')
    assert x.shape==(2592,22,675)
    return x,m['class'].map(mapping).values,m.participant.values
class Results:
    def __init__(self,name,truth,people):
        self.name=name
        self.truth=truth
        self.people=people
        self.table=[]
        self.p=[]
    def add(self,model,method,k,i,p):
        p=np.array(p,dtype='int8')
        self.p.append(p)
        self.table.append(dict(model=model,method=method,level=k,draw=i,**score(self.truth,p)))
    def save(self):
        pd.DataFrame(self.table).to_csv(V/(self.name+'.csv'),index=False)
        np.savez_compressed(V/(self.name+'.npz'),p=np.array(self.p),truth=self.truth,people=np.asarray(self.people,dtype='U3'))
def group():
    return masks(20261218,22,[5,11,16],30)
