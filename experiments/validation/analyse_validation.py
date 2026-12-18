from pathlib import Path
import numpy as np,pandas as pd,sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments/robustness'))
from analyse import partition_scores,compare
v=root/'results/validation'
old=root/'results/robustness_v2'
s,e='Frequency_SVM_RBF','EEGNet'
def load(key):
    original=key=='bci'
    file=old/'bci' if original else v/key
    table=pd.read_csv(file.with_suffix('.csv'))
    data=np.load(old/'bci_predictions.npz' if original else file.with_suffix('.npz'))
    p=data['p']
    people=data['participant' if original else 'people']
    y=data['y' if original else 'truth']
    if original:
        ix=(table.condition!='noise')&(table.method!='median')
        p=p[ix]
        table=table[ix].copy().reset_index(drop=True)
        table['method']=table.method.replace({'floor':'zero','original':'clean'})
    assert len(p)==len(table)==(1085 if original else 904 if key=='later_classical' else 181)
    assert p.shape[1]==(2592 if key.startswith('later_') else 522)
    assert len(np.unique(people))==9
    f=np.mean([2*((p==j)&(y==j)).sum(1)/((p==j).sum(1)+(y==j).sum()) for j in range(4)],0)
    np.testing.assert_allclose(f,table.macro_f1)
    pts=partition_scores(p,y,people)
    table[[f'A{i:02}' for i in range(1,10)]]=pts
    table['pooled']=100*f
    return table
def summary(a):
    assert not a.duplicated(['model','level','method','draw']).any()
    b=a.groupby(['model','level','method']).pooled.agg(['mean','std','count']).reset_index()
    assert (b['count']==np.where(b.level==0,1,30)).all()
    b['clean']=b.model.map(b[b.level==0].set_index('model')['mean'])
    b['change']=b['mean']-b.clean
    b['retention']=100*b['mean']/b.clean
    return b
def sessions():
    rng=np.random.default_rng(20261222)
    intervals=[]; summaries=[]
    prior=pd.read_csv(old/"paired_intervals.csv")
    for session,a in [('T',load('bci')),('E',pd.concat([load('later_classical'),load('later_net')],ignore_index=True))]:
        a.to_csv(v/f'points_{session}.csv',index=False)
        summaries.append(summary(a).assign(session=session))
        for k in [5,11,16]:
            def get(m,t):
                b=a[(a.model==m)&(a.method==t)&(a.level==(0 if t=='clean' else k))].sort_values('draw')
                np.testing.assert_array_equal(b.draw,np.arange(len(b)))
                return b.loc[:,'A01':'A09'].to_numpy()
            gap=get(s,'ridge')-get(e,'ridge')
            initial=get(s,'mean')-get(e,'zero')
            for name,diff in [('advantage_in_change',gap-(get(s,'clean')-get(e,'clean'))),('shift_in_gap',gap-initial),('ridge_gap',gap),('original_gap',initial)]:
                if session=='T' and name in ('ridge_gap','original_gap'):
                    contrast='SVM minus EEGNet both ridge' if name=='ridge_gap' else 'SVM mean minus EEGNet zero'
                    record=prior[(prior.level==k)&(prior.contrast==contrast)].iloc[0][['mean','lo','hi','positive']].to_dict()
                    assert np.isclose(record['mean'],diff.mean())
                else:
                    record=compare(diff,np.zeros_like(diff),rng)
                intervals.append(dict(session=session,level=k,contrast=name,**record))
    pd.concat(summaries).to_csv(v/'sessions_summary.csv',index=False)
    pd.DataFrame(intervals).to_csv(v/'session_intervals.csv',index=False)
def seeds():
    a=pd.read_csv(v/'points_T.csv')
    records=[]
    for j in range(43,48):
        b=load('seed_'+str(j))
        row=summary(b)
        row['epoch']=int((v/str(j)/'selected.txt').read_text())
        for i,r in row.iterrows():
            arm='mean' if r.method=='zero' else r.method
            sv=a[(a.model==s)&(a.method==arm)&(a.level==r.level)].sort_values('draw').pooled.values
            net=b[(b.method==r.method)&(b.level==r.level)].sort_values('draw').pooled.values
            row.loc[i,'net_wins']=int((net>sv).sum())
            row.loc[i,'net_minus_svm']=float(np.mean(net-sv))
        records.append(row.assign(seed=j))
    df=pd.concat(records)
    df.to_csv(v/'training_seeds.csv',index=False)
    df.groupby(['level','method']).agg(score=('mean','mean'),sd=('mean','std'),low=('mean','min'),high=('mean','max'),draw_sd=('std','mean'),wins=('net_wins','sum'),seeds_ahead=('net_minus_svm',lambda x:(x>0).sum())).to_csv(v/'seed_summary.csv')
if __name__=='__main__':
    sessions()
    if 'sessions' not in sys.argv:seeds()
