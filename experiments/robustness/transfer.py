"""Exploratory leave-one-participant-out check of the frequency classifiers.
Uses all labelled T trials. No held-out participant contributes to classifier or fill.
"""
from shared import *

def run():
    data=root/'data/processed/bci_iv_2a'
    persons=pd.read_csv(data/'metadata_BCI_epochs.csv').participant.to_numpy()
    x=np.load(data/'X_BCI_frequency_features.npy')
    y=np.load(data/'y_BCI_epochs.npy')
    scores=[];preds=[];tags=[]
    for person in np.unique(persons):
        test=persons==person
        assert test.sum()==288 and len(x[~test])==2304
        models=fit(x[~test],y[~test])
        fills={'floor':-12., 'mean':x[~test].mean(0),'median':np.median(x[~test],0)}
        for key,m in models.items():
            for n,i,ix in [(0,0,[]),*masks(20261218,22,[5],30)]:
                for method,fill in (fills.items() if n else [('clean',0)]):
                    v=missing_features(x[test],ix,fill)
                    p=m.predict(v)
                    scores.append(dict(person=person,model=key,method=method,draw=i,
                                       electrodes=' '.join(map(str,ix)),**score(y[test],p)))
                    preds.append(p)
                    tags.append(np.flatnonzero(test))
        print('Completed held-out fold',person,flush=True)
    pd.DataFrame(scores).to_csv(out/'transfer.csv',index=False)
    np.savez_compressed(out/'transfer_predictions.npz',p=np.array(preds),trial=np.array(tags),labels=y)
if __name__=='__main__':run()
