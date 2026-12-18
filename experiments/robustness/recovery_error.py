"""Signal reconstruction check. The complete held-out waveforms enter only scoring."""
from shared import *
from sklearn.model_selection import train_test_split

def run():
    data=root/'data/processed/bci_iv_2a'
    meta=pd.read_csv(data/'metadata_BCI_epochs.csv')
    tr,_=train_test_split(np.load(data/'train_indices.npy'),test_size=.2,random_state=42,
          stratify=(meta.participant.astype(str)+'_'+meta['class']).iloc[np.load(data/'train_indices.npy')])
    x=np.load(data/'X_BCI_epochs.npy',mmap_mode='r')
    def moment(indices):
        return sum((b@b.transpose(0,2,1)).sum(axis=0) for b in (x[ix].astype(float) for ix in np.array_split(indices,24)))
    g=moment(tr)
    t=moment(np.load(data/'test_indices.npy'))
    rows=[]
    for n,i,ix in masks(20261218,22,[5,11,16],30):
        # Apply the same linear map to an identity basis and evaluate exact sum of
        # squared residuals using the test second moment, without a second fit.
        for alpha in [0,.001,.01,.1]:
            identity=np.eye(22)
            if alpha==0:
                # A training-free comparator, the instantaneous surviving-channel average.
                keep=np.setdiff1d(np.arange(22),ix)
                r=identity.copy()
                r[ix]=identity[keep].mean(0)
            else:
                r=recover(identity[None],ix,g,alpha)[0]
            assert np.all(r[:,ix]==0)
            error=(identity-r)[ix]
            relative=np.trace(error@t@error.T)/np.trace(t[np.ix_(ix,ix)])
            rows.append(dict(removed=n,draw=i,method="ridge" if alpha else "spatial average",alpha=alpha,error_ratio=relative,common_energy=t.sum()/(22*np.trace(t))))
    pd.DataFrame(rows).to_csv(out/'reconstruction_error.csv',index=False)
if __name__=='__main__':run()
