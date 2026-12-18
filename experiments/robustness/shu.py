"""Reproduce the two SHU frequency branches and cross both treatments with every noise level."""
from shared import *

def run():
    data=root/'data/processed'
    feat=root/'results/shu/features'
    old=root/'results/shu/metrics'
    meta=pd.read_csv(data/'shu_motor_imagery_metadata.csv')
    raw=np.load(data/'shu_motor_imagery_preprocessed.npz')['data']
    good=np.concatenate([np.max(np.abs(b),axis=(1,2))<=1000 for b in np.array_split(raw,120)])
    def ids(name):
        ix=np.load(data/f'shu_participant_split/{name}_indices.npy')
        return ix[good[ix]]
    tr,te=ids('train'),ids('test')
    assert not set(meta.participant.iloc[tr]) & set(meta.participant.iloc[te])
    raw=raw[te].copy()
    y=meta.class_label.to_numpy()
    train=np.load(feat/'shu_frequency_train.npy')
    clean=bands(raw)
    np.testing.assert_allclose(clean,np.load(feat/'shu_frequency_test.npy'),atol=1e-6)
    models=fit(train,y[tr])
    ref=pd.read_csv(old/'shu_classical_clean_predictions.csv')
    for key,m in models.items():
        np.testing.assert_array_equal(m.predict(clean),ref['Frequency_'+key])
    combined=pd.read_csv(old/'shu_classical_combined_degradation_per_mask.csv')
    single=pd.read_csv(old/'shu_classical_channel_loss_per_mask.csv')
    table=[];preds={};details=[]
    for snr in [None,20,5]:
        if snr is None: x=clean
        else:
            # Use the project function on the identical complete test tensor as notebook 09.
            x=bands(add_band_limited_gaussian_noise(raw,snr_db=snr,sfreq=250,
                       frequency_range=(8.,30.),filter_order=4,random_state=42))
        for k,i,removed in masks(42,32,[8,16],5):
            for method,fill in [('floor',-12.),('mean',train.mean(axis=0))]:
                z=missing_features(x,removed,fill)
                if snr is None and i==0:
                    zero=raw[:12].copy();zero[:,removed,:]=0
                    actual=bands(zero)
                    if method=='mean':actual=missing_features(actual,removed,fill)
                    np.testing.assert_allclose(z[:12],actual,atol=1e-9)
                for key,m in models.items():
                    p=m.predict(z)
                    row=dict(model='Frequency_'+key,snr=snr or 'off',removed=k,mask=i,method=method,
                             electrodes=' '.join(map(str,removed)),**score(y[te],p))
                    row['class1']=int((p==1).sum())
                    row['recall1'],row['recall2']=recall_score(y[te],p,average=None,labels=[1,2])
                    if (snr is None and method=='mean') or (snr and method=='floor'):
                        r=single if snr is None else combined[combined.snr_db==snr]
                        r=r[(r.model==row['model'])&(r.channel_loss==f'{k*100//32}%')&(r.mask_number==i)]
                        assert len(r)==1
                        for metric in ('accuracy','macro_f1','balanced_accuracy'):
                            np.testing.assert_allclose(row[metric],r.iloc[0][metric],atol=1e-9)
                    preds[str(len(table))]=p.astype('int8')
                    table.append(row)
        print('SHU',snr,len(table),flush=True)
    pd.DataFrame(table).to_csv(out/'shu.csv',index=False)
    np.savez_compressed(out/'shu_predictions.npz',trial=te,y=y[te],**preds)
if __name__=='__main__':run()
