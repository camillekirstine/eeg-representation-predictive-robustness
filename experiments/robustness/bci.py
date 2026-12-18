"""Paired BCI follow-up. Fitted model and held-out participants stay fixed across draws."""
from shared import *
import json,joblib,torch,mne
from sklearn.model_selection import train_test_split
from eeg_project.models.eegnet import EEGNet
from eeg_project.features.spatial import transform_csp_features
torch.set_num_threads(3)
mne.set_log_level('ERROR')
data=root/'data/processed/bci_iv_2a'
md=root/'results/models'
ref=root/'results/tables'
meta=pd.read_csv(data/'metadata_BCI_epochs.csv')
ids=np.load(data/'train_indices.npy')
te=np.load(data/'test_indices.npy')
tr,_=train_test_split(ids,test_size=.2,random_state=42,
    stratify=(meta.participant.astype(str)+'_'+meta['class'].astype(str)).iloc[ids])
y=np.load(data/'y_BCI_epochs.npy')
epochs=np.load(data/'X_BCI_epochs.npy',mmap_mode='r')
raw=epochs[te]
freq=np.load(data/'X_BCI_frequency_features.npy')
cfg=json.loads((md/'model_metadata.json').read_text())
mapping=cfg['class_mapping']
labels=np.array([mapping[v] for v in y[te]])
net=EEGNet(**cfg['eegnet_config'])
net.load_state_dict(torch.load(md/'eegnet_best_state_dict.pt',map_location='cpu',weights_only=True))
net.eval()
norm=np.load(md/'eegnet_normalization.npz')
mu,sigma=[norm[k].astype('float32') for k in ('channel_means','channel_stds')]
csp=joblib.load(md/'csp_matched.joblib')
fc=fit(freq[tr],y[tr])
sc=fit(transform_csp_features(csp,epochs[tr]),y[tr])
trainmean=freq[tr].mean(axis=0)
trainmedian=np.median(freq[tr],axis=0)
gram=sum((b@b.transpose(0,2,1)).sum(axis=0) for b in (epochs[idx].astype(float) for idx in np.array_split(tr,24)))
svm=fc['SVM_RBF'].calibrated_classifiers_[0].estimator
rows=[];preds=[];diagnostics=[];sep=[]
def record(key,model,p):
    p=np.asarray(p,dtype='int8')
    if key['condition']=='clean':
        slug='eegnet_test' if model=='EEGNet' else 'matched_'+model.lower()
        check=pd.read_csv(ref/f'bci_{slug}_predictions.csv').set_index('trial_index').loc[te]
        np.testing.assert_array_equal(p,check.predicted_class.map(mapping))
    rows.append(dict(**key,model=model,**score(labels,p)))
    preds.append(p)
def classical(key,prefix,models,x):
    for name,m in models.items():
        p=m.predict(x)
        record(key,prefix+'_'+name,[mapping[v] for v in p])
def separation(x):
    means=np.array([x[labels==i].mean(0) for i in range(4)])
    return np.median(((means[labels]-x.mean(0))**2).sum(0)/((x-means[labels])**2).sum(0))
def evaluate(key,signal,fx=None):
    if fx is None:fx=bands(signal)
    cx=transform_csp_features(csp,signal)
    classical(key,'Frequency',fc,fx)
    classical(key,'CSP',sc,cx)
    with torch.inference_mode():
        p=np.concatenate([net(torch.from_numpy((b.astype('float32')-mu)/sigma)).argmax(1).numpy()
                          for b in np.array_split(signal,17)])
    record(key,'EEGNet',p)
    sep.append(dict(**key,Frequency=np.nan if key["method"]=="floor" else separation(fx),CSP=separation(cx)))
def kernel(key,x,removed):
    z=svm[0].transform(x)
    svc=svm[1];v=svc.support_vectors_
    d2=(z*z).sum(1)[:,None]+(v*v).sum(1)-2*z@v.T
    nearest=d2.argmin(1)
    cols=np.ravel([[2*i,2*i+1] for i in removed])
    part=((z[:,cols]-v[nearest][:,cols])**2).sum(1)
    diagnostics.append(dict(**key,median_abs_z=np.median(abs(z[:,cols])),
        median_nearest_d2=np.median(d2.min(1)),missing_share=np.median(part/d2.min(1)),
        median_best_log10_kernel=np.median(-svc._gamma*d2.min(1)/np.log(10)),
        zeros=np.mean(np.exp(-svc._gamma*d2.min(1))==0),
        decision_sd=svc.decision_function(z).std(axis=0).mean()))
def save():
    for name,records in [('bci',rows),('separation',sep),('kernel',diagnostics)]:
        pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
    np.savez_compressed(out/'bci_predictions.npz',p=np.array(preds),trial=te,y=labels,
                        participant=meta.participant.to_numpy(dtype=str)[te])
def run():
    evaluate(dict(condition='clean',draw=0,level=0,method='original',electrodes=''),raw)
    print('All five clean predictions reproduced',flush=True)
    for k,i,ix in masks(20261218,22,[5,11,16],30):
        key=dict(condition='loss',draw=i,level=k,electrodes=' '.join(map(str,ix)))
        zero=raw.copy();zero[:,ix,:]=0
        floor=missing_features(freq[te],ix,-12.)
        if i==0:np.testing.assert_allclose(bands(zero),floor,atol=1e-8)
        evaluate(dict(**key,method='floor'),zero,floor)
        kernel(dict(**key,method='floor'),floor,ix)
        for method,fill in [('mean',trainmean),('median',trainmedian)]:
            x=missing_features(freq[te],ix,fill)
            classical(dict(**key,method=method),'Frequency',fc,x)
            kernel(dict(**key,method=method),x,ix)
        evaluate(dict(**key,method='ridge'),recover(raw,ix,gram))
        if i%5==4:save();print('loss',k,i+1,flush=True)
    for i in range(20):
        perturb=add_band_limited_gaussian_noise(raw,snr_db=0,sfreq=250,frequency_range=(8.,30.),
                       filter_order=4,random_state=20261219+i)-raw
        for snr in [20,10,5,0]:
            signal=raw+perturb*10**(-snr/20)
            ratio=10*np.log10(raw.var(-1)/((signal-raw).var(-1)))
            np.testing.assert_allclose(ratio,snr,atol=1e-4)
            evaluate(dict(condition='noise',draw=i,level=snr,method='original',electrodes=''),signal)
        save();print('noise',i+1,flush=True)
if __name__=='__main__':run()
