"""Measure processing separately from a cold disk read and the 2.7 s observation."""
from common import *
from threadpoolctl import threadpool_limits
from eeg_project.data.loading import load_raw_recording
from eeg_project.preprocessing.discontinuities import detect_recording_discontinuities
from eeg_project.preprocessing.filtering import filter_valid_segments
from eeg_project.preprocessing.epoching import extract_eeg_epochs
from eeg_project.config import DATASETS
import platform
torch.set_num_threads(1)
clock=time.perf_counter_ns
@torch.inference_mode()
def decide(x,ix,method,model):
    if len(ix):
        if method=='ridge':x=recover(x,ix,gram)
        else:
            x=x.copy()
            x[:,ix]=0
    if model=='EEGNet':
        return int(net(torch.from_numpy((x.astype('float32')-mu)/sigma)).argmax(1).item())
    family,which=model.split('_',1)
    if family=='Frequency':
        fx=bands(x)
        if method=='mean':fx=missing_features(fx,ix,trainmean)
        return mapping[fc[which].predict(fx)[0]]
    return mapping[sc[which].predict(transform_csp_features(csp,x))[0]]
def front():
    times=[]
    for i in range(1,10):
        pid=f'A{i:02}'
        r=load_raw_recording(root/f'data/raw/bci_iv_2a/{pid}T.gdf')
        r.load_data()
        for rep in range(4):
            t=clock()
            eeg=r.get_data(picks=[v for v in r.ch_names if v.startswith('EEG-')])*1e6
            eog=r.get_data(picks=[v for v in r.ch_names if v.startswith('EOG-')])*1e6
            _,ok=detect_recording_discontinuities(eeg_data=eeg,eog_data=eog)
            f,mask,_=filter_valid_segments(eeg_data=eeg,sfreq=250,valid_mask=ok,frequency_range=(8.,30.),filter_order=4,edge_guard_seconds=1.)
            a=pd.DataFrame(dict(onset=r.annotations.onset,description=r.annotations.description))
            x,lab,_=extract_eeg_epochs(eeg_data=f,valid_mask=mask,annotations=a,sfreq=250,participant=pid,epoch_tmin=1.3,epoch_tmax=4.,cue_labels={str(k):v for k,v in DATASETS['BCI_IV_2a']['class_mapping'].items()})
            ms=(clock()-t)/1e6
            if rep:times.append([pid,rep,ms,ms/288])
            use=meta.participant.values==pid
            np.testing.assert_array_equal(lab,y[use])
            np.testing.assert_allclose(x,epochs[use],atol=1e-8)
        print(pid,ms,flush=True)
    pd.DataFrame(times,columns=['person','repeat','ms','ms_per_trial']).to_csv(V/'preparation_time.csv',index=False)
def test():
    rng=np.random.default_rng(20261221)
    records=[]
    baseline=pd.read_csv(out/'bci.csv').fillna('')
    predicted=np.load(out/'bci_predictions.npz')['p']
    models=baseline[baseline.condition=='clean'].model.tolist()
    assert len(models)==5
    tasks=[]
    sample=rng.choice(len(te),size=30,replace=False)
    for k,i,ix in [(0,j,np.array([],dtype=int)) for j in range(30)]+list(group()):
        for model in models:
            for method in (['clean'] if not k else ['zero','ridge']+(['mean'] if model.startswith('Frequency') else [])):
                tasks.append((model,k,i,method,ix))
    rng.shuffle(tasks)
    for model in models:
        for _ in range(5):decide(raw[:1],np.arange(5),'ridge',model)
    for model,k,i,method,ix in tasks:
        j=sample[i]
        x=raw[j:j+1]
        a=clock()
        p=decide(x,ix,method,model)
        ms=(clock()-a)/1e6
        m={'clean':'original','zero':'floor'}.get(method,method)
        match=baseline[(baseline.condition!='noise')&(baseline.model==model)&(baseline.method==m)&(baseline.level==k)&(baseline.draw==(i if k else 0))].index
        assert len(match)==1 and predicted[match[0],j]==p
        records.append([model,k,i,method,j,ms])
    df=pd.DataFrame(records,columns=['model','level','draw','method','trial','ms'])
    df.to_csv(V/'latency.csv',index=False)
    summary=df.groupby(['model','level','method']).ms.quantile([.25,.5,.75]).unstack()
    summary.columns=['q1','median','q3']
    summary.to_csv(V/'latency_summary.csv')
if __name__=='__main__':
    print(platform.machine(),platform.mac_ver()[0])
    with threadpool_limits(limits=1):
        test()
        front()
