from common import *
x,truth,people=session()
r=Results('later_classical',truth,people)
def power(x):
    return np.concatenate([bands(b) for b in np.array_split(x,24)])
base=power(x)
def run(method,k,i,signal,fx):
    for prefix,models,features in [('Frequency',fc,fx),('CSP',sc,None)]:
        if features is None:
            if signal is None:continue
            features=transform_csp_features(csp,signal)
        for key,m in models.items():
            r.add(prefix+'_'+key,method,k,i,[mapping[l] for l in m.predict(features)])
run('clean',0,0,x,base)
for k,i,ix in group():
    zero=x.copy();zero[:,ix]=0
    z=missing_features(base,ix,-12.)
    if i==0:np.testing.assert_allclose(bands(zero[:32]),z[:32],atol=1e-8)
    run('zero',k,i,zero,z)
    del zero
    run('mean',k,i,None,missing_features(base,ix,trainmean))
    ridge=recover(x,ix,gram)
    run('ridge',k,i,ridge,power(ridge))
    del ridge
    if i%5==4:r.save();print(time.ctime(),k,i+1)
