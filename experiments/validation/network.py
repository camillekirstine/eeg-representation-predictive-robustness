from common import *
device='mps' if torch.backends.mps.is_available() else 'cpu'
print(device)
net.to(device)
@torch.inference_mode()
def predict(x):
    return torch.cat([net(torch.from_numpy((x[j:j+64].astype('float32')-mu)/sigma).to(device)).argmax(1) for j in range(0,len(x),64)]).cpu().numpy()
np.testing.assert_array_equal(predict(raw),pd.read_csv(ref/'bci_eegnet_test_predictions.csv').set_index('trial_index').loc[te].predicted_class.map(mapping))
def run(name,x,truth,people):
    r=Results(name,truth,people)
    r.add('EEGNet','clean',0,0,predict(x))
    for k,i,ix in group():
        zero=x.copy();zero[:,ix]=0
        r.add('EEGNet','zero',k,i,predict(zero))
        del zero
        r.add('EEGNet','ridge',k,i,predict(recover(x,ix,gram)))
        if i%5==4:r.save();print(time.ctime(),name,k,i+1)
if len(sys.argv)==1 or sys.argv[1]=='later':
    run('later_net',*session())
if len(sys.argv)==1 or sys.argv[1]=='seeds':
    for n in range(43,48):
        start=time.time()
        while not (V/str(n)/'selected.txt').exists():
            if time.time()-start>1200:raise RuntimeError('Missing training checkpoint')
            time.sleep(5)
        net.load_state_dict(torch.load(V/str(n)/'weights.pt',map_location='cpu',weights_only=True))
        net.eval()
        run(f'seed_{n}',raw,labels,meta.participant.values[te])
