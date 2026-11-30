"""Paired frozen replay using Task 53's recorded canonical inputs."""
import hashlib,io,json,zipfile
import numpy as np
import torch
from run_task53 import ROOT,f,panel

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    device='cpu'
    t=f.parent;p=t.plan(ROOT);cases,_,mult,rev=panel(p)
    folder=ROOT/'artifacts/task53_kaggle_external'
    archive=folder/'task53_final.zip'
    with archive.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==json.loads((folder/'external_backup_receipt.json').read_text())['remote']['sha256']
    with zipfile.ZipFile(archive) as z:
        assert json.loads(z.read('cases.json'))==cases
        freeze=json.loads(z.read('task53_freeze.json'))
        with np.load(io.BytesIO(z.read('traces.npz'))) as a:
            v=torch.tensor(a['voltage'][:,:,0]);ca=torch.tensor(a['calcium'][:,:,0]);ref=a['current'][:,:,0];original=a['current'][:,:,4]
    h=json.loads((ROOT/'experiments/task52j_preregistration_v1.json').read_text());h['arms']=[h['arms'][1]]
    with zipfile.ZipFile(ROOT/'artifacts/task53_readback/frozen52j.zip.bin') as z:
        load=lambda n:torch.load(io.BytesIO(z.read(n)),map_location=device,weights_only=True)
        state=load('selected.pt');m=f.c.model_class(torch)(h,load('calibration.pt'),state,device)
    m.load_state_dict({k:x[3:6] for k,x in state.items()});m.eval().requires_grad_(False)
    fingerprint=f.a.n.weights_hash(m);assert fingerprint==freeze['weights']['compact']
    g=torch.tensor(t.q.steady(-65.,1e-4),dtype=torch.float64)[None,None].expand(3,len(cases),-1).clone()
    x=m.initialize(g.float());cut=round(20/p['dt_ms']);names=['post','pre','cold_at_cut','encoded_reference','analytic_check'];tr={k:[] for k in names}
    bar=torch.tensor(t.q.ionic.GBAR)*torch.tensor(mult);rev=torch.tensor(rev)
    for k in range(len(ref)):
        features=t.latent.features(torch,v[k],ca[k]);drive=bar*(v[k,:,:,None]-rev)
        if k==cut:cold=m.initialize(g.float())
        tr['pre'].append(m.opening(x)*drive)
        g=t.q.canonical_step(torch,g,v[k].double(),ca[k].double(),p['dt_ms'])
        x=m.step(features,x);tr['post'].append(m.opening(x)*drive)
        tr['encoded_reference'].append(m.opening(m.initialize(g.float()))*drive)
        tr['analytic_check'].append(t.opening(torch,g)*drive)
        if k>=cut:
            cold=m.step(features,cold);tr['cold_at_cut'].append(m.opening(cold)*drive)
    tr={k:torch.stack(a).numpy() for k,a in tr.items()}
    error=lambda x,y:float(np.sqrt(np.mean((x-y)**2)))
    canon=error(tr['analytic_check'],ref);parity=error(tr['post'],original)
    assert canon<1e-8 and parity<1e-8,(canon,parity)
    result=dict(training_updates=0,thresholds_changed=False,weights_sha256=fingerprint,canonical_replay_rmse=canon,task53_replay_rmse=parity,warmup_ms=20,comparisons={})
    for end in [round(ms/p['dt_ms']) for ms in p['horizons_ms']]:
        target=ref[cut:end]
        arms={}
        for name in names[:-1]:
            pred=tr[name][:end-cut] if name=='cold_at_cut' else tr[name][cut:end]
            rows=[t.current_metrics(target[:,s,c],pred[:,s,c],p['dt_ms'],p['quality']) for s in range(3) for c in range(len(cases))]
            channels=rows[0]['channels']
            arms[name]=dict(case_passes=sum(x['conservative_passed'] for x in rows),total=len(rows),current_rmse=error(pred,target),channel_nrmse={ch['channel']:float(np.median([r['channels'][j]['nrmse'] for r in rows])) for j,ch in enumerate(channels)},channel_passes={ch['channel']:sum(r['channels'][j]['passed'] for r in rows) for j,ch in enumerate(channels)})
        result['comparisons'][str(round(end*p['dt_ms']))]=arms
    assert f.a.n.weights_hash(m)==fingerprint
    out=ROOT/'experiments/results/task53_exploratory_v1/current_replay.json'
    out.write_text(json.dumps(result,indent=2));print(out,flush=True)
if __name__=='__main__':main()
