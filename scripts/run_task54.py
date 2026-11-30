"""Frozen local versus coupled execution on the original Task 42 systems."""
import gzip,json,sys
import numpy as np
from run_task53 import ROOT,f
from src.giada_teacher import task42_axial_exploration as ax

def evaluate(torch,p,models,out):
    t=f.parent;cfg,_,calcium,base=ax.spec(ROOT)
    model=models['compact'];device=next(model.parameters()).device
    before={k:f.a.n.weights_hash(v) for k,v in models.items()}
    expected=json.loads((ROOT/'experiments/task54_exploratory_freeze.json').read_text())
    assert before['compact']==expected['compact_hash']
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    names=['canonical','P_imposed','P_auto','compact_imposed','compact_auto'];results=[]
    with torch.no_grad():
        for geo in [ax.geometry(1),*cfg['geometries']]:
            size=len(geo['parents']);cases,inj,mult=ax.design(geo,cfg);C=len(cases)
            area=tensor(ax.matrix(geo,0)[0])*.01;lap=tensor(np.stack([ax.matrix(geo,r['coupling'])[1] for r in cases]))
            v=tensor([r['initial_mv'] for r in cases])[None,:,None].expand(3,C,size).clone();ca=torch.full_like(v,1e-4)
            initial=tensor(ax.t.t30.initial_states(v.cpu().numpy().reshape(-1),ca.cpu().numpy().reshape(-1))).reshape(3,C,size,18)
            h0=model.initialize(initial.float().reshape(3,-1,18))[...,:10]
            states={name:(v.clone(),ca.clone(),initial.clone(),h0.clone()) for name in names}
            rev=tensor(t.q.ionic.REVERSALS);bar=tensor(t.q.ionic.GBAR)*tensor(mult);cap=.001*base['cm_uf_cm2']/p['dt_ms'];injections=tensor(inj)
            traces={name:[] for name in names};volt={name:[] for name in names}
            for stimulus in injections:
                ref_v,ref_ca=states['canonical'][:2]
                for name,(vv,cc,g,h) in states.items():
                    if name.endswith('imposed'):vv,cc=ref_v,ref_ca
                    if name=='canonical':g=t.q.canonical_step(torch,g,vv,cc,p['dt_ms']);op=t.opening(torch,g)
                    elif name.startswith('P'):
                        g=models['P'](vv.float().reshape(3,-1),cc.float().reshape(3,-1),g.float().reshape(3,-1,18)).reshape_as(g);op=t.opening(torch,g)
                    else:
                        h=t.compact_step(torch,model,vv.reshape(3,-1),cc.reshape(3,-1),h);op=t.compact_opening(torch,model,h).reshape(3,C,size,11)
                    cond=op.double()*bar
                    _,nc,current=t.physical(torch,vv,cc,cond,stimulus,rev,(None,calcium,base),p['dt_ms'])
                    diag=(cap+base['g_pas_s_cm2']+cond.sum(-1))*area
                    rhs=(cap*vv+base['g_pas_s_cm2']*base['e_pas_mv']+(cond*rev).sum(-1)+stimulus)*area
                    nv=torch.linalg.solve(lap+torch.diag_embed(diag),rhs.unsqueeze(-1)).squeeze(-1)
                    states[name]=(nv,nc,g,h);traces[name].append(current);volt[name].append(nv)
            traces={k:torch.stack(v).cpu().numpy() for k,v in traces.items()}
            volt={k:torch.stack(v).cpu().numpy() for k,v in volt.items()}
            for name in names:
                assert np.isfinite(traces[name]).all() and np.isfinite(volt[name]).all()
                for seed in range(3):
                    for case,row in enumerate(cases):
                        for site in range(size):
                            a=traces['canonical'][:,seed,case,site];b=traces[name][:,seed,case,site]
                            metrics=t.current_metrics(a,b,p['dt_ms'],p['quality'])
                            if name=='canonical':assert metrics['conservative_passed']
                            results.append(dict(geometry=geo['id'],arm=name,seed=p['seeds'][seed],site=site,**row,current=metrics,current_rmse=float(np.sqrt(np.mean((a-b)**2))),voltage_rmse_mv=float(np.sqrt(np.mean((volt[name][:,seed,case,site]-volt['canonical'][:,seed,case,site])**2)))))
            np.savez_compressed(out/(geo['id']+'.npz'),**{'I_'+k:v for k,v in traces.items()},**{'V_'+k:v for k,v in volt.items()})
            print('[GIADA54]',geo['id'],flush=True)
    assert before=={k:f.a.n.weights_hash(v) for k,v in models.items()}
    ix={(r['geometry'],r['seed'],r['site'],r['protocol'],r['coupling'],r['arm']):r['current_rmse'] for r in results}
    paired=[]
    for (geo,seed,site,protocol,coupling,arm),value in ix.items():
        if not arm.endswith('_auto'):continue
        key=(geo,seed,site,protocol)
        imposed=arm.replace('_auto','_imposed')
        gap=value-ix[(*key,coupling,imposed)]
        paired.append(dict(geometry=geo,seed=seed,site=site,protocol=protocol,coupling=coupling,arm=arm,feedback_rmse_gap=gap,axial_interaction=gap-(ix[(*key,0.,arm)]-ix[(*key,0.,imposed)])))
    f.a.n.p.save_json(out/'paired_attribution.json',paired)
    with gzip.open(out/'site_metrics.json.gz','wt') as stream:json.dump(results,stream,allow_nan=False)
    f.a.n.p.save_json(out/'final_report.json',dict(task='54',complete=True,exploratory=True,training_updates=0,thresholds_changed=False,abstraction_changed=False,promotion_authorized=False,weights=before,site_rows=len(results),limits='Discrete canonical control; no new native parity or promotion claim. Imposed versus autonomous deltas include local feedback; use coupling=0 contrast for axial contribution.'))

if __name__=='__main__':
    from run_task53 import main
    main(task54=True)
