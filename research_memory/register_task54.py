import hashlib,json
from .mirror import ROOT,write_json
from .incremental_batch import IncrementalBatchMirror
def main():
    repo=ROOT.parent;source=repo/'experiments/results/task53_exploratory_v1'
    prior=json.loads((source/'final_memory_receipt.json').read_text());assert prior['valid']
    replay=source/'current_replay.json';data=json.loads(replay.read_text())
    p=json.loads((repo/'experiments/task54_exploratory_freeze.json').read_text());assert data['weights_sha256']==p['compact_hash']
    m=IncrementalBatchMirror();assert m.baseline_hash==prior['verification']['snapshot_hash']
    def put(table,key,**fields):
        return m.local_upsert(table,{'Codice stabile':f'{table}-giada-task54-{key}-v1',**fields})['record_id']
    art=put('artifacts','replay',Nome='Task 53 frozen paired current replay',Tipo='Report',Versione='v1',Percorso=replay.relative_to(repo).as_posix(),**{'SHA-256':hashlib.sha256(replay.read_bytes()).hexdigest(),'Dimensione byte':replay.stat().st_size})
    obs=put('observations','replay',Nome='Task 53 pre/post, warmup and reference-encoded replay',Descrizione=json.dumps(data),**{'Artefatti dettagliati':[art]})
    old=json.loads((source/'preregistration_receipt.json').read_text())['records']['exploration']
    finding=put('findings','replay',Nome='Current failures survive reference-state replay',Esito='Misto',Esperimenti=[old],Osservazioni=[obs],Risultato='All four arms 0/72. Pre/post difference ~0.2%; short warmup unchanged; freshly encoded canonical states worsen pooled current RMSE by ~16% at 1000 ms.',Limitazioni='Does not separate encoder from readout or rule out initialization effects after longer active histories.')
    exp=put('experiments','spatial',Nome='Task 54 exploratory frozen spatial transfer',Tipo='Esplorativo',Stato='Preregistrato',Descrizione=json.dumps(p),**{'Obiettivo informativo':'Separate inherited local current mismatch from feedback amplification and its change under axial coupling.'})
    put('protocols','spatial',Nome='Task 54 paired per-site transfer',Versione='v1',Modalità='Ricomposizione',Esperimento=[exp],Procedura=p['design'],**{'Criteri di successo':'Report original per-channel metrics unchanged, with paired deltas and controls; no promotion.','Regole di arresto':'Stop on invalid provenance, nonfinite results or failed canonical self-check.'})
    put('decisions','transfer',Nome='Proceed with frozen Task 54, no promotion',Esito='Continuare',Motivazione=p['limits'],Risultati=[finding])
    m.commit_batch();v=m.verify_incremental(prior['verification']);assert v['valid']
    write_json(repo/'experiments/results/task54_exploratory_v1/preregistration_receipt.json',dict(valid=True,verification=v,experiment=exp,finding=finding,airtable_accessed=False))
if __name__=='__main__':main()
