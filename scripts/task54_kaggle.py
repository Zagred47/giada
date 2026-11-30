import json,subprocess,sys
import task53_kaggle as prev
r=prev.r;ROOT=prev.ROOT
F=ROOT/'experiments/results/task54_exploratory_v1';F.mkdir(exist_ok=True)
SLUG='alessandrobelli/giada-task54-exploratory'
def build(rev):
    doc=json.loads((ROOT/'notebooks/giada_task53_exploratory.ipynb').read_text())
    doc['cells'][0]['source']=['# GIADA 54 — exploratory frozen spatial transfer\n','Per-site paired controls; unchanged thresholds and abstraction.']
    doc['cells'][1]['source']=[f'REVISION={rev!r}\n' if x.startswith('REVISION=') else x.replace('task53','task54').replace('GIADA53','GIADA54') for x in doc['cells'][1]['source']]
    compile(''.join(doc['cells'][1]['source']),'task54','exec')
    dest=ROOT/'artifacts/task54_notebook';dest.mkdir(exist_ok=True)
    meta=json.loads((ROOT/'artifacts/task53_notebook/kernel-metadata.json').read_text());meta.update(id=SLUG,title='GIADA Task54 Exploratory')
    r.save(dest/'kernel-metadata.json',meta);r.save(dest/'notebook.ipynb',doc);return doc,dest
def launch():
    assert json.loads((F/'preregistration_receipt.json').read_text())['valid']
    assert not (F/'kaggle_launch.json').exists() and not (F/'launch_pending.json').exists()
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    _,folder=build(rev);a=r.api();r.save(F/'launch_pending.json',dict(revision=rev))
    res=a.kernels_push(str(folder),timeout='43200',acc='NvidiaTeslaT4');assert not res.error,res.error
    r.save(F/'kaggle_launch.json',dict(ref=res.ref,version=res.version_number,url=res.url,revision=rev));(F/'launch_pending.json').unlink()
    print(res.url,flush=True)
if __name__=='__main__':
    r.F=F;r.DEST=ROOT/'artifacts/task54_kaggle_external';r.PREFIX='task54'
    if sys.argv[1]=='build':
        doc,_=build('PINNED_BY_CONSOLE_DISPATCH');r.save(ROOT/'notebooks/giada_task54_exploratory.ipynb',doc)
    elif sys.argv[1]=='launch':launch()
    else:r.supervise()
