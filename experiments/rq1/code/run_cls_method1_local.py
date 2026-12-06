"""Run the collaborator's frozen grid in parallel on local hardware."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'runs/cls/method1_local'
PROGRESS = OUT/'progress'
CHUNKS = OUT/'checkpoints'
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def worker(name):
    import numpy as np
    import pandas as pd
    import cls_method1 as m
    frames,spec = m.load_data(m.DATA)
    h = frames['HRS'].reset_index(drop=True)
    h['y'] = h.outcome_cognition27.le(m.CUTOFF).astype(int)
    config = json.loads(m.CONFIG.read_text())
    lname = 'tabicl' if name.startswith('tabicl') else name
    grid = dict(config['endpoint_grids'],tabicl=m.TABICL_GRID,reference={})[lname]
    features = m.REFERENCE_FEATURES if lname=='reference' else spec['features']['feature_sets'][config['source_feature_set']]
    if lname=='tabicl':
        import torch
        print(torch.cuda.get_device_name(0),flush=True)
    for params in m.settings(grid):
        if lname=='tabicl' and str(params['n_estimators'])!=name[6:]:
            continue
        stem = lname+''.join(f'__{k}-{v}' for k,v in params.items())
        dest = PROGRESS/(stem+'.csv.gz')
        def read(path,rows):
            saved=pd.read_csv(path, float_precision='round_trip')
            if saved.pair_id.tolist()!=rows.pair_id.tolist() or not saved.prob.between(0,1).all():
                raise ValueError(f'Invalid predictions at {path}')
            return saved.prob.to_numpy()
        def write(path,rows,prob):
            if not np.isfinite(prob).all() or not ((prob>=0)&(prob<=1)).all():
                raise ValueError('Invalid probabilities')
            tmp=path.with_name('pending_'+path.name)
            pd.DataFrame({'pair_id':rows.pair_id,'prob':prob}).to_csv(tmp,index=False)
            tmp.replace(path)
        if dest.exists():
            read(dest,h)
            continue
        pred=np.full(len(h),np.nan)
        for fold in sorted(h.cv_fold5.unique()):
            mask=h.cv_fold5.eq(fold)
            train,test=h.loc[~mask],h.loc[mask]
            assert not set(train.household_id)&set(test.household_id)
            paths=[]
            for start in range(0,len(test),m.PREDICT_CHUNK if lname=='tabicl' else len(test)):
                part=test.iloc[start:start+(m.PREDICT_CHUNK if lname=='tabicl' else len(test))]
                paths.append((CHUNKS/f'{stem}_fold{fold}_{start}.csv.gz',part))
            if not all(p.exists() for p,_ in paths):
                model=m.FittedClassifier(lname,features,params,config['seed'],config['threads'])
                print(stem,'fold',fold,'fit rows',len(train),'test',len(test),flush=True)
                model.fit(train,train.y,m.pair_weights(train))
                for path,part in paths:
                    if not path.exists():
                        write(path,part,model.predict_proba(part))
                        print(time.strftime('%H:%M:%S'),path.name,flush=True)
                del model
            pred[mask]=np.concatenate([read(path,part) for path,part in paths])
        write(dest,h,pred)

def main():
    import cls_method1 as m
    OUT.mkdir(parents=True,exist_ok=True)
    for p in [PROGRESS,CHUNKS]:p.mkdir(exist_ok=True)
    ckpt=m.method1_local_storage.WEIGHTS
    contract={str(p.name):digest(p) for p in [Path(__file__),ROOT/'cls_method1.py',m.CONFIG,m.DATA,ckpt,ROOT/'part2_models/estimators.py',ROOT/'stage2_config.json']}
    contract['versions']=m.versions()
    ct=OUT/'run_contract.json'
    if ct.exists() and json.loads(ct.read_text())!=contract:raise ValueError('Run contract changed')
    ct.write_text(json.dumps(contract,indent=2))
    env=dict(os.environ,METHOD1_CHECKPOINT=str(ckpt),CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONUNBUFFERED='1',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1')
    jobs=[]
    for name,gpu in [('tabicl32','0'),('tabicl16','1'),('lightgbm',''),('catboost',''),('elasticnet',''),('reference','')]:
        with (OUT/(name+'.log')).open('ab') as log:
            proc=subprocess.Popen([sys.executable,'-u',__file__,name],cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2' if gpu else '4'),stdout=log,stderr=subprocess.STDOUT)
        jobs.append((name,proc))
        print(name,proc.pid,flush=True)
    failures={name:proc.wait() for name,proc in jobs}
    if any(failures.values()):raise RuntimeError(failures)
    subprocess.run([sys.executable,'-u','-c','import cls_method1; cls_method1.main()','--out',str(OUT)],env=dict(env,CUDA_VISIBLE_DEVICES='0'),cwd=ROOT,check=True)
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:main()
