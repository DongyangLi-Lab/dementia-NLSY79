"""Resume full-context TabICL in fresh worker processes to release Windows host memory."""
from pathlib import Path
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import cls_method1 as m
import run_cls_method1_local as run

def block(name):
    import numpy as np
    import pandas as pd
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(3)
    frames,spec=m.load_data(m.DATA)
    h=frames['HRS'].reset_index(drop=True)
    features=spec['features']['feature_sets']['common_primary29']
    cfg=json.loads(m.CONFIG.read_text())
    params={'n_estimators':int(name[6:]),'batch_size':8}
    stem='tabicl'+''.join(f'__{k}-{v}' for k,v in params.items())
    dest=run.PROGRESS/(stem+'.csv.gz')
    if dest.exists():return 0
    predictions=np.full(len(h),np.nan)
    for fold in sorted(h.cv_fold5.unique()):
        mask=h.cv_fold5.eq(fold)
        test=h.loc[mask]
        for start in range(0,len(test),m.PREDICT_CHUNK):
            part=test.iloc[start:start+m.PREDICT_CHUNK]
            path=run.CHUNKS/f'{stem}_fold{fold}_{start}.csv.gz'
            if not path.exists():
                train=h.loc[~mask]
                assert not set(train.household_id)&set(test.household_id)
                mod=m.FittedClassifier('tabicl',features,params,cfg['seed'],cfg['threads'])
                with threadpool_limits(limits=3):
                    mod.fit(train,train.outcome_cognition27.le(m.CUTOFF),m.pair_weights(train))
                    p=mod.predict_proba(part)
                assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
                tmp=path.with_name('pending_'+path.name)
                pd.DataFrame({'pair_id':part.pair_id,'prob':p}).to_csv(tmp,index=False)
                tmp.replace(path)
                print(datetime.now().isoformat(),torch.cuda.get_device_name(0),path.name,flush=True)
                return 71
            saved=pd.read_csv(path,float_precision='round_trip')
            assert saved.pair_id.tolist()==part.pair_id.tolist() and saved.prob.between(0,1).all()
            predictions[part.index]=saved.prob.to_numpy()
    assert np.isfinite(predictions).all()
    tmp=dest.with_name('pending_'+dest.name)
    pd.DataFrame({'pair_id':h.pair_id,'prob':predictions}).to_csv(tmp,index=False)
    tmp.replace(dest)
    return 0

def child(name,device,env):
    with (run.OUT/(name+'.log')).open('ab') as log:
        return subprocess.run([sys.executable,'-u',__file__,name],cwd=run.ROOT,
                              env=dict(env,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT).returncode

def main():
    contract=json.loads((run.OUT/'run_contract.json').read_text())
    checkpoint=m.method1_local_storage.WEIGHTS
    for p in [Path(run.__file__),Path(m.__file__),m.DATA,m.CONFIG,checkpoint,run.ROOT/'stage2_config.json',run.ROOT/'part2_models/estimators.py']:
        assert run.digest(p)==contract[p.name],p
    assert m.versions()==contract['versions']
    env=dict(os.environ,METHOD1_CHECKPOINT=str(checkpoint),HF_HUB_OFFLINE='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',
             PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='3')
    def status(label):
        out=run.OUT
        state={'status':label,'time':datetime.now().astimezone().isoformat(),'pid':os.getpid(),
               'settings_including_reference':len(list(run.PROGRESS.glob('*.csv.gz'))),
               'gpu_chunks':{n:len(list(run.CHUNKS.glob(f'tabicl__n_estimators-{n}__*.csv.gz'))) for n in [16,32]},
               'required_chunks_per_setting':54}
        tmp=out/'status.pending';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        pending={'tabicl16','tabicl32'}
        running={}
        serial=False
        failures={}
        try:
            while pending or running:
                for name in sorted(pending,reverse=True):
                    if serial and running:break
                    device='0' if name=='tabicl32' or failures.get(name,0)>=2 else '1'
                    running[pool.submit(child,name,device,env)]=name
                    pending.remove(name)
                done,_=concurrent.futures.wait(running,timeout=15,return_when=concurrent.futures.FIRST_COMPLETED)
                for f in done:
                    name=running.pop(f);code=f.result()
                    if code==0:continue
                    if code!=71:
                        serial=True
                        failures[name]=failures.get(name,0)+1
                        if failures[name]>3:raise RuntimeError(f'{name} returned {code}, see its log')
                    else:
                        failures[name]=0
                    pending.add(name)
                status('running_serial' if serial else 'running')
            status('selecting_and_refitting')
            subprocess.run([sys.executable,'-u','-c','import cls_method1; cls_method1.main()','--out',str(run.OUT)],
                           env=dict(env,CUDA_VISIBLE_DEVICES='0'),cwd=run.ROOT,check=True)
            from verify_cls_method1 import verify
            verify(run.OUT)
            status('verified')
        except BaseException:
            status('failed')
            raise
if __name__=='__main__':
    if len(sys.argv)>1:sys.exit(block(sys.argv[1]))
    main()
