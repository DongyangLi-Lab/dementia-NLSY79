"""Verify Method 1 predictions without using NLSY79 cognitive outcomes."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import cls_method1 as m

def verify(out):
    selection=json.loads((out/'selection.json').read_text())
    contract=json.loads((out/'run_contract.json').read_text())
    with m.DATA.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=contract[m.DATA.name]:
            raise ValueError('Frozen data archive changed')
    with ZipFile(m.DATA) as z:
        hrs=pd.read_csv(io.BytesIO(gzip.decompress(z.read('HRS.csv.gz'))),
                        usecols=['pair_id','household_id','person_id','outcome_cognition27'])
        idcols=['pair_id','person_id','household_id','cv_fold5','analysis_role']
        nlsy=pd.read_csv(io.BytesIO(gzip.decompress(z.read('NLSY79.csv.gz'))),usecols=idcols)
    scores=pd.read_csv(out/'hrs_cv_results.csv')
    config=json.loads(m.Path(m.CONFIG).read_text())
    reference=scores.role.eq('reference')
    grids=dict(config['endpoint_grids'],tabicl=m.TABICL_GRID,reference={})
    expected={(name,json.dumps(p,sort_keys=True)) for name,grid in grids.items() for p in m.settings(grid)}
    actual={(r.learner,json.dumps(json.loads(r.params),sort_keys=True)) for r in scores.itertuples()}
    assert actual==expected and len(scores)==len(expected)==15 and reference.sum()==1
    assert len(hrs)==52023 and hrs.person_id.nunique()==8299
    y=hrs.outcome_cognition27.le(m.CUTOFF)
    w=m.pair_weights(hrs)
    for r in scores.itertuples():
        params=json.loads(r.params)
        name=r.learner+''.join(f'__{k}-{v}' for k,v in params.items())+'.csv.gz'
        pred=pd.read_csv(out/'progress'/name)
        assert pred.pair_id.equals(hrs.pair_id) and pred.prob.between(0,1).all()
        np.testing.assert_allclose([r.AUROC,r.AUPRC],[roc_auc_score(y,pred.prob,sample_weight=w),
                                average_precision_score(y,pred.prob,sample_weight=w)],rtol=1e-12)
    winner=scores.loc[scores.loc[~reference,'AUROC'].idxmax()]
    assert winner.learner==selection['winner'] and json.loads(winner.params)==selection['params']
    frame=pd.read_csv(out/'nlsy_predictions.csv')
    pd.testing.assert_frame_equal(frame[idcols],nlsy[idcols])
    assert len(frame)==2305 and frame.pair_id.is_unique
    for prob,decision,cut in [('S_prob','predicted_impaired',selection['threshold']),
                      ('reference_prob','reference_impaired',selection['reference']['threshold'])]:
        assert frame[prob].between(0,1).all() and frame[decision].eq(frame[prob].ge(cut)).all()
    assert (out/'classifiers.joblib').stat().st_size>0
    report={'status':'verified','settings_with_complete_oof':len(scores),'hrs_pairs':len(hrs),
            'nlsy_predictions':len(frame),'winner':selection['winner'],'hrs_oof_auroc':float(winner.AUROC),
            'hrs_oof_auprc':float(winner.AUPRC),'nlsy_performance_evaluated':False}
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    destination=out.parent/'method1_local_results.zip'
    pending=destination.with_suffix('.partial')
    with ZipFile(pending,'w') as z:
        for p in [out/i for i in ('selection.json','hrs_cv_results.csv','nlsy_predictions.csv','verification.json','run_contract.json')]+sorted((out/'progress').glob('*')):
            if p.is_file():
                z.write(p,p.relative_to(out),compress_type=ZIP_STORED if p.suffix=='.gz' else ZIP_DEFLATED)
    with ZipFile(pending) as z:assert z.testzip() is None
    pending.replace(destination)
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=m.ROOT/'runs/cls/method1_local')
    verify(parser.parse_args().out)
