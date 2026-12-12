"""Development-only identical-feature unconstrained ridge; free intercept, penalty 10."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
T=[10,15,20,25,30,40,50,60,70,80,90]
COLS=[f'roi_{c}_ge_{t}' for c in ['car','bus'] for t in T]
H={'roi':'759c5bdc9ad59f7f916fa73648f80ec990a9f28694ee98f8d48e40d0b07162cc','metrics':'b23ae432dcd6bea3ed6ec591e91d5516505143923073ae14a17a747fd2844ec7','protocol':'e1272b265f92387260b1ed4bfe17cab5fd958b4333566fda502ce587b14d6f56','predictions':'d06b566c8d6031f13fcc003510c173eecc12caac11d45f086b24c223c44cc05b'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def fit(z,y):
    a=np.column_stack([np.ones(len(z)),z]); reg=np.eye(a.shape[1])*np.sqrt(10);reg[0,0]=0
    return np.linalg.lstsq(np.vstack([a,reg]),np.r_[y,np.zeros(a.shape[1])],rcond=None)[0]
def main():
    p=argparse.ArgumentParser()
    for k in [*H,'output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    for k,h in H.items():check(sha(getattr(a,k))==h,'Input fingerprint '+k)
    x=pd.read_csv(a.metrics)[['sequence','frame','gt','low_count']].merge(pd.read_csv(a.roi),on=['sequence','frame'],validate='one_to_one');check(len(x)==53519 and (x.low_count==x.roi_count).all(),'Count parity')
    x['group']=x.sequence.str[4:7];z=x[COLS].to_numpy(float);y=x['gt'].to_numpy(float);check(np.isfinite(z).all(),'Nonfinite')
    pred=np.full(len(x),np.nan);folds=json.loads(a.protocol.read_text())['splits'];ws=[]
    for s in folds:
        tr=x.group.isin(s['fit']).to_numpy();te=x.group.isin(s['test']).to_numpy();check(not (tr&te).any() and np.isnan(pred[te]).all(),'Overlap');w=fit(z[tr],y[tr]);pred[te]=np.maximum(0,np.rint(w[0]+z[te]@w[1:]));ws.append({'fold':s['fold'],'intercept':float(w[0]),'increments':w[1:].tolist()})
    check(np.isfinite(pred).all(),'Coverage');p0=pd.read_csv(a.predictions);p0=p0[p0.method=='class_monotone'][['sequence','frame','prediction','gt']].rename(columns={'prediction':'monotone','gt':'ref_gt'});d=x[['sequence','frame','group','gt','roi_count']].copy();d['unconstrained']=pred;d=d.merge(p0,on=['sequence','frame'],validate='one_to_one');check(len(d)==len(x) and (d['gt']==d.ref_gt).all(),'Reference parity');d['unconstrained_error']=abs(d.unconstrained-d['gt']);d['monotone_error']=abs(d.monotone-d['gt']);d['fixed_error']=abs(d.roi_count-d['gt']);g=d.groupby('group').agg(n=('gt','size'),unconstrained=('unconstrained_error','sum'),monotone=('monotone_error','sum'),fixed=('fixed_error','sum'));rng=np.random.default_rng(42);ix=rng.integers(0,len(g),(10000,len(g)));delta=(g.unconstrained-g.monotone).to_numpy();ci=np.quantile(delta[ix].sum(1)/g.n.to_numpy()[ix].sum(1),[.025,.975]);w=fit(z,y);training=np.maximum(0,np.rint(w[0]+z@w[1:]));out=a.output;out.mkdir(exist_ok=False,parents=True);d.to_csv(out/'predictions.csv',index=False);g.to_csv(out/'group_metrics.csv');(out/'weights.json').write_text(json.dumps({'features':COLS,'intercept':float(w[0]),'increments':w[1:].tolist(),'fold_weights':ws},indent=2));summary={'status':'A2_DEVELOPMENT_COMPLETE','n':len(d),'unconstrained_mae':float(d.unconstrained_error.mean()),'monotone_mae':float(d.monotone_error.mean()),'unconstrained_rmse':float(np.sqrt(np.mean((d.unconstrained-d['gt'])**2))),'unconstrained_bias':float(np.mean(d.unconstrained-d['gt'])),'monotone_advantage_ci95':ci.tolist(),'groups_monotone_better':int((delta>0).sum()),'unconstrained_training_mae':float(np.mean(abs(training-y))),'unconstrained_negative_increments':int((w[1:]<0).sum()),'inputs':H,'runner_sha256':sha(__file__),'independent_test_access':False};(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
