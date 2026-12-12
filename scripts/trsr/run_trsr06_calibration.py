"""Exploratory development-only ROI count calibration. Fixed TRSR04 group folds."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
T=[10,15,20,25,30,40,50,60,70,80,90]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(x,m):
    if not x: raise RuntimeError(m)
def main():
    p=argparse.ArgumentParser()
    for k in ['roi','metrics','protocol','output']: p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();check(sha(a.roi)=='759c5bdc9ad59f7f916fa73648f80ec990a9f28694ee98f8d48e40d0b07162cc','ROI hash');check(sha(a.metrics)=='b23ae432dcd6bea3ed6ec591e91d5516505143923073ae14a17a747fd2844ec7','metrics hash')
    r=pd.read_csv(a.roi);m=pd.read_csv(a.metrics);check(len(r)==54864 and len(m)==53519,'coverage');check(not r.duplicated(['sequence','frame']).any(),'duplicates');x=m[['sequence','frame','gt','low_count']].merge(r,on=['sequence','frame'],validate='one_to_one');check(len(x)==len(m) and (x.low_count==x.roi_count).all(),'parity');x['group']=x.sequence.str.extract(r'MVI_(\d{3})')[0];check(len(x.group.unique())==11,'groups');check(np.isfinite(r.select_dtypes('number')).all().all(),'finite')
    cols=[f'roi_{c}_ge_{t}' for c in ['car','bus'] for t in T];Z=x[cols].to_numpy(float);check((np.diff(Z[:,:11],axis=1)<=0).all() and (np.diff(Z[:,11:],axis=1)<=0).all(),'monotonic cumulative counts');F=['roi_count','roi_car','roi_bus','roi_low_conf','roi_mean_conf','roi_q25_conf','roi_median_area_px','roi_count_change','roi_soft_count']+cols
    splits=json.loads(a.protocol.read_text())['splits'];check(sorted(g for s in splits for g in s['test'])==sorted(x.group.unique()),'test coverage');a.output.mkdir(parents=True,exist_ok=False)
    proto=dict(stage='TRSR06 exploratory development',inputs={str(k.name):sha(k) for k in [a.roi,a.metrics,a.protocol]},runner_sha256=sha(__file__),splits=splits,thresholds=T,features=F,primary='class_monotone',rounding='np.rint then nonnegative',constraint='nonnegative confidence increments; free intercept; ridge penalty 10 on increments, not intercept',gate=dict(relative_baseline=.10,relative_affine=.05,groups_improved=8),bootstrap=dict(seed=42,reps=10000,unit='identifier prefix proxy group'),note='No test access; post-pivot exploratory; thresholds selected on calibration only; ROI configured using static benchmark metadata')
    (a.output/'protocol.json').write_text(json.dumps(proto,indent=2));rows=[];weights=[];predrows=[]
    y=x['gt'].to_numpy(float);base=x.roi_count.to_numpy(float)
    for s in splits:
        check(not(set(s['fit'])&set(s['test']) or set(s['fit'])&set(s['calibration']) or set(s['test'])&set(s['calibration'])),'split overlap');tr=x.group.isin(s['fit']).to_numpy();ca=x.group.isin(s['calibration']).to_numpy();te=x.group.isin(s['test']).to_numpy();pr={'fixed':base[te], 'soft':x.roi_soft_count.to_numpy()[te], 'median':base[te]+np.median(y[tr]-base[tr])}
        best=min(T,key=lambda t:np.abs(x[f'roi_n_ge_{t}'].to_numpy()[ca]-y[ca]).mean());pr['threshold']=x[f'roi_n_ge_{best}'].to_numpy()[te]
        for name,features in [('affine',['roi_count']),('ridge_multi',F)]:
            model=make_pipeline(StandardScaler(),Ridge(alpha=10));model.fit(x.loc[tr,features],y[tr]-base[tr]);pr[name]=base[te]+model.predict(x.loc[te,features])
        model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,random_state=42);model.fit(x.loc[tr,F],y[tr]-base[tr]);pr['hgb']=base[te]+model.predict(x.loc[te,F])
        for name,z in [('class_monotone',Z),('shared_monotone',Z[:,:11]+Z[:,11:])]:
            design=np.column_stack([np.ones(len(z)),z]);n=design.shape[1];reg=np.eye(n)*np.sqrt(10);reg[0,0]=0;sol=lsq_linear(np.vstack([design[tr],reg]),np.r_[y[tr],np.zeros(n)],bounds=(np.r_[-np.inf,np.zeros(n-1)],np.full(n,np.inf)),tol=1e-9);check(sol.success,'solver');pr[name]=design[te]@sol.x;weights.append(dict(fold=s['fold'],method=name,intercept=float(sol.x[0]),increments=sol.x[1:].tolist(),threshold=best))
        for name,v in pr.items():
            pred=np.maximum(0,np.rint(v));err=pred-y[te];d=x.loc[te,['sequence','frame','group']].copy();d['method']=name;d['prediction']=pred;d['gt']=y[te];d['error']=abs(err);d['bias']=err;d['sq']=err**2;predrows.append(d);g=d.groupby(['group','sequence']).agg(n=('error','size'),error_sum=('error','sum'),bias_sum=('bias','sum'),sq_sum=('sq','sum')).reset_index();g['method']=name;g['fold']=s['fold'];rows.append(g)
        print('fold',s['fold'],'complete',flush=True)
    df=pd.concat(rows,ignore_index=True);df.to_csv(a.output/'sequence_metrics.csv',index=False);pd.concat(predrows).to_csv(a.output/'predictions.csv',index=False);(a.output/'weights.json').write_text(json.dumps(weights,indent=2));g=df.groupby(['method','group'])[['n','error_sum','bias_sum','sq_sum']].sum();b=g.loc['fixed'];af=g.loc['affine'];rng=np.random.default_rng(42);idx=rng.integers(0,len(b),(10000,len(b)));results={}
    for name in df.method.unique():
        v=g.loc[name].reindex(b.index);n=v.n.sum();mae=v.error_sum.sum()/n;diff=(b.error_sum-v.error_sum).to_numpy();diffaf=(af.error_sum-v.error_sum).to_numpy();den=b.n.to_numpy()[idx].sum(1);results[name]=dict(mae=float(mae),bias=float(v.bias_sum.sum()/n),rmse=float(np.sqrt(v.sq_sum.sum()/n)),relative_baseline=float(1-mae/(b.error_sum.sum()/n)),relative_affine=float(1-mae/(af.error_sum.sum()/n)),groups_improved=int((diff>0).sum()),groups_improved_vs_affine=int((diffaf>0).sum()),ci_vs_baseline=np.quantile(diff[idx].sum(1)/den,[.025,.975]).tolist(),ci_vs_affine=np.quantile(diffaf[idx].sum(1)/den,[.025,.975]).tolist())
    v=results['class_monotone'];gate=bool(v['relative_baseline']>=.10 and v['relative_affine']>=.05 and v['groups_improved']>=8);out=dict(status='TRSR06_DEVELOPMENT_COMPLETE',n=len(x),results=results,gate_pass=gate,independent_test_access=False);(a.output/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
