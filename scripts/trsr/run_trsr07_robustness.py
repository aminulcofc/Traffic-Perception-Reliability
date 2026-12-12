"""Exploratory development-only robustness check. No final test access."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rounded(x): return np.maximum(0,np.rint(x))
def main():
 p=argparse.ArgumentParser()
 for k in ['roi','metrics','previous','output']:p.add_argument('--'+k,type=Path,required=True)
 a=p.parse_args(); assert sha(a.roi)=='759c5bdc9ad59f7f916fa73648f80ec990a9f28694ee98f8d48e40d0b07162cc';assert sha(a.metrics)=='b23ae432dcd6bea3ed6ec591e91d5516505143923073ae14a17a747fd2844ec7'
 r=pd.read_csv(a.roi);m=pd.read_csv(a.metrics); x=m[['sequence','frame','gt','low_count']].merge(r,on=['sequence','frame'],validate='one_to_one');assert len(x)==53519 and (x.low_count==x.roi_count).all();x['group']=x.sequence.str.extract(r'MVI_(\d{3})')[0];g=x.group.to_numpy();y=x['gt'].to_numpy();b=x.roi_count.to_numpy();proto=json.loads((a.previous/'protocol.json').read_text());weights=json.loads((a.previous/'weights.json').read_text());old=pd.read_csv(a.previous/'predictions.csv'); old=old.pivot(index=['sequence','frame'],columns='method',values='prediction').reindex(pd.MultiIndex.from_frame(x[['sequence','frame']]));assert not old.isna().any().any()
 Z=x[[f'roi_{c}_ge_{t}' for c in ['car','bus'] for t in proto['thresholds']]].to_numpy(float)
 # Compact label-free support features; no group ID or annotation information.
 F=np.column_stack([np.log1p(b),np.log1p(x.roi_low_conf),x.roi_bus/np.maximum(b,1),x.roi_mean_conf,x.roi_q25_conf,np.log1p(x.roi_median_area_px)])
 a.output.mkdir(parents=True,exist_ok=False); protocol=dict(stage='TRSR07 exploratory after TRSR06',inputs={str(k):sha(k) for k in [a.roi,a.metrics,a.previous/'protocol.json',a.previous/'weights.json',a.previous/'predictions.csv']},runner_sha256=sha(__file__),splits=proto['splits'],support='LedoitWolf Mahalanobis distance on six transformed ROI features; scaler/covariance fit groups only; 95th percentile fit distance',gate='min(1, cutoff/distance), distance is squared Mahalanobis',calibration='choose lambda from 0,.25,.5,.75,1 minimizing equal-group MAE on calibration groups subject to no calibration group worsening by more than 0.1 count/frame; tie smaller lambda',primary='support_guard',comparators=['fixed','class_monotone','hgb','ridge_multi','affine','constant_shrink','support_only'],note='All development exposed; not a formal risk guarantee. Annotation-filtered regions assumed configured. No additional detector inference. No model selection on outer held-out labels within fold.')
 (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)); rows=[]; folds=[]
 for s in proto['splits']:
  tr=np.isin(g,s['fit']);ca=np.isin(g,s['calibration']);te=np.isin(g,s['test']);assert not ((tr&ca)|(tr&te)|(ca&te)).any()
  w=next(w for w in weights if w['fold']==s['fold'] and w['method']=='class_monotone'); pred=w['intercept']+Z@np.array(w['increments']);assert np.array_equal(rounded(pred[te]),old.class_monotone.to_numpy()[te])
  scaler=StandardScaler().fit(F[tr]); f=scaler.transform(F);cov=LedoitWolf().fit(f[tr]);dist=cov.mahalanobis(f); cutoff=np.quantile(dist[tr],.95);support=np.minimum(1,cutoff/np.maximum(dist,1e-12))
  def choose(mult):
   scores=[]
   for lam in [0,.25,.5,.75,1]:
    z=rounded(b+lam*mult*(pred-b));ds=[np.mean(np.abs(z[ca&(g==k)]-y[ca&(g==k)]))-np.mean(np.abs(b[ca&(g==k)]-y[ca&(g==k)])) for k in s['calibration']];scores.append((lam,float(np.mean(ds)),float(max(ds))))
   return min((v for v in scores if v[2]<=.1),key=lambda v:(v[1],v[0]))[0],scores
  l0,c0=choose(np.ones(len(x)));l1,c1=choose(support); folds.append(dict(fold=s['fold'],cutoff=float(cutoff),constant_lambda=l0,support_lambda=l1,constant_calibration=c0,support_calibration=c1));d=x.loc[te,['sequence','frame','group','gt']].copy();d['distance']=dist[te];d['support']=support[te];d['lambda']=l1*support[te];
  for name in ['fixed','class_monotone','hgb','ridge_multi','affine','shared_monotone','threshold','soft']:d[name]=old[name].to_numpy()[te]
  d['constant_shrink']=rounded(b+l0*(pred-b))[te];d['support_only']=rounded(b+support*(pred-b))[te];d['support_guard']=rounded(b+l1*support*(pred-b))[te];rows.append(d);print('fold',s['fold'],'lambda',l0,l1,flush=True)
 d=pd.concat(rows,ignore_index=True);d.to_csv(a.output/'predictions.csv',index=False); methods=['fixed','class_monotone','hgb','ridge_multi','affine','shared_monotone','threshold','soft','constant_shrink','support_only','support_guard'];out={}; group=[]
 for k in methods:
  e=d[k]-d['gt']; h=d.assign(err=abs(e),sq=e**2,bias=e).groupby('group').agg(n=('err','size'),error_sum=('err','sum'),bias_sum=('bias','sum'));h['method']=k;group.append(h.reset_index());out[k]=dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),bias=float(e.mean()))
 h=pd.concat(group);h.to_csv(a.output/'group_metrics.csv',index=False);base=h[h.method=='fixed'].set_index('group');rng=np.random.default_rng(42);idx=rng.integers(0,len(base),(10000,len(base)));den=base.n.to_numpy()[idx].sum(1)
 for k in methods:
  v=h[h.method==k].set_index('group').reindex(base.index);diff=(base.error_sum-v.error_sum).to_numpy();out[k].update(relative_improvement=1-out[k]['mae']/out['fixed']['mae'],groups_improved=int((diff>0).sum()),worst_group_delta=float((-diff/base.n.to_numpy()).max()),ci=np.quantile(diff[idx].sum(1)/den,[.025,.975]).tolist())
 diag=d.groupby('group').agg(n=('gt','size'),gt_mean=('gt','mean'),base_mean=('fixed','mean'),cal_mean=('class_monotone','mean'),distance_mean=('distance','mean'),support_mean=('support','mean'),lambda_mean=('lambda','mean')).reset_index();diag.to_csv(a.output/'diagnostics.csv',index=False);(a.output/'folds.json').write_text(json.dumps(folds,indent=2));(a.output/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));print(diag.to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(limits=2):main()
