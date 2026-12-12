"""Exploratory leave-one-sequence-out router on TRSR-01 annotated-frame cache.
Not a deployed policy: missing XML frames omitted from budget clock.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn
FEATURES=['count','car_count','bus_count','low_conf_count','mean_conf','min_conf','q25_conf','median_area','small_fraction','brightness','contrast','blur','count_change','frame_difference']
HASH='e253c9346cf40fbafa56235e9036d17ac1cb968889d7632b3d2d49fd1c480acc'
SEQ={'MVI_20034':800,'MVI_20065':1200,'MVI_39931':1082,'MVI_40131':1645,'MVI_40152':1746}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def write(p,o):
    with p.open('x',encoding='utf8') as f: json.dump(o,f,indent=2,allow_nan=False)
def select(scores,threshold):
    chosen=np.zeros(len(scores),dtype=bool); n=0
    for i,s in enumerate(scores):
        if n<(i+1)//5 and s>=threshold:
            chosen[i]=True;n+=1
    return chosen

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    require(sha(a.csv)==HASH,'Input CSV fingerprint mismatch')
    d=pd.read_csv(a.csv).sort_values(['sequence','frame']).reset_index(drop=True)
    require(d.groupby('sequence').size().to_dict()==SEQ and not d.duplicated(['sequence','frame']).any(),'Population mismatch')
    require(np.isfinite(d[FEATURES+['utility','low_error','high_error']]).all().all(),'Nonfinite data')
    require(np.array_equal(d.utility,d.low_error-d.high_error),'Utility mismatch')
    require(np.array_equal(d.low_error,abs(d.low_count-d["gt"])) and np.array_equal(d.high_error,abs(d.high_count-d["gt"])),'Error mismatch')
    require(select(np.ones(11),0).sum()==2 and not select(np.zeros(11),1).any(),'Budget test failed')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    write(a.output_dir/'protocol.json',{'stage':'TRSR-02 exploratory LOSO','features':FEATURES,'budget':.2,'threshold':'80th percentile of training scores; learned scores also require nonnegative predicted utility','clock':'annotated frames only, not deployed','models':{'ridge':'StandardScaler + Ridge(alpha=10)','hgb':'HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,random_state=42)'},'csv_sha256':HASH,'runner_sha256':sha(__file__),'sklearn':sklearn.__version__})
    rows=[]; folds=[]
    for seq in SEQ:
        tr=d[d.sequence!=seq]; te=d[d.sequence==seq]; x=tr[FEATURES]; z=te[FEATURES]; y=tr.utility
        models={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)), 'hgb':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,random_state=42)}
        scores={'confidence':(-tr.mean_conf.to_numpy(),-te.mean_conf.to_numpy()),'small_objects':(tr.small_fraction.to_numpy(),te.small_fraction.to_numpy()),'motion':(tr.frame_difference.to_numpy(),te.frame_difference.to_numpy())}
        for name,m in models.items():
            m.fit(x,y); scores[name]=(m.predict(x),m.predict(z))
        u=te.utility.to_numpy(); low=te.low_error.to_numpy(); n=len(te); k=n//5
        choices={'always_low':np.zeros(n,bool),'always_high':np.ones(n,bool),'periodic':np.arange(1,n+1)%5==0}
        oracle=np.zeros(n,bool); ids=np.argsort(-u,kind='stable')[:k];oracle[ids[u[ids]>0]]=True;choices['oracle']=oracle
        for name,(train,test) in scores.items():
            threshold=float(np.quantile(train,.8)); threshold=max(0.,threshold) if name in models else threshold
            choices[name]=select(test,threshold)
        # Exact rate-matched offline random control for each policy, expectation over uniform subsets.
        for name,s in choices.items():
            err=low-u*s; r=int(s.sum()); random_mae=float(low.mean()-r/n*u.mean())
            folds.append(dict(sequence=seq,method=name,n=n,selected=r,mae=float(err.mean()),gain=float((u*s).sum()),random_same_rate_mae=random_mae,selected_positive=int((s&(u>0)).sum())))
            for frame,flag,e in zip(te.frame,s,err): rows.append((seq,int(frame),name,int(flag),float(e)))
    f=pd.DataFrame(folds); out={}
    for name,g in f.groupby('method'):
        n=g.n.sum(); out[name]={'mae':float((g.mae*g.n).sum()/n),'rate':float(g.selected.sum()/n),'gain':float(g.gain.sum()),'random_same_rate_mae':float((g.random_same_rate_mae*g.n).sum()/n),'selected':int(g.selected.sum())}
    base=out['always_low']['mae']
    for v in out.values(): v['relative_reduction']=(base-v['mae'])/base
    f.to_csv(a.output_dir/'fold_metrics.csv',index=False);pd.DataFrame(rows,columns=['sequence','frame','method','selected','error']).to_csv(a.output_dir/'decisions.csv',index=False)
    result={'status':'EXPLORATORY_LOSO_COMPLETE','pooled':out,'folds':folds,'limitation':'All five exposed sequences; annotated-frame clock only; no actual deployment or independent validation. Random control expectation, not a causal matched schedule.'}
    write(a.output_dir/'router_summary.json',result);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
