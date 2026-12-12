import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
F=['count','car_count','bus_count','low_conf_count','mean_conf','min_conf','q25_conf','median_area','small_fraction','brightness','contrast','blur','count_change','frame_difference']
H=['454b2f6ab23d1761556ec5d431d263f67a416c9747d16537c703dceb1cbe311a','b23ae432dcd6bea3ed6ec591e91d5516505143923073ae14a17a747fd2844ec7','7a77919cabaaa3c51c51e64e1e23284b8efe413136d36ff7efacbf7f0f158bf5']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def save(p,o):
    with p.open('x',encoding='utf8') as f: json.dump(o,f,indent=2,allow_nan=False)
def select(s,t,b):
    a=np.zeros(len(s),bool); n=0
    for i,v in enumerate(s):
        if n<(i+1)*b//100 and v>=t: a[i]=True;n+=1
    check(np.all(a.cumsum()<=np.arange(1,len(s)+1)*b//100),'budget');return a
def models(): return {'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)),'hgb':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,random_state=42)}
def main():
    p=argparse.ArgumentParser()
    for k in ['summary','metrics','features','output-dir']: p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();check([sha(k) for k in [a.summary,a.metrics,a.features]]==H,'input hashes')
    summary=json.loads(a.summary.read_text()); d=pd.read_csv(a.metrics);x=pd.read_csv(a.features).sort_values(['sequence','frame']).reset_index(drop=True);keys=['sequence','frame']
    check(len(d)==53519 and len(x)==54864 and x.sequence.nunique()==40,'population')
    check(x.groupby('sequence').size().to_dict()=={r['sequence']:r['processed'] for r in summary['per_sequence']},'stream counts')
    check(d.groupby('sequence').size().to_dict()=={r['sequence']:r['evaluated'] for r in summary['per_sequence']},'eval counts')
    for _,s in x.groupby('sequence'): check(np.array_equal(s.frame,np.arange(1,len(s)+1)),'frame order')
    check(np.isfinite(x[F]).all().all() and np.isfinite(d[F+['gt','low_error','high_error','utility']]).all().all(),'nonfinite')
    check(np.array_equal(d.low_error,abs(d.low_count-d['gt'])) and np.array_equal(d.high_error,abs(d.high_count-d['gt'])) and np.array_equal(d.utility,d.low_error-d.high_error),'target')
    m=d.merge(x,on=keys,validate='one_to_one',suffixes=('','_all'));check(len(m)==len(d) and all(np.allclose(m[f],m[f+'_all'],rtol=1e-10,atol=1e-12) for f in F),'feature parity')
    x=x.merge(d[keys+['gt','low_error','high_error','utility']],on=keys,how='left',validate='one_to_one');x['group']=x.sequence.str.extract(r'MVI_(\d{3})')[0];check(x.group.notna().all(),'group')
    check(select(np.ones(11),0,20).sum()==2,'synthetic budget')
    splits=[]
    for fold,(tr,te) in enumerate(GroupKFold(5).split(x,groups=x.group)):
        tg=sorted(x.iloc[tr].group.unique());cg=sorted(np.random.default_rng(42+fold).choice(tg,2,replace=False).tolist());splits.append(dict(fold=fold,fit=sorted(set(tg)-set(cg)),calibration=cg,test=sorted(x.iloc[te].group.unique())))
    out=a.output_dir;out.mkdir(parents=True,exist_ok=False)
    save(out/'protocol.json',dict(stage='TRSR04 exploratory',input_hashes=H,runner_hash=sha(__file__),features=F,splits=splits,grouping='first three digits, unverified camera proxy',budgets=[10,20,30],primary='ridge at 20%',models='Ridge alpha 10; HGB 100 iterations 15 leaves min leaf 40 L2 1 seed42',threshold='calibration quantile; utility minimum zero',random='retrospective exact expected uniform rate-matched control',fallback='parallel exploratory residual count regression, no independent validation',sklearn=sklearn.__version__))
    rows=[]; decisions=[]; fallback=[]
    for sp in splits:
        fit=x[x.group.isin(sp['fit']) & x['gt'].notna()];cal=x[x.group.isin(sp['calibration'])];test=x[x.group.isin(sp['test'])].copy()
        scores={'confidence':(-cal.mean_conf.to_numpy(),-test.mean_conf.to_numpy()),'motion':(cal.frame_difference.to_numpy(),test.frame_difference.to_numpy()),'small_objects':(cal.small_fraction.to_numpy(),test.small_fraction.to_numpy())}
        for name,model in models().items():
            model.fit(fit[F],fit.utility);scores[name]=(model.predict(cal[F]),model.predict(test[F]))
        model=models()['ridge'].fit(fit[F],fit.low_error);scores['failure_ridge']=(model.predict(cal[F]),model.predict(test[F]))
        for b in [10,20,30]:
            for seq,part in test.groupby('sequence'):
                idx=test.index.get_indexer(part.index);v=part['gt'].notna().to_numpy();u=part.utility.fillna(0).to_numpy();low=part.low_error.fillna(0).to_numpy();n=len(part);k=n*b//100
                oracle=np.zeros(n,bool);ids=np.argsort(-u,kind='stable')[:k];oracle[ids[u[ids]>0]]=True
                choices={'always_low':np.zeros(n,bool),'always_high':np.ones(n,bool),'periodic':np.diff(np.arange(n+1)*b//100)>0,'oracle':oracle}
                for name,(cs,ts) in scores.items():
                    t=float(np.quantile(cs,1-b/100));t=max(0,t) if name in ['ridge','hgb'] else t;choices[name]=select(ts[idx],t,b)
                for name,s in choices.items():
                    r=int(s.sum());gain=float((s*u).sum());rows.append(dict(fold=sp['fold'],sequence=seq,group=part.group.iloc[0],budget=b,method=name,processed=n,evaluated=int(v.sum()),selected=r,selected_eval=int((s&v).sum()),error_sum=float(low.sum()-gain),gain=gain,random_error_sum=float(low.sum()-r/n*u.sum())))
                    if b==20: decisions.append(pd.DataFrame(dict(sequence=seq,frame=part.frame,method=name,selected=s.astype(int))))
        residual=fit['gt']-fit['count'];preds={'raw_count':test['count'].to_numpy(),'raw_plus_median':test['count'].to_numpy()+np.median(residual)}
        for name,model in models().items():
            model.fit(fit[F],residual);preds[name]=test['count'].to_numpy()+model.predict(test[F])
        for name,pred in preds.items():
            pred=np.maximum(0,np.rint(pred))
            for seq,part in test.groupby('sequence'):
                idx=test.index.get_indexer(part.index);v=part['gt'].notna().to_numpy();err=pred[idx][v]-part['gt'].to_numpy()[v];fallback.append(dict(fold=sp['fold'],group=part.group.iloc[0],sequence=seq,method=name,evaluated=int(v.sum()),error_sum=float(abs(err).sum()),bias_sum=float(err.sum()),squared_error_sum=float((err**2).sum()),filtered_low_error_sum=float(part.low_error.sum())))
        print('Fold',sp['fold'],'complete',flush=True)
    r=pd.DataFrame(rows);r.to_csv(out/'sequence_metrics.csv',index=False);pd.concat(decisions,ignore_index=True).to_csv(out/'decisions_20pct.csv',index=False); pooled={}
    for b,g in r.groupby('budget'):
        base=g[g.method=='always_low'].error_sum.sum()/53519;pooled[str(b)]={}
        for name,h in g.groupby('method'):
            mae=h.error_sum.sum()/h.evaluated.sum();pooled[str(b)][name]=dict(mae=float(mae),rate=float(h.selected.sum()/h.processed.sum()),relative_reduction=float((base-mae)/base),random_same_rate_mae=float(h.random_error_sum.sum()/h.evaluated.sum()),positive_groups=int((h.groupby('group').gain.sum()>0).sum()))
    f=pd.DataFrame(fallback);f.to_csv(out/'count_fallback_sequence_metrics.csv',index=False);fp={}
    for name,h in f.groupby('method'):
        n=h.evaluated.sum();fp[name]=dict(mae=float(h.error_sum.sum()/n),rmse=float(np.sqrt(h.squared_error_sum.sum()/n)),bias=float(h.bias_sum.sum()/n),filtered_low_mae=float(h.filtered_low_error_sum.sum()/n),groups_better_than_filtered_low=int((h.groupby('group').error_sum.sum()<h.groupby('group').filtered_low_error_sum.sum()).sum()))
    save(out/'summary.json',dict(status='TRSR_04_COMPLETE',processed=len(x),evaluated=len(d),groups=sorted(x.group.unique()),pooled=pooled,fallback=fp,limitations='Exposed development; group proxy; no deployment, tracking or independent test; fallback predicts benchmark eligible counts from raw features without verified deployment ROI.'))
if __name__=='__main__':
    with threadpool_limits(limits=2): main()
