from pathlib import Path
import json, hashlib, numpy as np, pandas as pd
import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
out=Path(sys.argv[2]) if len(sys.argv)>2 else root/'FRC01_results';out.mkdir(exist_ok=False)
def load(n):return json.loads((root/n).read_text())
def sha(n):return hashlib.sha256((root/n).read_bytes()).hexdigest()
s12=load('summary(4).json');s13=load('summary(5).json');s09=load('summary(1).json');s10=load('summary(2).json');s11=load('summary(3).json')
for f,h in [('frame_runtime.csv',s13['frame_runtime_sha256']),('trial_metrics.csv',s13['trial_metrics_sha256']),('frame_metrics(2).csv',s09['frame_metrics_sha256'])]:assert sha(f)==h,(f,'hash mismatch')
frames={m:pd.read_csv(root/f'{m}_frame_metrics.csv') for m in s12['models']}
key=['sequence','frame'];a,b=[frames[m].sort_values(key).reset_index(drop=True) for m in ['YOLO11s','YOLOv8s']];assert a[key+['gt']].equals(b[key+['gt']]);assert len(a)==56167 and a['gt'].sum()==620340 and not a.duplicated(key).any()
comparisons=[];seqs=[]
def compare(name,df,base,new):
 d=pd.DataFrame({'sequence':df.sequence,'base':abs(base-df['gt']),'new':abs(new-df['gt'])})
 d['delta']=d.base-d.new;d['n']=1;d['group']=d.sequence.str[4:7];r={'comparison':name,'base_mae':float(d.base.mean()),'new_mae':float(d.new.mean()),'gain':float(d.delta.mean()),'relative_gain_pct':float(100*d.delta.mean()/d.base.mean())}
 for cluster in ['sequence','group']:
  g=d.groupby(cluster)[['delta','n']].sum();v=g.to_numpy();rng=np.random.default_rng(42);samples=v[rng.integers(0,len(v),size=(10000,len(v)))].sum(axis=1);q=samples[:,0]/samples[:,1];r[cluster+'_ci95']=np.quantile(q,[.025,.975]).tolist();r[cluster+'_ci975']=np.quantile(q,[.0125,.9875]).tolist();r[cluster+'_improved']=int((g.delta>0).sum());r[cluster+'_total']=len(g)
  if cluster=='sequence':
   for idx,row in g.iterrows():seqs.append({'comparison':name,'sequence':idx,'frames':int(row.n),'gain':row.delta/row.n})
 comparisons.append(r)
for m,d in frames.items():
 assert not d.duplicated(key).any() and len(d)==56167 and d.sequence.nunique()==40
 for k in ['fixed','tracked']:
  e=d[k]-d['gt'];v=s12['models'][m]['count'][k];assert np.allclose([abs(e).mean(),np.sqrt((e**2).mean()),e.mean()],[v['mae'],v['rmse'],v['bias']],atol=1e-12)
 compare(m+' tracked vs direct',d,d.fixed,d.tracked)
compare('YOLOv8s vs YOLO11s tracked',a,a.tracked,b.tracked)
compare('YOLOv8s vs YOLO11s direct',a,a.fixed,b.fixed)
for m,f,s in [('YOLO11s','frame_metrics(2).csv',s09['metrics']),('YOLOv8s','test_frame_metrics.csv',s10['secondary_test']['metrics'])]:
 d=pd.read_csv(root/f).sort_values(key).reset_index(drop=True);assert d[key+['gt','fixed']].equals((a if m=='YOLO11s' else b)[key+['gt','fixed']]);
 for k,v in s.items():
  e=d[k]-d['gt'];assert np.allclose([abs(e).mean(),np.sqrt((e**2).mean()),e.mean()],[v['mae'],v['rmse'],v['bias']],atol=1e-12)
 compare(m+' monotonic vs direct',d,d.fixed,d.class_monotone)
r=pd.read_csv(root/'frame_runtime.csv');assert len(r)==10800 and not r.duplicated(['model','mode','trial','sequence','frame']).any();assert (r.groupby(['model','mode','trial','sequence']).size()==300).all();rows=[]
for (m,mode),d in r.groupby(['model','mode']):
 v=s13['models'][m][mode];t=d.total_ms;assert np.allclose([1000/t.mean(),t.mean(),*np.quantile(t,[.5,.95,.99]),(t>40).mean(),(t>50).mean()],[v[k] for k in ['fps','mean_ms','p50_ms','p95_ms','p99_ms','miss_40ms','miss_50ms']],atol=1e-10)
 ac=s12['models'][m];c=ac['count']['tracked' if mode=='tracked' else 'fixed'];rows.append({'model':m,'mode':mode,'map50':ac['detection']['map50'],'map50_95':ac['detection']['map50_95'],'HOTA':ac['tracking_overall']['HOTA_mean'] if mode=='tracked' else None,'MOTA':ac['tracking_overall']['MOTA'] if mode=='tracked' else None,'IDF1':ac['tracking_overall']['IDF1'] if mode=='tracked' else None,**c,**{k:v[k] for k in ['fps','mean_ms','p95_ms','p99_ms','miss_40ms','miss_50ms']}})
pd.DataFrame(rows).to_csv(out/'integrated_results.csv',index=False);pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False);pd.DataFrame(seqs).to_csv(out/'sequence_effects.csv',index=False)
# diagnostic totals from disjoint sequence rows
st=pd.read_csv(root/'strata_metrics.csv');diag=[]
for (m,p),d in st[st.stratum=='sequence'].groupby(['model','phase']):
 v=s11['populations'][m+'_'+p];assert d.frames.sum()==v['frames'];
 for c in ['frozen','raw','symmetric','car','bus']:
  z=v[c];assert all(d[c+'_'+k].sum()==z[k] for k in ['tp','fp','fn']);assert np.isclose(np.average(d[c+'_mae'],weights=d.frames),z['mae']);assert np.isclose((z['fp']-z['fn'])/v['frames'],z['bias'])
 diag.append({'population':m+'_'+p,**v['frozen'],'symmetric_bias':v['symmetric']['bias'],'mean_gt':v['mean_gt']})
pd.DataFrame(diag).to_csv(out/'diagnostic_summary.csv',index=False)
files=['summary(1).json','summary(2).json','summary(3).json','summary(4).json','summary(5).json','frame_metrics(2).csv','test_frame_metrics.csv','YOLO11s_frame_metrics.csv','YOLOv8s_frame_metrics.csv','frame_runtime.csv','trial_metrics.csv','strata_metrics.csv']
(out/'audit.json').write_text(json.dumps({'status':'PASS','input_sha256':{f:sha(f) for f in files},'bootstrap':'paired cluster resampling, 10000 draws seed 42, frame-weighted MAE difference; positive favors comparison; descriptive post-hoc, 97.5% intervals also provided for two tracking comparisons','comparisons':comparisons,'limitations':['AP and MOT metrics inherited, not independently recomputed','no new inference or fitting','sequence prefix is a proxy, not verified camera identity','test exposed; not confirmatory']},indent=2))
print(json.dumps(comparisons,indent=2))
