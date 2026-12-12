import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--test',required=True,type=Path);p.add_argument('--development',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
s=json.loads((a.test/'summary.json').read_text()); f=a.test/'frame_metrics.csv';d=pd.read_csv(f);q=pd.read_csv(a.test/'sequence_metrics.csv');dev=pd.read_csv(a.development)
assert hashlib.sha256(f.read_bytes()).hexdigest()==s['frame_metrics_sha256'];assert len(d)==s['frames_evaluated'] and not d.duplicated(['sequence','frame']).any() and d['gt'].sum()==s['gt'];assert set(d.sequence)==set(json.loads((a.test/'protocol.json').read_text())['test'])==set(json.loads((a.test/'prediction_lock.json').read_text())['hashes'])
for k,v in s['metrics'].items():
 e=d[k]-d['gt'];assert np.allclose([abs(e).mean(),np.sqrt((e**2).mean()),e.mean()],[v['mae'],v['rmse'],v['bias']]); z=d.assign(e=e).groupby('sequence').e.agg(n='size',mae=lambda x:abs(x).mean(),bias='mean');b=q[q.method==k].set_index('sequence').loc[z.index];assert np.allclose(z,b[z.columns])
d['group']=d.sequence.str.slice(4,7);d['base_err']=abs(d.fixed-d['gt']);d['prop_err']=abs(d.class_monotone-d['gt']);d['correction']=d.class_monotone-d.fixed;d['base_bias']=d.fixed-d['gt'];cols=['gt','fixed','class_monotone','base_err','prop_err','correction','base_bias'];a.output.mkdir(parents=True,exist_ok=False)
for k in ['group','sequence']:d.groupby(k)[cols].mean().to_csv(a.output/(k+'_diagnostics.csv'))
r={'status':'AUDIT_PASS','scientific_gate':s['co_primary_pass'],'development_gt_mean':dev['gt'].mean(),'test_gt_mean':d['gt'].mean(),'development_bias':(dev.low_count-dev['gt']).mean(),'test_bias':d.base_bias.mean(),'test_mean_correction':d.correction.mean(),'test_fraction_decreased':(d.correction<0).mean(),'test_fraction_increased':(d.correction>0).mean(),'test_summary_sha256':hashlib.sha256((a.test/'summary.json').read_bytes()).hexdigest(),'scope':'post hoc descriptive analysis; no fitting or model selection'}
(a.output/'audit_summary.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
