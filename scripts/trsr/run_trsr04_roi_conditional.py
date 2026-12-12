"""Exploratory conditional ROI count calibration; no claim of deployment ROI availability."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

def main():
    p=argparse.ArgumentParser();p.add_argument('--metrics',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if hashlib.sha256(a.metrics.read_bytes()).hexdigest()!='b23ae432dcd6bea3ed6ec591e91d5516505143923073ae14a17a747fd2844ec7':raise RuntimeError('Input mismatch')
    x=pd.read_csv(a.metrics);x['group']=x.sequence.str.extract(r'MVI_(\d{3})')[0];splits=json.loads(a.protocol.read_text())['splits'];F=['low_count','count','car_count','bus_count','low_conf_count','mean_conf','min_conf','q25_conf','median_area','small_fraction','brightness','contrast','blur','count_change','frame_difference'];res=[]
    for sp in splits:
        fit=x[x.group.isin(sp['fit'])];te=x[x.group.isin(sp['test'])];y=fit['gt']-fit.low_count
        preds={'roi_baseline':te.low_count,'roi_median_offset':te.low_count+np.median(y)}
        for name,model in [('roi_ridge',make_pipeline(StandardScaler(),Ridge(alpha=10))),('roi_hgb',HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,random_state=42)),('roi_count_only_ridge',make_pipeline(StandardScaler(),Ridge(alpha=10)))]:
            cols=['low_count'] if name=='roi_count_only_ridge' else F;model.fit(fit[cols],y);preds[name]=te.low_count+model.predict(te[cols])
        for name,p in preds.items():
            err=np.maximum(0,np.rint(p))-te['gt'];z=pd.DataFrame(dict(group=te.group,sequence=te.sequence,error=abs(err),bias=err));g=z.groupby(['group','sequence']).agg(n=('error','size'),error_sum=('error','sum'),bias_sum=('bias','sum')).reset_index();g['method']=name;res.append(g)
    with a.output.open('x',encoding='utf8',newline='') as f:pd.concat(res).to_csv(f,index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
