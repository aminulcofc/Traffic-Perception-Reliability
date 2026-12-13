"""Verify UAVDT summary tables. Run python verify_uavdt.py PATH_TO_EXTRACTED_DATA."""
# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import sys
import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError("Run without -O to enable integrity checks")
root = Path(sys.argv[1])
def same(a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)

s=pd.read_csv(root/'sequence.csv')
o=pd.read_csv(root/'occupancy.csv')
models=['YOLO11s','YOLOv8s']
branches=['direct','tracked','calibrated']
ids='M0203 M0205 M0208 M0209 M0403 M0601 M0602 M0606 M0701 M0801 M0802 M1001 M1004 M1007 M1009 M1101 M1301 M1302 M1303 M1401'.split()
assert len(s)==120 and len(o)==24
expected=np.array([1007,646,265,1576,514,372,480,1374,1308,298,1101,1859,269,659,604,864,1182,719,445,1050])
N=expected.copy();N[0]-=12;assert sum(N)==16580==16580 and sum(expected)==16592==16592
bins=['0-5','6-10','11-15','16+'];B=np.array([1293,3783,3760,7744])
def totals(df,n):
 v=np.array([df.mae,df.bias,df.rmse**2])*n
 np.testing.assert_allclose(v.round(),v,atol=1e-6,rtol=0);v=v.round().astype('int64')
 assert (v[0]>=abs(v[1])).all() and ((v[0]-v[1])%2==0).all() and (v[2]*n>=v[0]**2).all()
 return v
def vals(v,n):
 x=v.sum(axis=1)/sum(n);x[2]=np.sqrt(x[2]);return x
def estimate(d):
 idx=np.random.default_rng(42).choice(20,size=(10000,20),replace=True)
 boot=d[idx].sum(axis=1)/N[idx].sum(axis=1)
 return d.sum()/N.sum(),np.quantile(boot,[.025,.975])
summary=[];pairs=[];detail=[];occ=[];pool={}
for m in models:
 for b in branches:
  x=s[(s.model==m)&(s.branch==b)].set_index('sequence').loc[ids]
  y=o[(o.model==m)&(o.branch==b)].set_index('occupancy').loc[bins]
  same(x.processed,expected);same(x.scored,N);same(y.frames,B)
  v=totals(x,N);u=totals(y,B);same(v.sum(1),u.sum(1));mae,bias,rmse=vals(v,N)
  summary.append([m,b,mae,bias,rmse,368289/sum(N)+bias,100*u[0,-1]/v[0].sum()])
  pool[m,b]=v[0]
  if b=='direct':base=v[0];ob=u[0];continue
  d=base-v[0];g,ci=estimate(d);pct=100*d.sum()/base.sum()
  wins,ties,losses=[int(t.sum()) for t in (d>0,d==0,d<0)]
  loo=(d.sum()-d)/(N.sum()-N)
  pairs.append([m,b,g,pct,*ci,wins,ties,losses,np.mean(d/N),min(loo),max(loo)])
  for i,key in enumerate(ids):detail.append([m,b,key,N[i],d[i],d[i]/N[i],loo[i]])
  for i,key in enumerate(bins):occ.append([m,b,key,B[i],(ob[i]-u[0,i])/B[i],(ob[i]-u[0,i])/N.sum()])
for f,rows,cols in [('six_results',summary,'model branch mae bias rmse inferred_mean_count crowded_abs_error_pct'),('contrasts',pairs,'model branch gain pct lower upper wins ties losses equal_weight_gain omit_min omit_max'),('influence',detail,'model branch sequence frames total_error_saved gain gain_if_omitted'),('occupancy_effect',occ,'model branch bin frames gain contribution')]:
 if f!='influence':
  pd.testing.assert_frame_equal(pd.DataFrame(rows,columns=cols.split()),pd.read_csv(root/(f+'.csv')),check_dtype=False,rtol=0,atol=1e-9)
print("PASS: 120 sequence summaries, 24 occupancy rows, six estimates and four paired contrasts. No detector inference.")
