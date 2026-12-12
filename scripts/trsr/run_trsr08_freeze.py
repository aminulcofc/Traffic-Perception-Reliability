"""Fit final development-only models; no test input is accepted."""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn, joblib
from scipy.optimize import lsq_linear
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
T=[10,15,20,25,30,40,50,60,70,80,90]
COLS=[f'roi_{c}_ge_{t}' for c in ['car','bus'] for t in T]
F=['roi_count','roi_car','roi_bus','roi_low_conf','roi_mean_conf','roi_q25_conf','roi_median_area_px','roi_count_change','roi_soft_count']+COLS
HASHES={'roi':'759c5bdc9ad59f7f916fa73648f80ec990a9f28694ee98f8d48e40d0b07162cc','metrics':'b23ae432dcd6bea3ed6ec591e91d5516505143923073ae14a17a747fd2844ec7','summary':'454b2f6ab23d1761556ec5d431d263f67a416c9747d16537c703dceb1cbe311a'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def write(p,x):
    with p.open('x',encoding='utf8') as f: json.dump(x,f,indent=2,allow_nan=False)
def rounded(x): return np.maximum(0,np.rint(x))
def predict(x,weights,hgb=None):
    z=x[COLS].to_numpy(float); base=x.roi_count.to_numpy(float)
    p={'fixed':base,'threshold':x[f'roi_n_ge_{weights["threshold"]}'].to_numpy(float),'soft':x.roi_soft_count.to_numpy(float),'median':base+weights['median_residual']}
    for name in ['affine','ridge_multi']:
        w=weights[name];p[name]=base+((x[w['features']].to_numpy(float)-w['mean'])/w['scale'])@w['coef']+w['intercept']
    for name,a in [('class_monotone',z),('shared_monotone',z[:,:11]+z[:,11:])]:
        w=weights[name];p[name]=w['intercept']+a@np.asarray(w['increments'])
    if hgb is not None:p['hgb']=base+hgb.predict(x[F])
    return {k:rounded(v) for k,v in p.items()}
def main():
    p=argparse.ArgumentParser()
    for n in ['roi','metrics','summary','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    for n,h in HASHES.items():require(sha(getattr(a,n))==h,'Input hash mismatch '+n)
    r=pd.read_csv(a.roi);m=pd.read_csv(a.metrics);s=json.loads(a.summary.read_text());require(len(r)==54864 and len(m)==53519,'Coverage');require(set(r.sequence)=={v['sequence'] for v in s['per_sequence']},'Population');require(not r.duplicated(['sequence','frame']).any() and not m.duplicated(['sequence','frame']).any(),'Duplicate frame')
    x=m[['sequence','frame','gt','low_count']].merge(r,on=['sequence','frame'],validate='one_to_one');require(len(x)==len(m) and (x.low_count==x.roi_count).all(),'Count parity');require(np.isfinite(x[F+['gt']].to_numpy()).all(),'Nonfinite');z=x[COLS].to_numpy(float);require((z>=0).all() and (np.diff(z[:,:11],axis=1)<=0).all() and (np.diff(z[:,11:],axis=1)<=0).all(),'Cumulative counts');y=x['gt'].to_numpy(float);base=x.roi_count.to_numpy(float)
    w={'threshold':min(T,key=lambda t:np.abs(x[f'roi_n_ge_{t}']-y).mean()),'median_residual':float(np.median(y-base))}
    for name,features in [('affine',['roi_count']),('ridge_multi',F)]:
        model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x[features],y-base);sc,reg=model.steps[0][1],model.steps[1][1];w[name]={'features':features,'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist(),'coef':reg.coef_.tolist(),'intercept':float(reg.intercept_)}
    hgb=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,random_state=42).fit(x[F],y-base)
    for name,zz in [('class_monotone',z),('shared_monotone',z[:,:11]+z[:,11:])]:
        d=np.column_stack([np.ones(len(z)),zz]);n=d.shape[1];reg=np.eye(n)*np.sqrt(10);reg[0,0]=0;sol=lsq_linear(np.vstack([d,reg]),np.r_[y,np.zeros(n)],bounds=(np.r_[-np.inf,np.zeros(n-1)],np.full(n,np.inf)),tol=1e-9);require(sol.success and np.isfinite(sol.x).all() and (sol.x[1:]>=0).all(),'Solver');w[name]={'intercept':float(sol.x[0]),'increments':sol.x[1:].tolist()}
    pred=predict(x,w,hgb);require(all(np.isfinite(v).all() and (v>=0).all() for v in pred.values()),'Prediction validity');a.output.mkdir(parents=True,exist_ok=False);write(a.output/'weights.json',w);joblib.dump(hgb,a.output/'hgb.joblib');reloaded=predict(x,json.loads((a.output/'weights.json').read_text()),joblib.load(a.output/'hgb.joblib'));require(all(np.array_equal(v,reloaded[k]) for k,v in pred.items()),'Reload parity')
    write(a.output/'fit_summary.json',{'status':'TRSR08_DEVELOPMENT_FIT_COMPLETE','test_access':False,'n':len(x),'sequences':sorted(x.sequence.unique()),'inputs':HASHES,'runner_sha256':sha(__file__),'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'joblib':joblib.__version__},'artifacts':{n:sha(a.output/n) for n in ['weights.json','hgb.joblib']},'resubstitution_mae_not_validation':{k:float(np.abs(v-y).mean()) for k,v in pred.items()},'reload_parity':True})
    print('TRSR08 DEVELOPMENT FIT COMPLETE; test access: NO; threshold:',w['threshold'])
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
