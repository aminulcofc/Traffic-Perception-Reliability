"""B7 development-only isotonic probability aggregation; fixed TRSR06 folds."""
import argparse, hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
import sklearn

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(v,m):
    if not v:raise RuntimeError(m)
def main():
    p=argparse.ArgumentParser()
    for k in ['npz','summary','protocol','folds','predictions','metrics','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args(); s=json.loads(a.summary.read_text()); pr=json.loads(a.protocol.read_text());check(sha(a.npz)==s['npz_sha256']=='83ad00d9667085ac077e6bfd8b6de3cdbba90b716584330119686f02dc072cea','NPZ fingerprint');check(sha(a.folds)=='e1272b265f92387260b1ed4bfe17cab5fd958b4333566fda502ce587b14d6f56','fold fingerprint');check(sha(a.predictions)=='d06b566c8d6031f13fcc003510c173eecc12caac11d45f086b24c223c44cc05b','predictions fingerprint');check(sha(a.metrics)==pr['cache_hashes']['frame_metrics.csv'],'metrics fingerprint')
    with np.load(a.npz,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    seq,frame,y,score,c,match,row=[d[k] for k in ['sequence','frame','gt','score','vehicle_class','matched','frame_row']];n=len(y); group=np.array([x[4:7] for x in seq]);check(n==53519 and len(score)==679314 and match.sum()==295197,'population');check(set(seq)==set(pr['population']) and len(set(seq))==40,'membership');check(np.isfinite(score).all() and (score>=np.float32(.1)).all() and (score<=1).all() and set(c)=={0,1} and set(match)=={0,1} and row.min()>=0 and row.max()<n,'detection domain');check(len(frame)==len(seq)==n and len(score)==len(c)==len(match)==len(row),'shape');check((np.bincount(row,weights=match,minlength=n)<=y).all(),'one-to-one match count'); base=pd.DataFrame({'sequence':seq,'frame':frame,'gt':y,'group':group});m=pd.read_csv(a.metrics)[['sequence','frame','gt','low_count']];base=base.merge(m,on=['sequence','frame'],validate='one_to_one',sort=False,suffixes=('','_ref'));check(len(base)==n and (base["gt"]==base.gt_ref).all() and np.array_equal(base.sequence,seq) and np.array_equal(base.frame,frame),'frame parity')
    def fit(tr,te):
        pred=np.zeros(n); weights={}; probs=np.full(len(score),np.nan)
        for cls in [0,1]:
            i=tr[row]&(c==cls);j=te[row]&(c==cls);check(i.any(),'empty fit class');model=IsotonicRegression(out_of_bounds='clip').fit(score[i],match[i]);v=model.predict(score[j]);weights[str(cls)]={'x':model.X_thresholds_.tolist(),'p':model.y_thresholds_.tolist()};check(np.allclose(np.interp(score[j],weights[str(cls)]['x'],weights[str(cls)]['p']),v,atol=1e-7),'portable parity');probs[j]=v;pred+=np.bincount(row[j],weights=v,minlength=n)
        return np.maximum(0,np.rint(pred)),weights,probs
    outpred=np.full(n,np.nan);oof=np.full(len(score),np.nan);foldw=[]
    for f in json.loads(a.folds.read_text())['splits']:
        tr=np.isin(group,f['fit']);te=np.isin(group,f['test']);check(not (tr&te).any() and np.isnan(outpred[te]).all(),'fold overlap');pred,w,prob=fit(tr,te);outpred[te]=pred[te];oof[te[row]]=prob[te[row]];foldw.append({'fold':f['fold'],'weights':w})
    check(np.isfinite(outpred).all() and np.isfinite(oof).all(),'coverage');ref=pd.read_csv(a.predictions);ref=ref[ref.method=='class_monotone'][['sequence','frame','prediction','gt']].rename(columns={'prediction':'monotone','gt':'ref_gt'});base['probability']=outpred;base=base.merge(ref,on=['sequence','frame'],validate='one_to_one');check(len(base)==n and (base["gt"]==base.ref_gt).all(),'reference parity');
    for k in ['probability','monotone','low_count']:base[k+'_error']=abs(base[k]-base["gt"])
    g=base.groupby('group').agg(n=('gt','size'),probability=('probability_error','sum'),monotone=('monotone_error','sum'),fixed=('low_count_error','sum'));delta=(g.probability-g.monotone).to_numpy();ix=np.random.default_rng(42).integers(0,len(g),(10000,len(g)));ci=np.quantile(delta[ix].sum(1)/g.n.to_numpy()[ix].sum(1),[.025,.975]);training,w,_=fit(np.ones(n,bool),np.ones(n,bool));res={'status':'B7_DEVELOPMENT_COMPLETE','n':n,'detections':len(score),'matches':int(match.sum()),'mae':float(base.probability_error.mean()),'rmse':float(np.sqrt(np.mean((outpred-y)**2))),'bias':float(np.mean(outpred-y)),'monotone_mae':float(base.monotone_error.mean()),'fixed_mae':float(base.low_count_error.mean()),'monotone_advantage_ci95':ci.tolist(),'groups_monotone_better':int((delta>0).sum()),'training_mae':float(np.mean(abs(training-y))),'oof_brier':float(np.mean((oof-match)**2)),'raw_brier':float(np.mean((score-match)**2)),'sklearn':sklearn.__version__,'inputs':{k:sha(getattr(a,k)) for k in ['npz','summary','protocol','folds','predictions','metrics']},'runner_sha256':sha(__file__),'independent_test_access':False};a.output.mkdir(parents=True,exist_ok=False);base.to_csv(a.output/'predictions.csv',index=False);g.to_csv(a.output/'group_metrics.csv');(a.output/'weights.json').write_text(json.dumps({'minimum_score':.1,'class_mapping':{'0':'car','1':'bus'},'final':w,'folds':foldw},indent=2));(a.output/'summary.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
if __name__=='__main__':main()
