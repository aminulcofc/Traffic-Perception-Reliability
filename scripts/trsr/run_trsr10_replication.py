"""TRSR10 secondary cross-detector replication, not a new untouched test."""
import argparse,json,hashlib,time,sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from run_trsr09_validate import (TEST,COLS,T,sha,read,write,require,rounded)
REPO=Path(__file__).resolve().parents[2]
METHODS=['fixed','threshold','affine','class_monotone','yolo11_transfer']
V8HASH='1ef51a0156be6f834dcab8441be7267cbb1ce9296c5f3d033db9e60c5f4574bc'
def fit(x):
    y=x['gt'].to_numpy(float); base=x.roi_count.to_numpy(float);z=x[COLS].to_numpy(float)
    D=np.column_stack([np.ones(len(z)),z]);reg=np.eye(23)*np.sqrt(10);reg[0,0]=0
    s=lsq_linear(np.vstack([D,reg]),np.r_[y,np.zeros(23)],bounds=(np.r_[-np.inf,np.zeros(22)],np.full(23,np.inf)),tol=1e-9)
    require(s.success,'Monotonic solver failed')
    mean=base.mean();scale=base.std() or 1.;u=(base-mean)/scale;r=y-base;inter=r.mean();coef=np.dot(u,r-inter)/(np.dot(u,u)+10)
    threshold=min(T,key=lambda t:np.abs(x[f'roi_n_ge_{t}']-y).mean())
    return dict(intercept=float(s.x[0]),increments=s.x[1:].tolist(),affine=dict(mean=float(mean),scale=float(scale),coef=float(coef),intercept=float(inter)),threshold=threshold)
def predict(x,w,transfer):
    z=x[COLS].to_numpy(float);base=x.roi_count.to_numpy(float);a=w['affine']
    p=dict(fixed=base,threshold=x[f'roi_n_ge_{w["threshold"]}'].to_numpy(float),affine=base+(base-a['mean'])/a['scale']*a['coef']+a['intercept'],class_monotone=w['intercept']+z@w['increments'],yolo11_transfer=transfer['intercept']+z@transfer['increments'])
    return {k:rounded(v).astype(int) for k,v in p.items()}
def report(df):
    m={}; rows=[];y=df['gt'].to_numpy(float)
    for name in METHODS:
        e=df[name].to_numpy(float)-y;g=df.assign(ae=np.abs(e),err=e).groupby('sequence').agg(n=('err','size'),mae=('ae','mean'),bias=('err','mean'))
        m[name]=dict(mae=float(abs(e).mean()),rmse=float(np.sqrt(np.mean(e**2))),bias=float(e.mean()),exact=float((e==0).mean()),macro_sequence_mae=float(g.mae.mean()))
        for seq,r in g.iterrows():rows.append(dict(method=name,sequence=seq,n=int(r.n),mae=float(r.mae),bias=float(r.bias)))
    for name in METHODS:
        m[name]['relative_vs_fixed']=float(1-m[name]['mae']/m['fixed']['mae']) if m['fixed']['mae'] else None
        d=df.assign(delta=abs(df.fixed-df['gt'])-abs(df[name]-df['gt']),group=df.sequence.str[4:7]); intervals={}
        for col in ['sequence','group']:
            g=d.groupby(col).delta.agg(['sum','size']);ix=np.random.default_rng(42).integers(0,len(g),(10000,len(g)));v=g['sum'].to_numpy()[ix].sum(1)/g['size'].to_numpy()[ix].sum(1)
            intervals[col]=dict(n_clusters=len(g),improved=int((g['sum']>0).sum()),ci95=np.quantile(v,[.025,.975]).tolist())
        m[name]['vs_fixed']=intervals
    return dict(frames=len(df),gt=int(y.sum()),mean_gt=float(y.mean()),metrics=m),pd.DataFrame(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    import cv2,torch,ultralytics,torchvision
    from ultralytics import YOLO
    from ultralytics.utils import nms
    sys.path.insert(0,str(REPO))
    from src.ua_detrac.annotations import parse_sequence_xml
    from src.ua_detrac.evaluator import keep_predictions_outside_ignore as keep
    from src.ua_detrac.inference import FROZEN_INFERENCE_CONFIG as cfg,verify_source_model_taxonomy
    from scripts.run_exp036.unfused_inference import preprocess_bgr_unfused
    from run_trsr05_roi_cache import extract
    trsr=REPO/'experiments/milestone_trsr'; pack=trsr/'TRSR_09_Frozen_Validation';manifest=read(pack/'manifest.json');b=read(pack/'models.json');transfer=b['weights']['class_monotone']
    for name,h in manifest['files'].items():require(sha(REPO/name)==h,'Frozen dependency changed '+name)
    require(sha(pack/'models.json')==manifest['models_sha256'],'Frozen models changed')
    ckpt=REPO/'experiments/EXP-008_YOLOv8s_D0_ClearDay_TrainEval/weights/best.pt';require(sha(ckpt)==V8HASH,'Reference checkpoint mismatch');require(ultralytics.__version__=='8.4.131' and torch.cuda.is_available(),'Environment mismatch')
    wrapper=YOLO(str(ckpt));verify_source_model_taxonomy(wrapper);model=wrapper.model.to('cuda:0').float().eval();model.requires_grad_(False)
    root=a.data_root.resolve();out=a.output_dir.resolve();require(out.is_relative_to(trsr.resolve()) and not out.exists(),'Invalid output directory')
    ref=pd.read_csv(trsr/'TRSR_03_Discovery40_20261211_211531/frame_metrics.csv');dev=sorted(ref.sequence.unique());require(len(dev)==40 and not set(dev)&set(TEST),'Population mismatch')
    train=root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML';test=root/'DETRAC-Annos/Test-XML/DETRAC-Test-Annotations-XML';require(sorted(f.stem for f in test.glob('*.xml'))==TEST,'Test population mismatch')
    out.mkdir(parents=True,exist_ok=False);write(out/'protocol.json',dict(stage='TRSR10',scope='secondary replication on already exposed Test40, not a new confirmatory test',checkpoint_sha256=V8HASH,runner_sha256=sha(__file__),source_manifest_sha256=sha(pack/'manifest.json'),development=dev,test=TEST,methods=METHODS,fit='Discovery40 only, original TRSR08 objective and affine residual ridge penalty 10',transfer='unchanged YOLO11 coefficients',optimizer_steps=0,torch=str(torch.__version__),ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(0)))
    def collect(ids,xmlroot,phase):
        rows=[]; hashes={};times=[]
        with torch.inference_mode():
            for seq in ids:
                xml=xmlroot/f'{seq}.xml';ann=parse_sequence_xml(xml);require(ann.sequence_name==seq,'XML mismatch');reg=ann.ignored_regions;gt=Counter(g.frame_num for g in ann.primary_ground_truth);present=set(ann.xml_present_frames)
                ims=sorted((root/'DETRAC-Images'/seq).glob('img*.jpg'),key=lambda f:int(f.stem[3:]));require(ims and [int(f.stem[3:]) for f in ims]==list(range(1,len(ims)+1)) and present.issubset(range(1,len(ims)+1)),'Image population mismatch '+seq)
                prev=None;path=out/f'{seq}_predictions.jsonl'
                with path.open('x',encoding='utf8') as f:
                    for i,impath in enumerate(ims,1):
                        im=cv2.imread(str(impath));require(im is not None,'Decode failure');torch.cuda.synchronize();t=time.perf_counter();x=preprocess_bgr_unfused(im,model);h,w=im.shape[:2];hh,ww=x.shape[2:];ratio=min(640/h,640/w);left=round((ww-round(w*ratio))/2-.1);top=round((hh-round(h*ratio))/2-.1)
                        d=nms.non_max_suppression(model(x),conf_thres=cfg.conf,iou_thres=cfg.nms_iou,classes=None,agnostic=cfg.agnostic_nms,max_det=cfg.max_det,nc=0,end2end=False,rotated=False)[0].detach().cpu().numpy();box=np.clip((d[:,:4]-np.array([left,top,left,top],dtype=np.float32))/ratio,[0,0,0,0],[w,h,w,h]);c=d[:,5].astype(int);k=np.isin(c,[0,2])&(box[:,2:]>box[:,:2]).all(1);d=np.column_stack((box[k],d[k,4],np.where(c[k]==2,1,0))).tolist();torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000;times.append(ms)
                        features,prev=extract(d,reg,keep,prev);f.write(json.dumps(dict(frame=i,low=d,low_ms=ms),allow_nan=False)+'\n')
                        if i in present:rows.append(dict(sequence=seq,frame=i,gt=gt[i],**features))
                        if i%512==0 or i==len(ims):print(phase,seq,i,'/',len(ims),flush=True)
                hashes[seq]=dict(prediction_sha256=sha(path),xml_sha256=sha(xml),processed=len(ims));print('Saved',seq,flush=True)
        df=pd.DataFrame(rows);df.to_csv(out/f'{phase}_features.csv',index=False);write(out/f'{phase}_cache_manifest.json',hashes);return df,dict(mean=float(np.mean(times)),p95=float(np.quantile(times,.95)))
    x,devlat=collect(dev,train,'discovery');q=x[['sequence','frame','gt']].merge(ref[['sequence','frame','gt']],on=['sequence','frame'],validate='one_to_one');require(len(q)==len(x)==len(ref)==53519 and (q.gt_x==q.gt_y).all(),'Development GT parity failed')
    weights=fit(x);write(out/'weights.json',weights);print('Development coefficients locked',sha(out/'weights.json'),flush=True)
    def evaluate(df,phase):
        r=df[['sequence','frame','gt']].copy()
        for k,v in predict(df,weights,transfer).items():r[k]=v
        r.to_csv(out/f'{phase}_frame_metrics.csv',index=False);s,seq=report(r);seq.to_csv(out/f'{phase}_sequence_metrics.csv',index=False);return s
    sd=evaluate(x,'discovery_fit');print('Development fit complete (resubstitution, not CV)',flush=True)
    y,testlat=collect(TEST,test,'test');require(len(y)==56167 and y['gt'].sum()==620340,'Test GT coverage mismatch');st=evaluate(y,'test');write(out/'summary.json',dict(status='TRSR10_COMPLETE',development_fit=sd,secondary_test=st,branch_latency_ms=dict(discovery=devlat,test=testlat),weights_sha256=sha(out/'weights.json'),optimizer_steps=0));print(json.dumps(st,indent=2),flush=True)
if __name__=='__main__':main()
