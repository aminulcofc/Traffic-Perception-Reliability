"""TRSR09 frozen count evaluation; preflight only unless explicitly authorized."""
import argparse,csv,hashlib,json,sys,time,xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
import numpy as np
REPO=Path(__file__).resolve().parents[2]
TEST='39031 39051 39211 39271 39311 39361 39371 39401 39501 39511 40701 40711 40712 40714 40742 40743 40761 40762 40763 40771 40772 40773 40774 40775 40792 40793 40851 40852 40853 40854 40855 40863 40864 40891 40892 40901 40902 40903 40904 40905'.split()
TEST=['MVI_'+x for x in TEST]
T=[10,15,20,25,30,40,50,60,70,80,90]
COLS=[f'roi_{c}_ge_{t}' for c in ['car','bus'] for t in T]
F=['roi_count','roi_car','roi_bus','roi_low_conf','roi_mean_conf','roi_q25_conf','roi_median_area_px','roi_count_change','roi_soft_count']+COLS
METHODS=['fixed','threshold','soft','median','affine','ridge_multi','hgb','probability','shared_monotone','unconstrained','class_monotone']
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1048576),b''):h.update(c)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,x):
    with Path(p).open('x',encoding='utf8') as f:json.dump(x,f,indent=2,allow_nan=False)
def rounded(x):return np.maximum(0,np.rint(x))
def tree_predict(x,model):
    y=np.full(len(x),model['base'],dtype=float)
    for tree in model['trees']:
        t=np.asarray(tree,dtype=float); ids=np.zeros(len(x),dtype=int)
        while True:
            active=np.flatnonzero(t[ids,0]==0)
            if not len(active):break
            n=t[ids[active]];v=x[active,n[:,2].astype(int)]
            left=np.where(np.isnan(v),n[:,6]!=0,v<=n[:,3]);ids[active]=np.where(left,n[:,4],n[:,5]).astype(int)
        y+=t[ids,1]
    return y
def predict_counts(x,bundle,prob):
    w=bundle['weights'];z=x[COLS].to_numpy(float);base=x.roi_count.to_numpy(float)
    p={'fixed':base,'threshold':x[f'roi_n_ge_{w["threshold"]}'].to_numpy(float),'soft':x.roi_soft_count.to_numpy(float),'median':base+w['median_residual'],'probability':prob}
    for name in ['affine','ridge_multi']:
        a=w[name];p[name]=base+((x[a['features']].to_numpy(float)-a['mean'])/a['scale'])@a['coef']+a['intercept']
    for name,zz in [('class_monotone',z),('shared_monotone',z[:,:11]+z[:,11:]),('unconstrained',z)]:
        a=bundle['a2'] if name=='unconstrained' else w[name];p[name]=a['intercept']+zz@np.asarray(a['increments'])
    p['hgb']=base+tree_predict(x[F].to_numpy(float),bundle['hgb'])
    return {k:rounded(p[k]).astype(int) for k in METHODS}
def probability(d,b):
    return sum(float(np.interp(d[d[:,5]==c,4],b['b7'][str(c)]['x'],b['b7'][str(c)]['p']).sum()) for c in (0,1))
def statistics(df):
    y=df['gt'].to_numpy(); summary={};seq=[]
    for m in METHODS:
        e=df[m].to_numpy()-y;g=df.assign(err=abs(e),signed=e).groupby('sequence');s=g.agg(n=('err','size'),ae=('err','sum'),bias=('signed','mean'));s['mae']=s.ae/s.n
        summary[m]=dict(mae=float(abs(e).mean()),rmse=float(np.sqrt(np.mean(e.astype(float)**2))),bias=float(e.mean()),exact=float((e==0).mean()),macro_sequence_mae=float(s.mae.mean()),mean_absolute_sequence_bias=float(s.bias.abs().mean()))
        for name,r in s.iterrows():seq.append(dict(method=m,sequence=name,n=int(r.n),mae=float(r.mae),bias=float(r.bias)))
    primary=summary['class_monotone']['mae'];comp={}
    for m in METHODS:
        if m=='class_monotone':continue
        d=df.assign(delta=abs(df[m]-df['gt'])-abs(df.class_monotone-df['gt']),group=df.sequence.str[4:7]);intervals={}
        for cluster in ['sequence','group']:
            g=d.groupby(cluster).delta.agg(['sum','size']);rng=np.random.default_rng(42);ix=rng.integers(0,len(g),(10000,len(g)));v=g['sum'].to_numpy()[ix].sum(1)/g['size'].to_numpy()[ix].sum(1);intervals[cluster]=dict(n_clusters=len(g),ci95=np.quantile(v,[.025,.975]).tolist(),ci97_5=np.quantile(v,[.0125,.9875]).tolist(),improved=int((g['sum']>0).sum()),worst_mae_advantage=float((g['sum']/g['size']).min()))
        comp[m]=dict(absolute=summary[m]['mae']-primary,relative=(summary[m]['mae']-primary)/summary[m]['mae'] if summary[m]['mae'] else None,intervals=intervals)
    gates={m:bool(comp[m]['relative'] is not None and comp[m]['relative']>=target and comp[m]['intervals']['group']['ci97_5'][0]>0 and comp[m]['intervals']['sequence']['ci97_5'][0]>0) for m,target in [('fixed',.10),('affine',.05)]}
    return summary,comp,gates,seq

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--authorize-test',action='store_true');a=p.parse_args()
    import pandas as pd,cv2,torch
    sys.path.insert(0,str(REPO));from run_trsr05_roi_cache import extract
    from src.ua_detrac.geometry import xml_ltwh_to_xyxy
    from src.ua_detrac.evaluator import keep_predictions_outside_ignore as keep
    from src.ua_detrac.annotations import parse_sequence_xml
    from src.ua_detrac.inference import verify_inference_provenance,FROZEN_INFERENCE_CONFIG as cfg
    from scripts.run_exp036.unfused_inference import load_unfused_source_model,preprocess_bgr_unfused
    from ultralytics.utils import nms
    root=a.data_root.resolve();out=a.output_dir.resolve();trsr=REPO/'experiments/milestone_trsr';pack=trsr/'TRSR_09_Frozen_Validation';manifest=read(pack/'manifest.json');b=read(pack/'models.json')
    for name,h in manifest['files'].items():require(sha(REPO/name)==h,'Fingerprint mismatch '+name)
    require(sha(pack/'models.json')==manifest['models_sha256'],'Models changed');require(sha(__file__)==manifest['runner_sha256'],'Runner changed')
    require(out.is_relative_to(trsr.resolve()),'Output outside TRSR');require(not out.exists(),'Output already exists')
    cache=trsr/'TRSR_03_Discovery40_20261211_211531';roi=trsr/'TRSR_05_ROI_20261211_225949';b7=trsr/'TRSR_08B_Probability_20261212_000704';
    r=pd.read_csv(roi/'roi_all_frame_features.csv');m=pd.read_csv(cache/'frame_metrics.csv');x=m[['sequence','frame','gt','low_count']].merge(r,on=['sequence','frame'],validate='one_to_one');require(len(x)==53519 and (x.low_count==x.roi_count).all(),'Development parity');require(np.isfinite(x[F].to_numpy()).all(),'Nonfinite input')
    with np.load(b7/'probability_development.npz',allow_pickle=False) as n:
        # Use the exact stored per-frame indices and class-specific scores.
        print('B7 NPZ keys:',n.files,flush=True)
        require(np.array_equal(n['sequence'],x.sequence.to_numpy()) and np.array_equal(n['frame'],x.frame.to_numpy()),'B7 frame order mismatch');score=n['score'];cls=n['vehicle_class'];row=n['frame_row']
        prob=np.zeros(len(x));
        for c in (0,1):
            q=cls==c;v=b['b7'][str(c)];prob+=np.bincount(row[q],weights=np.interp(score[q],v['x'],v['p']),minlength=len(x))
    pred=predict_counts(x,b,prob);y=x['gt'].to_numpy();
    for k,v in pred.items():require(abs(float(abs(v-y).mean())-manifest['development_mae'][k])<1e-10,'Development prediction parity failed: '+k)
    print('All 11 frozen estimators: development MAE parity PASS',flush=True)
    ckpt=REPO/'experiments/EXP-001_YOLO11s_D0_ClearDay_Train/weights/best.pt';prov=verify_inference_provenance(ckpt);require(torch.cuda.is_available(),'CUDA required');_,model,_=load_unfused_source_model(ckpt);model.eval();model.requires_grad_(False)
    def infer(im):
        x=preprocess_bgr_unfused(im,model);h,w=im.shape[:2];hh,ww=x.shape[2:];ratio=min(640/h,640/w);left=round((ww-round(w*ratio))/2-.1);top=round((hh-round(h*ratio))/2-.1)
        d=nms.non_max_suppression(model(x),conf_thres=cfg.conf,iou_thres=cfg.nms_iou,classes=None,agnostic=cfg.agnostic_nms,max_det=cfg.max_det,nc=0,end2end=False,rotated=False)[0].detach().cpu().numpy();box=np.clip((d[:,:4]-np.array([left,top,left,top],dtype=np.float32))/ratio,[0,0,0,0],[w,h,w,h]);c=d[:,5].astype(int);k=np.isin(c,[0,2])&(box[:,2:]>box[:,:2]).all(1);return np.column_stack((box[k],d[k,4],np.where(c[k]==2,1,0))).tolist()
    def images(seq):
        p=root/'DETRAC-Images'/seq;ims=sorted(p.glob('img*.jpg'),key=lambda f:int(f.stem[3:]));require(ims and [int(f.stem[3:]) for f in ims]==list(range(1,len(ims)+1)),'Bad image population '+seq);return ims
    def regions(xml):
        result=[]
        for ev,node in ET.iterparse(xml,events=('start','end')):
            if ev=='start' and node.tag=='frame':break
            if ev=='end' and node.tag=='ignored_region':
                for box in node.findall('box'):
                    try:result.append(xml_ltwh_to_xyxy(*(float(box.attrib[k]) for k in ('left','top','width','height'))))
                    except ValueError:pass
                break
        return result
    # Development smoke: compare 8 fresh predictions to cached counts and features.
    seq='MVI_20034';idx=read(cache/'cache_index.json');entry=next(e for e in idx if e['sequence']==seq);raw=REPO/entry['path'];require(sha(raw)==entry['sha256'],'Smoke cache changed');reg=read(roi/'static_regions.json')[seq]['boxes'];prev=None
    with torch.inference_mode(),raw.open(encoding='utf8') as f:
        for i,path in enumerate(images(seq)[:8],1):
            im=cv2.imread(str(path));require(im is not None,'Decode failure');d=infer(im);old=json.loads(next(f));require(old['frame']==i,'Smoke order');features,prev=extract(d,reg,keep,prev);ref=r[(r.sequence==seq)&(r.frame==i)].iloc[0];require(all(features[k]==ref[k] for k in COLS+['roi_count']),'GPU smoke count-feature parity failed');old_d=np.asarray(old['low'],dtype=float).reshape(-1,6);new_d=np.asarray(d,dtype=float).reshape(-1,6);require(old_d.shape==new_d.shape and np.allclose(old_d,new_d,atol=.02,rtol=1e-4),'GPU smoke box/score parity failed')
    print('Eight development frames: GPU prediction parity PASS',flush=True)
    if not a.authorize_test:print('PREFLIGHT PASS; no test access',flush=True);return
    print('Confirm test images/labels were not previously used for fitting, model selection or evaluation, lawful data availability, configured static regions, and approval of frozen protocol. If uncertain, stop.')
    require(input('Type CONFIRM-INDEPENDENT-TEST to proceed: ').strip()=='CONFIRM-INDEPENDENT-TEST','Test authorization not supplied')
    train=root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML';test=root/'DETRAC-Annos/Test-XML/DETRAC-Test-Annotations-XML';require(sorted(f.stem for f in test.glob('*.xml'))==TEST and not set(TEST)&{f.stem for f in train.glob('*.xml')},'Test metadata population mismatch')
    out.mkdir(parents=True,exist_ok=False);write(out/'protocol.json',dict(stage='TRSR09',manifest_sha256=sha(pack/'manifest.json'),runner_sha256=sha(__file__),test=TEST,attestation='CONFIRM-INDEPENDENT-TEST entered by operator',source=prov,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),static_roi='benchmark supplied scene configuration',optimizer_steps=0,primary='class_monotone',primary_gates='>=10% vs fixed and >=5% vs affine; positive lower simultaneous 97.5% intervals under both sequence and prefix clustering',prefix_groups='proxy, not verified camera metadata'))
    allrows=[];regs={};hashes={};times=[]
    # Produce all test predictions before opening frame-level labels for evaluation.
    with torch.inference_mode():
        for seq in TEST:
            reg=regions(test/f'{seq}.xml');regs[seq]=reg;prev=None;ims=images(seq);rows=[];probs=[];raw=out/f'{seq}_predictions.jsonl'
            with raw.open('x',encoding='utf8') as f:
                for i,path in enumerate(ims,1):
                    im=cv2.imread(str(path));require(im is not None,'Decode failure '+str(path));torch.cuda.synchronize();t=time.perf_counter();d=infer(im);torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000;times.append(ms);features,prev=extract(d,reg,keep,prev);dd=np.asarray(d,dtype=np.float32).reshape(-1,6);dd=dd[dd[:,4]>=.1];dd=dd[keep(dd[:,:4],reg)];probs.append(probability(dd,b));rows.append(dict(sequence=seq,frame=i,**features));f.write(json.dumps(dict(frame=i,low=d,low_ms=ms),allow_nan=False)+'\n')
                    if i%256==0 or i==len(ims):print(seq,i,'/',len(ims),flush=True)
            frame=pd.DataFrame(rows);pred=predict_counts(frame,b,np.array(probs));q=frame[['sequence','frame']].copy()
            for k,v in pred.items():q[k]=v
            q.to_csv(out/f'{seq}_counts.csv',index=False);hashes[seq]={'prediction':sha(raw),'count':sha(out/f'{seq}_counts.csv')};allrows.append(q);print('Predictions locked:',seq,flush=True)
    write(out/'prediction_lock.json',dict(hashes=hashes,regions=regs));allframes=pd.concat(allrows,ignore_index=True);allframes.to_csv(out/'all_frame_counts.csv',index=False)
    evaluated=[];xmlhash={}
    for seq in TEST:
        xml=test/f'{seq}.xml';ann=parse_sequence_xml(xml);require(ann.sequence_name==seq and np.array_equal(np.asarray(ann.ignored_regions),np.asarray(regs[seq])),'ROI metadata parity '+seq);xmlhash[seq]=sha(xml);gt=Counter(g.frame_num for g in ann.primary_ground_truth);q=allframes[allframes.sequence==seq];require(set(ann.xml_present_frames).issubset(set(q.frame)),'Annotation without image');q=q[q.frame.isin(ann.xml_present_frames)].copy();q['gt']=q.frame.map(lambda i:gt[i]);evaluated.append(q)
    df=pd.concat(evaluated,ignore_index=True);require(len(df)>0,'Empty evaluation');df.to_csv(out/'frame_metrics.csv',index=False);s,c,g,seq=statistics(df);pd.DataFrame(seq).to_csv(out/'sequence_metrics.csv',index=False);write(out/'summary.json',dict(status='TRSR09_COMPLETE',frames_processed=len(allframes),frames_evaluated=len(df),sequences=len(TEST),gt=int(df['gt'].sum()),metrics=s,comparisons=c,gates=g,co_primary_pass=all(g.values()),xml_sha256=xmlhash,branch_latency_ms=dict(mean=float(np.mean(times)),p95=float(np.quantile(times,.95))),runtime_scope='detector branch only; not end-to-end profiling',optimizer_steps=0,frame_metrics_sha256=sha(out/'frame_metrics.csv')));print(json.dumps(dict(metrics=s,gates=g),indent=2));print('TRSR09 COMPLETE',flush=True)
if __name__=='__main__':main()
