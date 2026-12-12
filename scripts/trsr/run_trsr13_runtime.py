"""TRSR13: bounded synchronized runtime benchmark; no accuracy refit or full replay."""
import argparse,csv,gc,hashlib,json,platform,sys,time
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
REPO=Path(__file__).resolve().parents[2]
SEQS=('MVI_39031','MVI_40701','MVI_40851')
MODELS={'YOLO11s':('EXP-001_YOLO11s_D0_ClearDay_Train','d870eb51efb7815fe73f4169924134cce5af12bd5714f605af519c01dd28ba4a','TRSR_09_Independent_Test40_20261212_004731'),'YOLOv8s':('EXP-008_YOLOv8s_D0_ClearDay_TrainEval','1ef51a0156be6f834dcab8441be7267cbb1ce9296c5f3d033db9e60c5f4574bc','TRSR_10_CrossDetector_20261212_014314')}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def dump(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,indent=2,allow_nan=False)
def stats(rows):
    a=np.array([r['total_ms'] for r in rows]);s=dict(frames=len(a),fps=float(1000/a.mean()),mean_ms=float(a.mean()),p50_ms=float(np.quantile(a,.5)),p95_ms=float(np.quantile(a,.95)),p99_ms=float(np.quantile(a,.99)),miss_40ms=float((a>40).mean()),miss_50ms=float((a>50).mean()))
    for k in ('decode_ms','preprocess_ms','detector_ms','tracker_ms','count_ms'):s[k+'_mean']=float(np.mean([r[k] for r in rows]))
    return s
def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    import cv2,torch,ultralytics,torchvision
    from ultralytics import YOLO
    from ultralytics.utils import nms
    sys.path.insert(0,str(REPO))
    from src.ua_detrac.inference import FROZEN_INFERENCE_CONFIG as cfg,verify_source_model_taxonomy
    from src.ua_detrac.geometry import xml_ltwh_to_xyxy
    from src.ua_detrac.evaluator import keep_predictions_outside_ignore as keep
    from scripts.run_exp036.unfused_inference import load_unfused_source_model,preprocess_bgr_unfused
    from scripts.run_exp035.tracking_adapter import PerClassByteTrack,verify_bytetrack_provenance
    tr=REPO/'experiments/milestone_trsr';out=a.output_dir.resolve();root=a.data_root.resolve();check(out.is_relative_to(tr.resolve()) and not out.exists(),'Output path')
    check(torch.cuda.is_available() and ultralytics.__version__=='8.4.131' and str(torch.__version__)=='2.11.0+cu128','Environment mismatch')
    pack=tr/'TRSR_09_Frozen_Validation';manifest=json.loads((pack/'manifest.json').read_text(encoding='utf8'))
    for name,h in manifest['files'].items():
        if name.startswith(('src/','scripts/run_exp036/')):check(sha(REPO/name)==h,'Frozen source changed '+name)
    check(sha(REPO/'scripts/run_exp035/tracking_adapter.py').upper()=='A42392F2B5F9217DE61C221AA5AF760B9373A63103F2D156195C72E83976F3DB','Tracker adapter changed')
    tracker_prov=verify_bytetrack_provenance()
    check(tracker_prov['bytetrack_source_sha256'].upper()=='8A0128E453B05F19693247B6B2BDEDFE33A89E9321F3C47671EB09289627932C','Tracker source changed')
    check(tracker_prov['bytetrack_config_sha256'].upper()=='395701D947A749179DEE3E327B1181B730C4CA98E7CAC5A2AB05280AAE573B8B','Tracker config changed')
    check(cfg.imgsz==640 and cfg.conf==.001 and cfg.nms_iou==.7 and cfg.max_det==1000,'Inference config mismatch')
    cv2.setNumThreads(1);torch.set_num_threads(2)
    try:
        import psutil
        process=psutil.Process()
    except ImportError:process=None
    data={}
    for seq in SEQS:
        ims=sorted((root/'DETRAC-Images'/seq).glob('img*.jpg'),key=lambda f:int(f.stem[3:]));check(len(ims)>=350 and [int(f.stem[3:]) for f in ims[:350]]==list(range(1,351)),'Missing frames '+seq)
        xml=root/'DETRAC-Annos/Test-XML/DETRAC-Test-Annotations-XML'/f'{seq}.xml';regions=[]
        for ev,node in ET.iterparse(xml,events=('start','end')):
            if ev=='start' and node.tag=='frame':break
            if ev=='end' and node.tag=='ignored_region':
                for b in node.findall('box'):
                    try:regions.append(xml_ltwh_to_xyxy(*(float(b.attrib[k]) for k in ('left','top','width','height'))))
                    except ValueError:pass
                break
        data[seq]=(ims[:350],regions)
    for name,(exp,h,cache) in MODELS.items():check(sha(REPO/'experiments'/exp/'weights/best.pt')==h,'Checkpoint mismatch '+name)
    out.mkdir(parents=True);dump(out/'protocol.json',dict(stage='TRSR13',scope='runtime only, exposed Test40 subset',sequences=list(SEQS),warmup_frames_per_sequence=50,measured_frames_per_sequence=300,repetitions=3,modes=['direct','tracked'],model_order_by_trial=['YOLO11s,YOLOv8s','YOLOv8s,YOLO11s','YOLO11s,YOLOv8s'],mode_order='alternates by trial and model index',timing='wall clock per frame, CUDA synchronization after preprocessing and detector; no capture/display/network/metric evaluation or result disk writes in timed path; OS file cache not flushed',memory='peak PyTorch allocated/reserved CUDA bytes per trial/mode; sampled process RSS if psutil present',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),ultralytics=ultralytics.__version__,numpy=np.__version__,opencv=cv2.__version__,platform=platform.platform(),tracker=tracker_prov,checkpoints={k:v[1] for k,v in MODELS.items()},runner_sha256=sha(__file__)))
    def frame(path,regions,model,tracker):
        torch.cuda.synchronize();t0=time.perf_counter();im=cv2.imread(str(path));check(im is not None,'Decode '+str(path));t1=time.perf_counter()
        x=preprocess_bgr_unfused(im,model);torch.cuda.synchronize();t2=time.perf_counter()
        h,w=im.shape[:2];hh,ww=x.shape[2:];ratio=min(640/h,640/w);left=round((ww-round(w*ratio))/2-.1);top=round((hh-round(h*ratio))/2-.1)
        d=nms.non_max_suppression(model(x),conf_thres=cfg.conf,iou_thres=cfg.nms_iou,classes=None,agnostic=cfg.agnostic_nms,max_det=cfg.max_det,nc=0,end2end=False,rotated=False)[0].detach().cpu().numpy();box=np.clip((d[:,:4]-np.array([left,top,left,top],dtype=np.float32))/ratio,[0,0,0,0],[w,h,w,h]);c=d[:,5].astype(int);k=np.isin(c,[0,2])&(box[:,2:]>box[:,:2]).all(1);d=np.column_stack((box[k],d[k,4],np.where(c[k]==2,1,0))).astype(np.float32);torch.cuda.synchronize();t3=time.perf_counter()
        result=tracker.update(d[:,:4],d[:,4],d[:,5],orig_shape=(h,w)) if tracker is not None else None;t4=time.perf_counter()
        if result is None:count=int(((d[:,4]>=.25)&keep(d[:,:4],regions)).sum())
        else:count=sum(int(keep(result.per_class[c].output_boxes,regions).sum()) for c in (0,1) if len(result.per_class[c].output_track_ids))
        t5=time.perf_counter();return dict(decode_ms=(t1-t0)*1000,preprocess_ms=(t2-t1)*1000,detector_ms=(t3-t2)*1000,tracker_ms=(t4-t3)*1000,count_ms=(t5-t4)*1000,total_ms=(t5-t0)*1000,count=count),d
    rows=[];trials=[];parity=[]
    with torch.inference_mode():
        for trial in range(1,4):
            order=list(MODELS) if trial%2 else list(reversed(MODELS))
            for mi,name in enumerate(order):
                exp,h,cache=MODELS[name];ckpt=REPO/'experiments'/exp/'weights/best.pt'
                if name=='YOLO11s':wrapper,model,_=load_unfused_source_model(ckpt)
                else:wrapper=YOLO(str(ckpt));verify_source_model_taxonomy(wrapper);model=wrapper.model.to('cuda:0').float().eval()
                model.requires_grad_(False)
                if trial==1:
                    for seq,(ims,reg) in data.items():
                        with (tr/cache/f'{seq}_predictions.jsonl').open(encoding='utf8') as f:
                            for i,path in enumerate(ims[:8],1):
                                old=json.loads(next(f));r,d=frame(path,reg,model,None);q=np.asarray(old['low'],dtype=np.float32).reshape(-1,6);check(old['frame']==i and d.shape==q.shape and np.allclose(d,q,atol=.02,rtol=1e-4),'Fresh prediction parity '+name+' '+seq+' '+str(i));check(r['count']==int(((q[:,4]>=.25)&keep(q[:,:4],reg)).sum()),'Count parity');parity.append(dict(model=name,sequence=seq,frame=i))
                    print(name,'24 cached-frame parity checks PASS',flush=True)
                modes=['direct','tracked'] if (trial+mi)%2 else ['tracked','direct']
                for mode in modes:
                    local=[];peak_rss=None;torch.cuda.reset_peak_memory_stats()
                    for seq,(ims,reg) in data.items():
                        tracker=PerClassByteTrack((0,1)) if mode=='tracked' else None
                        for i,path in enumerate(ims,1):
                            r,_=frame(path,reg,model,tracker)
                            if i<=50:continue
                            r.update(model=name,mode=mode,trial=trial,sequence=seq,frame=i);local.append(r)
                            if process is not None and i%25==0:peak_rss=max(peak_rss or 0,process.memory_info().rss)
                        del tracker
                    check(len(local)==900,'Coverage');s=stats(local);s.update(model=name,mode=mode,trial=trial,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),sampled_peak_rss_bytes=peak_rss);trials.append(s);rows.extend(local);print(name,mode,trial,'FPS',round(s['fps'],2),'p95',round(s['p95_ms'],2),flush=True)
                    with (out/f'{name}_{mode}_trial{trial}.csv').open('x',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(local[0]));w.writeheader();w.writerows(local)
                del model,wrapper;gc.collect();torch.cuda.empty_cache()
    check(len(rows)==10800 and len(parity)==48,'Total coverage')
    with (out/'frame_runtime.csv').open('x',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/'trial_metrics.csv').open('x',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(trials[0]));w.writeheader();w.writerows(trials)
    summary={}
    for name in MODELS:
        summary[name]={}
        for mode in ('direct','tracked'):
            r=[x for x in rows if x['model']==name and x['mode']==mode];s=stats(r);tt=[x for x in trials if x['model']==name and x['mode']==mode];s['trial_fps']=[x['fps'] for x in tt];s['peak_cuda_allocated_bytes']=max(x['peak_cuda_allocated_bytes'] for x in tt);s['peak_cuda_reserved_bytes']=max(x['peak_cuda_reserved_bytes'] for x in tt);s['sampled_peak_rss_bytes']=max((x['sampled_peak_rss_bytes'] for x in tt if x['sampled_peak_rss_bytes'] is not None),default=None);summary[name][mode]=s
    dump(out/'parity.json',parity);dump(out/'summary.json',dict(status='TRSR13_COMPLETE',models=summary,measured_frames=len(rows),frame_runtime_sha256=sha(out/'frame_runtime.csv'),trial_metrics_sha256=sha(out/'trial_metrics.csv')));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
