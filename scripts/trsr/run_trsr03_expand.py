"""TRSR-03: expanded Discovery-40 cache; reuse frozen TRSR-01 predictions. No training.
Install in scripts/trsr/. Run from repository root. All outputs are new.
"""
from pathlib import Path
import argparse, csv, hashlib, json, random, sys, time
from collections import Counter, defaultdict
import math

REPO = Path(__file__).resolve().parents[2]
SEQ = ('MVI_20034','MVI_20065','MVI_39931','MVI_40131','MVI_40152')
L, H = 640, 960
COUNT_CONF = .25
BUDGETS = (.1,.2,.3)
SPLIT = 'experiments/milestone_3B_update_quality/analysis/M3B-A/sequence_split.csv'
SPLIT_HASH = '32fe324df942a2e12127bf6836c846fa5036a3660387406845e69e10c32d3b21'
CKPT = 'experiments/EXP-001_YOLO11s_D0_ClearDay_Train/weights/best.pt'

def check(ok, message):
    if not ok: raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def write(path,obj):
    with path.open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,allow_nan=False); f.write('\n')

def oracle_indices(utilities,k):
    return sorted((i for i,u in enumerate(utilities) if u>0),key=lambda i:(-utilities[i],i))[:k]

def selftest():
    from itertools import combinations
    u=[-2,3,0,1,3]
    for k in range(len(u)+1):
        actual=sum(u[i] for i in oracle_indices(u,k))
        expected=max(sum(u[i] for i in c) for j in range(k+1) for c in combinations(range(len(u)),j))
        check(actual==expected,'Oracle optimization incorrect')
    check(oracle_indices([-1,0],2)==[],'Nonpositive utility selected')
    print('Oracle synthetic tests: PASS',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path); p.add_argument('--output-dir',type=Path); p.add_argument('--approve-pilot',action='store_true'); p.add_argument('--self-test',action='store_true'); p.add_argument('--pilot-dir',type=Path); a=p.parse_args()
    selftest()
    if a.self_test: return
    check(a.approve_pilot and a.data_root and a.output_dir and a.pilot_dir,'Explicit approval and paths required')
    sys.path.insert(0,str(REPO))
    import cv2
    import numpy as np
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import nms
    from scripts.run_exp036.unfused_inference import load_unfused_source_model, preprocess_bgr_unfused
    from src.ua_detrac.inference import verify_inference_provenance, FROZEN_INFERENCE_CONFIG as cfg
    from src.ua_detrac.annotations import parse_sequence_xml
    from src.ua_detrac.evaluator import evaluate_frame_predictions
    from src.ua_detrac.metrics import summarize_ap
    check(torch.cuda.is_available(),'CUDA required')
    check(sha(REPO/SPLIT)==SPLIT_HASH,'Discovery split changed')
    with (REPO/SPLIT).open(newline='',encoding='utf-8-sig') as f: split=list(csv.DictReader(f))
    dev=sorted(r['sequence_name'] for r in split if r['split']=='discovery')
    check(len(dev)==len(set(dev))==40 and tuple(sorted(random.Random(42).sample(dev,5)))==SEQ,'Discovery membership mismatch')
    val={r['sequence_name'] for r in split if r['split']=='validation'}
    check(len(val)==20 and not set(dev)&val and len(split)==60,'Invalid development partition')
    root=a.data_root.resolve(); out=a.output_dir.resolve(); pilot=a.pilot_dir.resolve()
    check(pilot==(REPO/'experiments/milestone_trsr/TRSR_01_Oracle_20261211_202742').resolve(),'Unexpected pilot path')
    check(sha(pilot/'oracle_summary.json')=='f6c71ab431c9898f555943dd125dbd337fa0091dcc5da83a02aa177078d811e7','Frozen summary mismatch')
    check(sha(pilot/'frame_metrics.csv')=='e253c9346cf40fbafa56235e9036d17ac1cb968889d7632b3d2d49fd1c480acc','Frozen frame metrics mismatch')
    old=json.loads((pilot/'oracle_summary.json').read_text(encoding='utf-8'))
    prior=json.loads((pilot/'protocol.json').read_text(encoding='utf-8'))
    check(prior['runner_sha256']=='584060f8247bc5155b0512dee9cc5388ef6497f5940586d6570ab7d496601cbf','Pilot runner provenance mismatch')
    check(prior['split_sha256']==SPLIT_HASH and prior['low']==L and prior['high']==H and prior['count_confidence']==COUNT_CONF,'Pilot configuration mismatch')
    check(prior['torch']==str(torch.__version__) and prior['gpu']==torch.cuda.get_device_name(0),'Pilot environment differs')
    for name,h in prior['dependencies'].items(): check(sha(REPO/name)==h,'Dependency changed: '+name)
    oldreports={r['sequence']:r for r in old['per_sequence']}
    check(set(oldreports)==set(SEQ),'Pilot sequence mismatch')
    for seq in SEQ: check(sha(pilot/f'{seq}_predictions.jsonl')==oldreports[seq]['predictions_sha256'],'Pilot predictions changed: '+seq)
    print('Frozen five-sequence cache: verified',flush=True)
    check(root.name.lower()=='working' and root.parent.name.lower()=='ua-detrac','Invalid dataset root')
    check(out.is_relative_to((REPO/'experiments/milestone_trsr').resolve()),'Use new TRSR experiment directory')
    prov=verify_inference_provenance(REPO/CKPT)
    check(cfg.imgsz==640 and cfg.conf==.001 and cfg.nms_iou==.7 and cfg.max_det==1000,'Historical inference config changed')
    paths={}
    for seq in dev:
        idir=(root/'DETRAC-Images'/seq).resolve(); xml=(root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML'/f'{seq}.xml').resolve()
        check(idir.is_relative_to((root/'DETRAC-Images').resolve()) and xml.is_relative_to((root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML').resolve()),'Input escaped root')
        images=sorted(idir.glob('img*.jpg'),key=lambda x:int(x.stem[3:])); check(images and xml.is_file(),'Missing inputs '+seq)
        check([int(x.stem[3:]) for x in images]==list(range(1,len(images)+1)),'Noncontiguous frame IDs')
        paths[seq]=(images,xml)
    deps=['scripts/run_exp036/unfused_inference.py','src/ua_detrac/inference.py','src/ua_detrac/annotations.py','src/ua_detrac/evaluator.py','src/ua_detrac/metrics.py','src/ua_detrac/geometry.py','src/ua_detrac/taxonomy.py']
    out.mkdir(parents=True,exist_ok=False)
    write(out/'protocol.json',dict(stage='TRSR-03',population='Discovery-40 exposed development',sequences=dev,reused_sequences=SEQ,reused_summary_sha256=sha(pilot/'oracle_summary.json'),reused_protocol_sha256=sha(pilot/'protocol.json'),low=L,high=H,count_confidence=COUNT_CONF,nms_confidence=cfg.conf,nms_iou=cfg.nms_iou,max_det=cfg.max_det,budgets=BUDGETS,oracle='positive count-error reduction, at most floor(q * annotated frames) globally; offline only',gate_at_20pct_relative_mae_reduction=.10,reference='car/bus XML-present frames; frozen evaluator ignore suppression >=50%; detection counts not active tracks',runtime='synchronized preprocessing + forward + NMS + transfer + coordinate mapping; paired alternating order, excludes decode, feature extraction, tracking, scoring',source=prov,dependencies={x:sha(REPO/x) for x in deps},runner_sha256=sha(__file__),split_sha256=SPLIT_HASH,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),optimizer_steps=0))
    _,model,_=load_unfused_source_model(REPO/CKPT); model.requires_grad_(False); model.eval()
    stride=int(model.stride.max().item())
    def prep(im,size):
        x=LetterBox(new_shape=(size,size),auto=True,stride=stride)(image=im)
        return torch.from_numpy(np.ascontiguousarray(x[...,::-1].transpose(2,0,1))).unsqueeze(0).to('cuda:0').float()/255.
    def predict(im,size):
        torch.cuda.synchronize(); start=time.perf_counter()
        x=prep(im,size); h,w=im.shape[:2]; hh,ww=x.shape[2:]; r=min(size/h,size/w)
        left=round((ww-round(w*r))/2-.1); top=round((hh-round(h*r))/2-.1)
        d=nms.non_max_suppression(model(x),conf_thres=cfg.conf,iou_thres=cfg.nms_iou,classes=None,agnostic=cfg.agnostic_nms,max_det=cfg.max_det,nc=0,end2end=False,rotated=False)[0].detach().cpu().numpy()
        b=np.clip((d[:,:4]-np.array([left,top,left,top],dtype=np.float32))/r,[0,0,0,0],[w,h,w,h]); c=d[:,5].astype(int); s=d[:,4]
        k=np.isin(c,[0,2]) & (b[:,2:]>b[:,:2]).all(1)
        pred=np.column_stack((b[k],s[k],np.where(c[k]==2,1,0))).tolist()
        torch.cuda.synchronize(); return pred,(time.perf_counter()-start)*1000
    def features(im,pred,prev):
        d=np.asarray(pred,dtype=float).reshape(-1,6); a=d[d[:,4]>=COUNT_CONF]; scores=a[:,4]; h,w=im.shape[:2]; gray=cv2.cvtColor(cv2.resize(im,(160,96)),cv2.COLOR_BGR2GRAY)
        areas=(a[:,2]-a[:,0])*(a[:,3]-a[:,1])/(h*w)
        return dict(count=len(a),car_count=int((a[:,5]==0).sum()),bus_count=int((a[:,5]==1).sum()),low_conf_count=int(((d[:,4]>=.10)&(d[:,4]<COUNT_CONF)).sum()),mean_conf=float(scores.mean()) if len(a) else 0.,min_conf=float(scores.min()) if len(a) else 0.,q25_conf=float(np.quantile(scores,.25)) if len(a) else 0.,median_area=float(np.median(areas)) if len(a) else 0.,small_fraction=float((areas<.01).mean()) if len(a) else 0.,brightness=float(gray.mean()),contrast=float(gray.std()),blur=float(cv2.Laplacian(gray,cv2.CV_64F).var()),count_change=0 if prev is None else len(a)-prev[0],frame_difference=0. if prev is None else float(cv2.absdiff(gray,prev[1]).mean())),(len(a),gray)
    allrows=[]; allfeatures=[]; cache_index=[]; ap={k:[] for k in ('low','high')}; timings={k:[] for k in ap}; reports=[]
    with torch.inference_mode():
        for seq,(images,xml) in paths.items():
            reused=seq in SEQ
            if reused:
                rawpath=pilot/f'{seq}_predictions.jsonl'
                check(len(images)==oldreports[seq]['processed'],'Pilot frame count changed')
                print('Reusing frozen cache:',seq,flush=True)
            else:
                im=cv2.imread(str(images[0])); check(im is not None,'Decode failure')
                check(torch.equal(prep(im,L),preprocess_bgr_unfused(im,model)),'640 preprocessing parity failed')
                for _ in range(3): predict(im,L); predict(im,H)
                prev=None; torch.cuda.reset_peak_memory_stats(); rawpath=out/f'{seq}_predictions.jsonl'
                with rawpath.open('x',encoding='utf-8') as f:
                    for i,path in enumerate(images,1):
                        im=cv2.imread(str(path)); check(im is not None,'Decode failure '+str(path))
                        order=(('low',L),('high',H)) if i%2 else (('high',H),('low',L)); row={'frame':i}
                        for name,size in order:
                            row[name],ms=predict(im,size); row[name+'_ms']=ms
                        row['features'],prev=features(im,row['low'],prev)
                        f.write(json.dumps(row,allow_nan=False)+'\n')
                        if i%256==0 or i==len(images): print(seq,i,'/',len(images),flush=True)
            # Ground truth is opened only after this sequence's predictions have been saved.
            ann=parse_sequence_xml(xml); check(ann.sequence_name==seq,'XML mismatch'); eligible=set(ann.xml_present_frames); check(eligible.issubset(range(1,len(images)+1)),'XML frame without image')
            gt=defaultdict(list)
            for g in ann.primary_ground_truth: gt[g.frame_num].append(g)
            rows=[]; seen=0
            with rawpath.open(encoding='utf-8') as f:
                for line in f:
                    rec=json.loads(line); frame=rec['frame']; seen+=1
                    check(frame==seen,'Nonchronological prediction cache: '+seq)
                    for name in ap: timings[name].append(rec[name+'_ms'])
                    allfeatures.append(dict(sequence=seq,frame=frame,**rec['features']))
                    if frame not in eligible: continue
                    g=gt[frame]; gb=np.array([v.box for v in g],dtype=np.float32).reshape(-1,4); gc=np.array([v.class_id for v in g],dtype=np.float32)
                    row=dict(sequence=seq,frame=frame,gt=len(g),**rec['features'])
                    for name in ap:
                        d=np.array(rec[name],dtype=np.float32).reshape(-1,6)
                        res=evaluate_frame_predictions(d[:,:4],d[:,4],d[:,5],gb,gc,ann.ignored_regions)
                        ap[name].append(tuple(res[k] for k in ('correct','pred_confidences','pred_classes','target_classes')))
                        count=int((res['pred_confidences']>=COUNT_CONF).sum()); row[name+'_count']=count; row[name+'_error']=abs(count-len(g)); row[name+'_ms']=rec[name+'_ms']
                    row['utility']=row['low_error']-row['high_error']; rows.append(row)
            check(seen==len(images) and len(rows)==len(eligible),'Evaluation coverage mismatch'); allrows.extend(rows)
            report=dict(sequence=seq,processed=len(images),evaluated=len(rows),gt=sum(r['gt'] for r in rows),low_mae=float(np.mean([r['low_error'] for r in rows])),high_mae=float(np.mean([r['high_error'] for r in rows])),predictions_sha256=sha(rawpath),peak_cuda_allocated_bytes=oldreports[seq]['peak_cuda_allocated_bytes'] if reused else torch.cuda.max_memory_allocated(),cache_reused=reused)
            if reused:
                for key in ('processed','evaluated','gt','low_mae','high_mae','predictions_sha256'):
                    check(report[key]==oldreports[seq][key],'Reused sequence parity failed: '+seq+' '+key)
            cache_index.append(dict(sequence=seq,path=rawpath.relative_to(REPO).as_posix(),sha256=report['predictions_sha256'],reused=reused))
            write(out/f'{seq}.json',report); reports.append(report); print('Sequence complete:',seq,flush=True)
    check(allrows and len(reports)==40 and len(allfeatures)==sum(r['processed'] for r in reports),'Coverage failure')
    check(verify_inference_provenance(REPO/CKPT)==prov,'Checkpoint changed')
    with (out/'all_frame_features.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(allfeatures[0])); w.writeheader(); w.writerows(allfeatures)
    write(out/'cache_index.json',cache_index)
    with (out/'frame_metrics.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
    u=[r['utility'] for r in allrows]; n=len(u); base=sum(r['low_error'] for r in allrows); high=sum(r['high_error'] for r in allrows)
    def stats(name):
        arr=np.asarray(timings[name]); return dict(mean_ms=float(arr.mean()),p50_ms=float(np.quantile(arr,.5)),p95_ms=float(np.quantile(arr,.95)))
    curves=[]
    for q in BUDGETS:
        k=math.floor(q*n); ix=oracle_indices(u,k); gain=sum(u[i] for i in ix)
        # Random matched to actual oracle selection count, not full budget if oracle abstains.
        random_gains=[sum(u[i] for i in random.Random(seed).sample(range(n),len(ix))) for seed in range(42,62)]
        curves.append(dict(budget=q,selected=len(ix),oracle_mae=(base-gain)/n,relative_mae_reduction=gain/base if base else None,random_matched_mean_mae=(base-float(np.mean(random_gains)))/n,random_seeds=list(range(42,62)),estimated_cascade_ms=stats('low')['mean_ms']+len(ix)/n*stats('high')['mean_ms']))
    ap_summary={name:summarize_ap(*(np.concatenate(parts,axis=0) for parts in zip(*chunks))) for name,chunks in ap.items()}
    gate=curves[1]['relative_mae_reduction']; result=dict(status='TRSR_03_COMPLETE',reused_sequences=5,new_sequences=35,all_frame_features_sha256=sha(out/'all_frame_features.csv'),frame_metrics_sha256=sha(out/'frame_metrics.csv'),cache_index_sha256=sha(out/'cache_index.json'),frames_processed=sum(r['processed'] for r in reports),frames_evaluated=n,gt=sum(r['gt'] for r in allrows),low_mae=base/n,high_mae=high/n,beneficial_frames=sum(x>0 for x in u),harmful_frames=sum(x<0 for x in u),unchanged_frames=sum(x==0 for x in u),oracle=curves,oracle_gate_pass=gate is not None and gate>=.10,ap=ap_summary,latency={k:stats(k) for k in ap},per_sequence=reports,optimizer_steps=0,interpretation='Discovery-40 exposed development; oracle budgets on annotated frames only. Latency combines cached historical and newly measured branches, not a controlled runtime benchmark. All-frame features enable later causal budget evaluation. No deployed router, tracking or independent test evaluated.')
    write(out/'expanded_summary.json',result); print(json.dumps(result,indent=2),flush=True); print('TRSR-03 COMPLETE',flush=True)

if __name__=='__main__': main()
