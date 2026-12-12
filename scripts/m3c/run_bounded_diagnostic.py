"""M3C-1.4 integration smoke only. No optimizer, no scientific pilot authorization."""
from pathlib import Path
import argparse, csv, sys, json, hashlib, time
from types import SimpleNamespace
from collections import defaultdict
import xml.etree.ElementTree as ET

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
import cv2
import numpy as np
import torch
from ultralytics.utils import DEFAULT_CFG, nms
from scripts.run_exp036.unfused_inference import load_unfused_source_model, preprocess_bgr_unfused
from scripts.run_exp035.tracking_adapter import PerClassByteTrack
from src.ua_detrac.inference import verify_inference_provenance, FROZEN_INFERENCE_CONFIG as CFG
from src.ua_detrac.annotations import parse_sequence_xml
from src.ua_detrac.geometry import xml_ltwh_to_xyxy
from src.ua_detrac.evaluator import keep_predictions_outside_ignore
from src.trackguard_tta.native_assignment import assign
from src.trackguard_tta.supervision_states import inside, unresolved_mask, measure
from src.trackguard_tta.trajectory_evidence import History, iou

CKPT=REPO/'experiments/EXP-001_YOLO11s_D0_ClearDay_Train/weights/best.pt'
SPLIT=REPO/'experiments/milestone_3B_update_quality/analysis/M3B-A/sequence_split.csv'

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def transform(shape, tensor_shape):
    h,w=shape; H,W=tensor_shape
    r=min(CFG.imgsz/h,CFG.imgsz/w)
    left=round((W-round(w*r))/2-0.1); top=round((H-round(h*r))/2-0.1)
    check(left>=0 and top>=0,'Invalid letterbox geometry')
    return r,np.array([left,top,left,top],dtype=np.float32)

def to_input(boxes,r,pad,shape):
    H,W=shape; a=np.asarray(boxes,dtype=np.float32).reshape(-1,4)*r+pad
    a=np.clip(a,[0,0,0,0],[W,H,W,H]).astype(np.float32)
    return a

def to_original(boxes,r,pad,shape):
    h,w=shape; return np.clip((boxes-pad)/r,[0,0,0,0],[w,h,w,h]).astype(np.float32)

def valid(boxes): return (boxes[:,2:]>boxes[:,:2]).all(1)

def match(pboxes,pclasses,gboxes,gclasses):
    """Greedy one-to-one IoU descending; deterministic tie ordering. Diagnostic only."""
    m=iou(pboxes,gboxes); m=np.where(np.asarray(pclasses)[:,None]==np.asarray(gclasses)[None,:],m,-1)
    pairs=[]
    for k in np.argsort(-m.ravel(),kind='stable'):
        i,j=np.unravel_index(k,m.shape)
        if m[i,j]<.5: break
        if any(i==a or j==b for a,b in pairs): continue
        pairs.append((i,j))
    return pairs

def all_boxes(xml):
    """All annotated vehicle types are excluded from conservative background proxy."""
    out=defaultdict(list)
    for frame in ET.parse(xml).getroot().findall('frame'):
        for b in frame.findall('target_list/target/box'):
            out[int(frame.attrib['num'])].append(xml_ltwh_to_xyxy(*[float(b.attrib[k]) for k in ('left','top','width','height')]))
    return out

# Engineering-only runner until pilot protocol approval. No optimizer.
import random
from copy import deepcopy
from collections import Counter

SPLIT_HASH='32fe324df942a2e12127bf6836c846fa5036a3660387406845e69e10c32d3b21'
STRATEGIES=('uncertainty','stationary','linear')

def stationary(history,frame,pb,pc,shape):
    clone=deepcopy(history)
    for key,obs in clone.history.items():
        if len(obs)==2:
            clone.history[key]=[(obs[0][0],obs[1][1].copy()),obs[1]]
    return clone.candidates(frame,pb,pc,shape)

def temporal_tests():
    def ingest(h,t,box=None,primary=0):
        result=SimpleNamespace(output_track_ids=[] if box is None else [7],output_boxes=[] if box is None else [box])
        h.ingest(t,SimpleNamespace(per_class={primary:result}))
    empty=np.empty((0,4)); ec=np.empty(0,dtype=int); shape=(100,100)
    h=History(3); ingest(h,1,[10,10,20,20]); check(not h.candidates(2,empty,ec,shape),'One observation extrapolated')
    ingest(h,2,[12,10,22,20]); c=h.candidates(3,empty,ec,shape)
    check(len(c)==1 and np.allclose(c[0][2],[14,10,24,20]),'Linear motion wrong')
    s=stationary(h,3,empty,ec,shape); check(np.allclose(s[0][2],[12,10,22,20]),'Stationary prediction wrong')
    check(not h.candidates(3,[c[0][2]],[0],shape),'Accepted same class not suppressed')
    check(len(h.candidates(3,[c[0][2]],[2],shape))==1,'Other class suppressed candidate')
    check(not h.candidates(6,empty,ec,shape),'Expired history used')
    check(not History(3).candidates(3,empty,ec,shape),'Sequence reset failed')
    ingest(h,3,[14,10,24,20]); check(np.allclose(c[0][2],[14,10,24,20]),'Past candidate mutated')
    try: h.candidates(3,empty,ec,shape)
    except ValueError: pass
    else: raise RuntimeError('Nonchronological candidate accepted')
    try: ingest(h,3)
    except ValueError: pass
    else: raise RuntimeError('Duplicate ingest accepted')
    b=History(3); ingest(b,1,[10,10,20,20],1); ingest(b,2,[10,10,20,20],1)
    check(b.candidates(3,empty,ec,shape)[0][0]==2,'Bus mapping wrong')
    print('Temporal synthetic checks: PASS')

def evaluate(record,ann,allgt,gt,crit):
    frame,shape,hw,r,pad,raw,pseudo,pb,pc,strategies=record
    if frame not in ann.xml_present_frames: return None
    gb=np.asarray([g.box for g in gt[frame]],dtype=np.float32).reshape(-1,4); gc=np.asarray([0 if g.class_id==0 else 2 for g in gt[frame]],dtype=int)
    gi=to_input(gb,r,pad,hw); k=valid(gi); gb=gb[k]; gc=gc[k]; gi=gi[k]
    reference=assign(crit,raw,gi,gc)
    pp=keep_predictions_outside_ignore(pb,ann.ignored_regions)
    matched=match(pb[pp],pc[pp],gb,gc); missed=sorted(set(range(len(gb)))-{j for _,j in matched})
    points=pseudo['anchors']; h,w=shape
    eligible=inside(points,to_input([[0,0,w,h]],r,pad,hw)).any(1)
    eligible &= ~inside(points,to_input(ann.ignored_regions,r,pad,hw)).any(1)
    knownbg=~inside(points,to_input(allgt[frame],r,pad,hw)).any(1)
    # Same four-class normalization as native BCE; evaluated burden restricted to car/bus.
    primary=torch.zeros_like(pseudo['targets'],dtype=torch.bool); primary[:,[0,2]]=True
    neg=(pseudo['targets']==0)&eligible[:,None]&primary
    burden=pseudo['logits'].sigmoid()/pseudo['denominator']*crit.hyp.cls
    rows={}
    for name,(cb,cc,mask) in strategies.items():
        cp=keep_predictions_outside_ignore(cb,ann.ignored_regions)
        cm=match(cb[cp],cc[cp],gb,gc)
        recovered=sum(j in missed for _,j in cm)
        row=measure(pseudo,reference,mask,missed,eligible,knownbg)
        for key in ('negative_logit_gradient_proxy','protected_gradient_proxy'): row[key]*=float(crit.hyp.cls)
        row.update(gt=len(gb),missed=len(missed),candidates=int(cp.sum()),candidate_matches=len(cm),recovered=recovered,anchors=len(points),total_negative_burden=float(burden[neg].sum()),total_masked_burden=float(burden[neg&mask].sum()))
        rows[name]=row
    return rows

def summarize(c):
    def ratio(n,d): return c[n]/c[d] if c[d] else None
    return dict(c,miss_rate=ratio('missed','gt'),recovery=ratio('recovered','missed'),precision=ratio('candidate_matches','candidates'),protection=ratio('protected','missed_object_discrepancies'),background_suppression=ratio('background_proxy_suppressed','background_proxy_negatives'),error_burden_fraction=ratio('negative_logit_gradient_proxy','total_negative_burden'),protected_burden_fraction=ratio('protected_gradient_proxy','total_negative_burden'))

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--engineering',action='store_true',required=True); a=p.parse_args()
    temporal_tests(); check(not a.output.exists(),'Output exists')
    root=a.data_root.resolve(); check(root.name.lower()=='working' and root.parent.name.lower()=='ua-detrac','Invalid dataset root')
    check(hashlib.sha256(SPLIT.read_bytes()).hexdigest()==SPLIT_HASH,'Discovery split fingerprint changed')
    with SPLIT.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    dev=sorted(r['sequence_name'] for r in rows if r['split']=='discovery'); other=[r['sequence_name'] for r in rows if r['split']!='discovery']
    check(len(dev)==len(set(dev))==40 and len(other)==len(set(other))==20 and not set(dev)&set(other),'Invalid split')
    proposed=sorted(random.Random(42).sample(dev,5)); print('Prospective five-sequence selection:',proposed,flush=True)
    # Engineering only: same known smoke sequence, first 24 frames, 3 bounded chunks.
    seq=dev[0]; check(seq=='MVI_20011','Unexpected smoke sequence')
    image_dir=root/'DETRAC-Images'/seq; xml=root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML'/f'{seq}.xml'
    images=sorted(image_dir.glob('img*.jpg'),key=lambda f:int(f.stem[3:]))[:24]
    check(len(images)==24 and all(int(b.stem[3:])==int(c.stem[3:])+1 for c,b in zip(images,images[1:])), 'Need contiguous frames')
    verify_inference_provenance(CKPT); _,model,_=load_unfused_source_model(CKPT); model.requires_grad_(False); model.eval()
    cfg=dict(vars(DEFAULT_CFG)); orig=model.args; cfg.update(orig if isinstance(orig,dict) else vars(orig)); model.args=SimpleNamespace(**cfg)
    crit=model.init_criterion(); check(crit.class_weights is None,'Unexpected class weights')
    tracker=PerClassByteTrack((0,1)); history=History(3); totals={n:Counter() for n in STRATEGIES}; evaluated=0; ann=None; start=time.perf_counter(); max_buffer=0
    for offset in range(0,len(images),8):
        records=[]
        for path in images[offset:offset+8]:
            frame=int(path.stem[3:]); image=cv2.imread(str(path)); check(image is not None,'Decode failed')
            shape=image.shape[:2]; x=preprocess_bgr_unfused(image,model); hw=tuple(x.shape[2:]); r,pad=transform(shape,hw)
            output=model(x); raw=crit.parse_output(output)
            d=nms.non_max_suppression(output,conf_thres=CFG.conf,iou_thres=CFG.nms_iou,classes=None,agnostic=CFG.agnostic_nms,max_det=CFG.max_det,nc=0,end2end=False,rotated=False)[0].detach().cpu().numpy()
            boxes=to_original(d[:,:4],r,pad,shape); k=valid(boxes); boxes=boxes[k]; scores=d[k,4]; classes=d[k,5].astype(int)
            accepted=scores>=.25; pb=boxes[accepted]; pc=classes[accepted]; pi=to_input(pb,r,pad,hw); k=valid(pi); pb=pb[k]; pc=pc[k]; pi=pi[k]
            pseudo=assign(crit,raw,pi,pc)
            choices={'stationary':stationary(history,frame,pb,pc,shape),'linear':history.candidates(frame,pb,pc,shape)}
            low=(scores>=.10)&(scores<.25)&np.isin(classes,[0,2]); choices['uncertainty']=[(int(c),0,b,0) for b,c in zip(boxes[low],classes[low])]
            strategies={}
            for name,candidates in choices.items():
                cb=np.asarray([v[2] for v in candidates],dtype=np.float32).reshape(-1,4); cc=np.asarray([v[0] for v in candidates],dtype=int)
                mask=unresolved_mask(pseudo,to_input(cb,r,pad,hw),cc)
                check(not (mask&pseudo['foreground'][:,None]).any() and not (mask&(pseudo['targets']>0)).any(),'Foreground protection failed')
                strategies[name]=(cb,cc,mask)
            k=np.isin(classes,[0,2]); track=tracker.update(boxes[k],scores[k],np.where(classes[k]==2,1,0),shape); history.ingest(frame,track)
            records.append((frame,shape,hw,r,pad,raw,pseudo,pb,pc,strategies))
        max_buffer=max(max_buffer,len(records)); check(max_buffer<=8,'Buffer exceeded')
        # Offline analysis reads only the authorized sequence. No result feeds tracker or masks.
        if ann is None:
            ann=parse_sequence_xml(xml); check(ann.sequence_name==seq,'XML mismatch'); allgt=all_boxes(xml); gt=defaultdict(list)
            for g in ann.primary_ground_truth: gt[g.frame_num].append(g)
        for record in records:
            result=evaluate(record,ann,allgt,gt,crit)
            if result is None: continue
            evaluated+=1
            for name,row in result.items(): totals[name].update(row)
        del record,records,raw,pseudo,output,x,strategies
        print('Chunk complete:',offset+8,'/24',flush=True)
    check(evaluated>0,'No evaluated frames'); verify_inference_provenance(CKPT)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(status='ENGINEERING_ONLY',sequence=seq,proposed_pilot_sequences=proposed,frames_processed=len(images),frames_evaluated=evaluated,max_buffer_frames=max_buffer,optimizer_steps=0,elapsed_seconds=time.perf_counter()-start,strategies={n:summarize(c) for n,c in totals.items()})
    with a.output.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2,allow_nan=False)); print('M3C-1.5 ENGINEERING CHECK: PASS')

if __name__=='__main__': main()
