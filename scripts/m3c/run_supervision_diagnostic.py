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

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    check(not a.output.exists(),'Output already exists; choose a new filename')
    root=a.data_root.resolve(); check(root.name.lower()=='working' and root.parent.name.lower()=='ua-detrac','Expected UA-DETRAC/working root')
    with SPLIT.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    dev=[r['sequence_name'] for r in rows if r['split']=='discovery']; other=[r['sequence_name'] for r in rows if r['split']!='discovery']
    check(len(dev)==len(set(dev))==40 and len(other)==len(set(other))==20 and not set(dev)&set(other),'Discovery split invalid')
    seq=sorted(dev)[0]; check(seq.startswith('MVI_') and seq[4:].isdigit(),'Invalid sequence ID')
    image_dir=root/'DETRAC-Images'/seq
    xml=root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML'/f'{seq}.xml'
    check(image_dir.is_dir() and xml.is_file(),f'Missing development inputs: {image_dir}, {xml}')
    images=sorted(image_dir.glob('img*.jpg'),key=lambda f:int(f.stem[3:]))[:8]
    check(len(images)==8 and all(int(b.stem[3:])==int(c.stem[3:])+1 for c,b in zip(images,images[1:])), 'Need eight contiguous frames')
    verify_inference_provenance(CKPT); _,model,_=load_unfused_source_model(CKPT)
    model.requires_grad_(False); model.eval()
    cfg=dict(vars(DEFAULT_CFG)); orig=model.args; cfg.update(orig if isinstance(orig,dict) else vars(orig)); model.args=SimpleNamespace(**cfg)
    crit=model.init_criterion(); check(crit.class_weights is None,'Class weighting requires explicit burden handling')
    tracker=PerClassByteTrack((0,1)); history=History(max_age=3); records=[]; start=time.perf_counter()
    # First pass: no annotations opened. Store only this small smoke clip in memory.
    for path in images:
        frame=int(path.stem[3:]); image=cv2.imread(str(path)); check(image is not None,'Image decode failed')
        shape=image.shape[:2]; x=preprocess_bgr_unfused(image,model); hw=tuple(x.shape[2:]); r,pad=transform(shape,hw)
        output=model(x); raw=crit.parse_output(output)
        d=nms.non_max_suppression(output,conf_thres=CFG.conf,iou_thres=CFG.nms_iou,classes=None,agnostic=CFG.agnostic_nms,max_det=CFG.max_det,nc=0,end2end=False,rotated=False)[0].detach().cpu().numpy()
        boxes=to_original(d[:,:4],r,pad,shape); keep=valid(boxes); boxes=boxes[keep]; scores=d[keep,4]; classes=d[keep,5].astype(int)
        # New pseudo-label policy: all four source classes, threshold 0.25; tracker uses historical low threshold.
        accepted=scores>=.25; pb=boxes[accepted]; pc=classes[accepted]
        pinput=to_input(pb,r,pad,hw); pk=valid(pinput); pb=pb[pk]; pc=pc[pk]; pinput=pinput[pk]
        pseudo=assign(crit,raw,pinput,pc)
        candidates=history.candidates(frame,pb,pc,shape)
        cb=np.asarray([v[2] for v in candidates],dtype=np.float32).reshape(-1,4); cc=np.asarray([v[0] for v in candidates],dtype=int)
        mask=unresolved_mask(pseudo,to_input(cb,r,pad,hw),cc)
        check(not (mask & pseudo['foreground'][:,None]).any(),'Foreground masked')
        check(not (mask & (pseudo['targets']>0)).any(),'Positive target masked')
        k=np.isin(classes,[0,2]); track=tracker.update(boxes[k],scores[k],np.where(classes[k]==2,1,0),shape); history.ingest(frame,track)
        # Native assignment parity with installed criterion.
        b=torch.as_tensor(pinput,device=x.device); H,W=hw
        xywh=torch.cat(((b[:,:2]+b[:,2:])/2,b[:,2:]-b[:,:2]),1)/torch.tensor([W,H,W,H],device=x.device)
        batch={'batch_idx':torch.zeros(len(b),device=x.device,dtype=torch.long),'cls':torch.as_tensor(pc,device=x.device,dtype=torch.float32).reshape(-1,1),'bboxes':xywh}
        native,_,_=crit.get_assigned_targets_and_loss(raw,batch)
        check(torch.equal(native[0][0].bool(),pseudo['foreground']),'Native foreground parity failed')
        check(torch.equal(native[1][0][pseudo['foreground']],pseudo['target_indices'][pseudo['foreground']]),'Native target index parity failed')
        records.append((frame,shape,hw,r,pad,raw,pseudo,mask,pb,pc,cb,cc))
    # Second pass: offline labels only; no predictions or masks are regenerated.
    ann=parse_sequence_xml(xml); check(ann.sequence_name==seq,'XML sequence mismatch'); allgt=all_boxes(xml); gt=defaultdict(list)
    for g in ann.primary_ground_truth: gt[g.frame_num].append(g)
    results=[]
    for frame,shape,hw,r,pad,raw,pseudo,mask,pb,pc,cb,cc in records:
        if frame not in ann.xml_present_frames: continue
        gb=np.asarray([g.box for g in gt[frame]],dtype=np.float32).reshape(-1,4); gc=np.asarray([0 if g.class_id==0 else 2 for g in gt[frame]],dtype=int)
        gi=to_input(gb,r,pad,hw); k=valid(gi); gb=gb[k]; gc=gc[k]; gi=gi[k]
        reference=assign(crit,raw,gi,gc)
        pp=keep_predictions_outside_ignore(pb,ann.ignored_regions); cp=keep_predictions_outside_ignore(cb,ann.ignored_regions)
        matched=match(pb[pp],pc[pp],gb,gc); missed=sorted(set(range(len(gb)))-{j for _,j in matched})
        cm=match(cb[cp],cc[cp],gb,gc); recovered=match(cb[cp],cc[cp],gb[missed],gc[missed])
        points=pseudo['anchors']; h,w=shape; content=to_input([[0,0,w,h]],r,pad,hw); eligible=inside(points,content).any(1)
        ignored=inside(points,to_input(ann.ignored_regions,r,pad,hw)).any(1); eligible &= ~ignored
        knownbg=~inside(points,to_input(allgt[frame],r,pad,hw)).any(1)
        row=measure(pseudo,reference,mask,missed,eligible,knownbg)
        row.update(frame=frame,gt=len(gb),missed=len(missed),candidates=int(cp.sum()),candidate_matches=len(cm),recovered=len(recovered),anchors=len(points))
        results.append(row)
    check(len(results)>0,'No XML-present smoke frames')
    verify_inference_provenance(CKPT)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f: json.dump({'status':'ENGINEERING_SMOKE_ONLY','sequence':seq,'frames_processed':len(records),'frames_evaluated':len(results),'rows':results,'elapsed_seconds':time.perf_counter()-start,'split_sha256':hashlib.sha256(SPLIT.read_bytes()).hexdigest(),'optimizer_steps':0},f,indent=2)
    print('Native foreground/index parity: PASS'); print('Foreground protection: PASS'); print('Sequence:',seq,'frames:',len(records),'XML-present:',len(results)); print('Output:',a.output); print('M3C-1.4 INTEGRATION SMOKE: PASS')

if __name__=='__main__': main()
