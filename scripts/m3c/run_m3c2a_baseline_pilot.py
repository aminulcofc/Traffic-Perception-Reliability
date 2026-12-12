"""M3C-2A fixed-source feasibility pilot. No optimizer, no independent test access."""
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

# Fixed-source feasibility baselines. No optimizer.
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
        row.update(gt=len(gb),missed=len(missed),candidates=int(cp.sum()),candidate_matches=len(cm),recovered=recovered,masked_eligible_negatives=int((neg&mask).sum()),eligible_negatives=int(neg.sum()),anchors=len(points),total_negative_burden=float(burden[neg].sum()),total_masked_burden=float(burden[neg&mask].sum()))
        rows[name]=row
    return rows

def summarize(c):
    def ratio(n,d): return c[n]/c[d] if c[d] else None
    return dict(c,miss_rate=ratio('missed','gt'),recovery=ratio('recovered','missed'),precision=ratio('candidate_matches','candidates'),missed_candidate_precision=ratio('recovered','candidates'),mask_coverage=ratio('masked_eligible_negatives','eligible_negatives'),protection=ratio('protected','missed_object_discrepancies'),background_suppression=ratio('background_proxy_suppressed','background_proxy_negatives'),error_burden_fraction=ratio('negative_logit_gradient_proxy','total_negative_burden'),protected_burden_fraction=ratio('protected_gradient_proxy','total_negative_burden'))


PILOT_SEQUENCES = ('MVI_20034','MVI_20065','MVI_39931','MVI_40131','MVI_40152')
DEPENDENCY_HASHES = {'src/ua_detrac/annotations.py': '34736f226f3187b5b8b8045a51ba87afeceffcd75e71476a1caf234ab3b8351e', 'src/ua_detrac/evaluator.py': 'f5d6ea335e0e6ad2656736484b1307a9db6b56513b42ce1bcb09d1407ac6c57f', 'src/ua_detrac/geometry.py': '95cb1572bf4c0e6e8f957cf38e3a2d250501be1671a80ed5af63b3a8c0e95f33', 'src/ua_detrac/inference.py': '9235899025ebabe2bcac326d67fe4ffd3638b3295257ce0902930bd5c432bbbd', 'src/ua_detrac/metrics.py': '2844ba86e0878e4c4a9a5511fd28724f3e5264ab5bc6f13f2288e155ca0f062b', 'src/ua_detrac/provenance.py': '2f9121380254c303fbf5de9eef8ec925e8dd18f187b557128eeafd7e38bbf017', 'src/ua_detrac/taxonomy.py': 'f0642659a3970b547716214e2642a88158356141e7f9c3a14c8b39de4c6984ec', 'scripts/run_exp035/tracking_adapter.py': 'a42392f2b5f9217de61c221aa5af760b9373a63103f2d156195c72e83976f3db', 'scripts/run_exp036/unfused_inference.py': '66bf0c7f6bfec1d9a81a87d5458dca038635b9f120b0c25ab5af2ad271e77a3e', 'src/trackguard_tta/native_assignment.py': 'cbb3abad3d6bb48bca92e1524a432a9fa80e4cbb93afaee0e300aa2643a1e4ca', 'src/trackguard_tta/supervision_states.py': 'b7df3b70d7f624fc17c7aa7b7324cc771abe88a3a29a18002058ca03132bb268', 'src/trackguard_tta/trajectory_evidence.py': 'b56b90dcb7f86a6a8a756b05886eb8c9e584339ca3f731cb955db0ca5a6a8b46', 'scripts/m3c/run_bounded_diagnostic.py': 'd644bf68ce09b02a9b47b53d5264c16264d28faba1ef14744e1a9b394275fbbc'}

def verify_dependencies():
    for rel, expected in DEPENDENCY_HASHES.items():
        check(hashlib.sha256((REPO/rel).read_bytes()).hexdigest()==expected, 'Dependency changed: '+rel)

def write_json(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')

def run_sequence(seq, root, model, crit):
    check(seq in PILOT_SEQUENCES,'Unauthorized sequence')
    image_dir=root/'DETRAC-Images'/seq
    xml=root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML'/f'{seq}.xml'
    check(image_dir.is_dir() and xml.is_file(),'Missing pilot inputs: '+seq)
    check(image_dir.resolve().is_relative_to((root/'DETRAC-Images').resolve()),'Image path escaped root')
    check(xml.resolve().is_relative_to((root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML').resolve()),'XML path escaped root')
    images=sorted(image_dir.glob('img*.jpg'),key=lambda f:int(f.stem[3:]))
    frame_ids={int(p.stem[3:]) for p in images}
    check(len(images)>0 and len(frame_ids)==len(images),'Missing or duplicate frames')
    check(min(frame_ids)==1 and max(frame_ids)==len(images),'Noncontiguous sequence: '+seq)
    print('Sequence:',seq,'frames:',len(images),flush=True)
    torch.cuda.reset_peak_memory_stats()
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
            check(set(ann.xml_present_frames).issubset(frame_ids),'XML frame without image')
            ann.xml_present_frames=set(ann.xml_present_frames)
            for g in ann.primary_ground_truth: gt[g.frame_num].append(g)
        for record in records:
            result=evaluate(record,ann,allgt,gt,crit)
            if result is None: continue
            evaluated+=1
            for name,row in result.items(): totals[name].update(row)
        del record,records,raw,pseudo,output,x,strategies,mask,result
        if (offset // 8 + 1) % 32 == 0 or offset + 8 >= len(images):
            print(seq, 'processed', min(offset+8,len(images)), '/',len(images),flush=True)
    check(evaluated>0 and evaluated==len(ann.xml_present_frames),'Evaluation frame coverage mismatch')
    for name,c in totals.items():
        check(0<=c['recovered']<=c['missed']<=c['gt'],'Invalid recovery counts')
        check(0<=c['candidate_matches']<=c['candidates'],'Invalid candidate counts')
        check(c['recovered']<=c['candidate_matches'],'Invalid matched recovery counts')
        check(0<=c['protected']<=c['missed_object_discrepancies']<=c['discrepancies'],'Invalid assignment counts')
        check(0<=c['background_proxy_suppressed']<=c['background_proxy_negatives'],'Invalid background counts')
    check(all(totals[n]['missed']==totals['linear']['missed'] and totals[n]['discrepancies']==totals['linear']['discrepancies'] for n in STRATEGIES),'Inconsistent shared baseline')
    return dict(sequence=seq,frames_processed=len(images),frames_evaluated=evaluated,frames_without_xml=len(images)-evaluated,invalid_ignored_regions=len(ann.invalid_ignored_regions),max_buffer_frames=max_buffer,elapsed_seconds=time.perf_counter()-start,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),strategies={n:summarize(c) for n,c in totals.items()}),totals

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--approve-pilot',action='store_true',required=True)
    a=p.parse_args()
    check(a.approve_pilot,'Explicit pilot approval required')
    verify_dependencies()
    temporal_tests()
    check(torch.cuda.is_available(),'CUDA unavailable')
    root=a.data_root.resolve()
    check(root.name.lower()=='working' and root.parent.name.lower()=='ua-detrac','Invalid dataset root')
    check(hashlib.sha256(SPLIT.read_bytes()).hexdigest()==SPLIT_HASH,'Discovery split fingerprint changed')
    with SPLIT.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    dev=sorted(r['sequence_name'] for r in rows if r['split']=='discovery')
    other=[r['sequence_name'] for r in rows if r['split']!='discovery']
    check(len(dev)==len(set(dev))==40 and len(other)==len(set(other))==20 and not set(dev)&set(other),'Invalid split')
    check(tuple(sorted(random.Random(42).sample(dev,5)))==PILOT_SEQUENCES,'Pilot membership mismatch')
    check('MVI_20011' not in PILOT_SEQUENCES,'Engineering sequence in pilot')
    provenance=verify_inference_provenance(CKPT)
    # Keep new pilot results separate from historical experiments; no numeric EXP ID assigned.
    out=a.output_dir.resolve()
    check(out.is_relative_to((REPO/'experiments/milestone_3C_trackguard').resolve()),'Output outside M3C')
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(status='FROZEN_BEFORE_PILOT',stage='M3C-2A',sequences=list(PILOT_SEQUENCES),selection_seed=42,population='full chronological frames of five Discovery-40 sequences',split_sha256=SPLIT_HASH,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),dependency_sha256=DEPENDENCY_HASHES,provenance=provenance,pseudo_confidence=0.25,uncertainty_confidence_interval='[0.10,0.25)',nms_confidence=CFG.conf,nms_iou=CFG.nms_iou,max_det=CFG.max_det,matching_iou=0.5,trajectory_max_age=3,buffer_frames=8,strategies=list(STRATEGIES),native_baseline='shared unmasked pseudo assignment',reference='car/bus only; offline; ignore filtering as in engineering runner',precision_definition='matched eligible candidates / all eligible candidates; includes already detected references',missed_candidate_precision_definition='recovered missed references / all eligible candidates',gates=dict(recovery=0.10,precision=0.80,protection=0.25,background_suppression=0.05),optimizer_steps=0,torch_version=torch.__version__,gpu=torch.cuda.get_device_name(0))
    write_json(out/'protocol.json',protocol)
    print('Protocol frozen:',out/'protocol.json',flush=True)
    _,model,_=load_unfused_source_model(CKPT)
    model.requires_grad_(False); model.eval()
    cfg=dict(vars(DEFAULT_CFG)); orig=model.args; cfg.update(orig if isinstance(orig,dict) else vars(orig)); model.args=SimpleNamespace(**cfg)
    crit=model.init_criterion(); check(crit.class_weights is None,'Unexpected class weights')
    total={n:Counter() for n in STRATEGIES}; reports=[]
    for seq in PILOT_SEQUENCES:
        report, counts=run_sequence(seq,root,model,crit)
        write_json(out/f'{seq}.json',report)
        reports.append(report)
        for n in STRATEGIES: total[n].update(counts[n])
        print('Sequence complete:',seq,flush=True)
    verify_inference_provenance(CKPT); verify_dependencies()
    pooled={n:summarize(c) for n,c in total.items()}
    screens={}
    for n,r in pooled.items():
        tests={k:None if r[k] is None else (r[k]<=v if k=='background_suppression' else r[k]>=v) for k,v in protocol['gates'].items()}
        screens[n]=dict(criteria=tests,all_proxy_gates_met=all(v is True for v in tests.values()))
    report=dict(status='M3C_2A_BASELINE_PILOT_COMPLETE',sequences=list(PILOT_SEQUENCES),frames_processed=sum(r['frames_processed'] for r in reports),frames_evaluated=sum(r['frames_evaluated'] for r in reports),frames_without_xml=sum(r['frames_without_xml'] for r in reports),max_buffer_frames=max(r['max_buffer_frames'] for r in reports),optimizer_steps=0,elapsed_seconds=sum(r['elapsed_seconds'] for r in reports),peak_cuda_allocated_bytes=max(r['peak_cuda_allocated_bytes'] for r in reports),pooled=pooled,screening=screens,per_sequence=reports,interpretation='Baseline screening only; background and gradient metrics are proxies; no delayed correction or learning evaluated.')
    write_json(out/'pilot_summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='per_sequence'},indent=2,allow_nan=False))
    print('M3C-2A BASELINE PILOT: COMPLETE',flush=True)

if __name__=='__main__': main()
