"""B7: extract Discovery-only object match labels from frozen prediction caches.
No detector inference, no test XML access. Output compressed numeric arrays for isotonic fit.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
REPO=Path(__file__).resolve().parents[2]
HASHES={'expanded_summary.json':'454b2f6ab23d1761556ec5d431d263f67a416c9747d16537c703dceb1cbe311a','cache_index.json':'5054200ed2e6144cb7adee7f7270adb7568beeac28c824112277beb7f7041b2c','frame_metrics.csv':'b23ae432dcd6bea3ed6ec591e91d5516505143923073ae14a17a747fd2844ec7','protocol.json':'e7ff484d3bee573c958ec9d3b7a8caf0bd0dad619eea74d201e5eb9974d4d532'}
SPLIT='experiments/milestone_3B_update_quality/analysis/M3B-A/sequence_split.csv'
SPLIT_HASH='32fe324df942a2e12127bf6836c846fa5036a3660387406845e69e10c32d3b21'
T=(10,15,20,25,30,40,50,60,70,80,90)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def match(d,g,c):
    """Stable descending confidence, same-class greedy maximum IoU, one-to-one."""
    d=np.asarray(d,dtype=np.float32).reshape(-1,6);g=np.asarray(g,dtype=np.float32).reshape(-1,4);c=np.asarray(c).reshape(-1)
    result=np.zeros(len(d),dtype=np.uint8)
    if not len(d) or not len(g):return result
    inter=np.maximum(0,np.minimum(d[:,None,2:4],g[None,:,2:4])-np.maximum(d[:,None,:2],g[None,:,:2])).prod(2)
    da=(d[:,2:4]-d[:,:2]).prod(1);ga=(g[:,2:4]-g[:,:2]).prod(1);iou=inter/np.maximum(da[:,None]+ga[None,:]-inter,1e-12)
    iou[d[:,5,None]!=c[None,:]]=-1
    for i in np.argsort(-d[:,4],kind='stable'):
        j=int(np.argmax(iou[i]))
        if iou[i,j]>=.5:result[i]=1;iou[:,j]=-1
    return result

def selftest():
    d=np.array([[0,0,10,10,.2,0],[0,0,10,10,.9,0],[0,0,10,10,.95,1],[20,20,30,30,.6,1]],np.float32);g=np.array([[0,0,10,10],[20,20,30,30]],np.float32)
    check(match(d,g,[0,1]).tolist()==[0,1,0,1],'Match ordering/class test');check(match(d,[],[]).sum()==0,'Empty GT');check(len(match([],g,[0,1]))==0,'Empty detections');check(match([[0,0,5,10,.5,0]],g,[0,1]).tolist()==[1],'IoU boundary');print('Synthetic probability-label tests: PASS',flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ['data-root','cache-dir','roi-dir','output-dir']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();selftest();sys.path.insert(0,str(REPO));from src.ua_detrac.annotations import parse_sequence_xml;from src.ua_detrac.evaluator import keep_predictions_outside_ignore as keep
    root=a.data_root.resolve();cache=a.cache_dir.resolve();roi=a.roi_dir.resolve();out=a.output_dir.resolve();trsr=(REPO/'experiments/milestone_trsr').resolve();check(all(p.is_relative_to(trsr) for p in [cache,roi,out]),'TRSR path constraint');check(root.name.lower()=='working' and root.parent.name.lower()=='ua-detrac','Working root')
    for n,h in HASHES.items():check(sha(cache/n)==h,'Cache fingerprint '+n)
    check(sha(roi/'roi_all_frame_features.csv')=='759c5bdc9ad59f7f916fa73648f80ec990a9f28694ee98f8d48e40d0b07162cc','ROI fingerprint');check(sha(roi/'static_regions.json')=='7f908d99abe4d529b8ae0aafcb324f10b612f43071c38b05ae314abef02e5ffa','Static region fingerprint')
    check(sha(REPO/SPLIT)==SPLIT_HASH,'Split fingerprint');dev={r['sequence_name'] for r in csv.DictReader((REPO/SPLIT).open(encoding='utf-8-sig',newline='')) if r['split']=='discovery'};check(len(dev)==40,'Discovery population')
    proto=json.loads((cache/'protocol.json').read_text());deps={}
    for n in ['src/ua_detrac/annotations.py','src/ua_detrac/geometry.py','src/ua_detrac/evaluator.py','src/ua_detrac/metrics.py']:
        h=sha(REPO/n);check(h==proto['dependencies'][n],'Dependency fingerprint '+n);deps[n]=h
    idx=json.loads((cache/'cache_index.json').read_text());check(len(idx)==40 and {e['sequence'] for e in idx}==dev,'Index population');reports={r['sequence']:r for r in json.loads((cache/'expanded_summary.json').read_text())['per_sequence']};regions=json.loads((roi/'static_regions.json').read_text());check(set(regions)==dev,'Regions population')
    refs={(r['sequence'],int(r['frame'])):(int(r['gt']),int(r['low_count'])) for r in csv.DictReader((cache/'frame_metrics.csv').open(newline='',encoding='utf8'))};check(len(refs)==53519,'Reference coverage')
    roi_counts={(r['sequence'],int(r['frame'])):tuple(int(r[f'roi_{c}_ge_{t}']) for c in ['car','bus'] for t in T) for r in csv.DictReader((roi/'roi_all_frame_features.csv').open(newline='',encoding='utf8'))};check(len(roi_counts)==54864,'ROI coverage')
    out.mkdir(parents=True,exist_ok=False);(out/'protocol.json').write_text(json.dumps({'stage':'TRSR08B B7 development label extraction','population':sorted(dev),'cache_hashes':HASHES,'dependencies':deps,'runner_sha256':sha(__file__),'matching':'stable descending score, greedy maximum same-class IoU >= .5, one-to-one','minimum_score':.10,'static_region_policy':'existing frozen evaluator, union coverage >= .50 suppressed','independent_test_access':False},indent=2))
    frames=[];scores=[];classes=[];labels=[];rowids=[];xml_hashes={};processed=0
    for e in sorted(idx,key=lambda v:v['sequence']):
        seq=e['sequence'];raw=(REPO/e['path']).resolve();check(raw.is_relative_to(trsr) and raw.name==seq+'_predictions.jsonl','Cache path');check(sha(raw)==e['sha256']==reports[seq]['predictions_sha256'],'Cache hash '+seq)
        xml=root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML'/f'{seq}.xml';xml_hashes[seq]=sha(xml);ann=parse_sequence_xml(xml);check(ann.sequence_name==seq,'Annotation name');check(np.array_equal(np.asarray(ann.ignored_regions).reshape(-1,4),np.asarray(regions[seq]['boxes']).reshape(-1,4)),'Static ROI parity '+seq);eligible=set(ann.xml_present_frames);gt=defaultdict(list)
        for g in ann.primary_ground_truth:gt[g.frame_num].append(g)
        n=0;seen=set()
        with raw.open(encoding='utf8') as src:
            for line in src:
                rec=json.loads(line);n+=1;check(rec['frame']==n,'Frame order');key=(seq,n)
                if n not in eligible:check(key not in refs,'Missing annotation parity');continue
                seen.add(n);d=np.asarray(rec['low'],dtype=np.float32).reshape(-1,6);check(np.isfinite(d).all() and np.isin(d[:,5],[0,1]).all(),'Detection validity');d=d[d[:,4]>=.10];d=d[keep(d[:,:4],ann.ignored_regions)];counts=tuple(int(((d[:,5]==c)&(d[:,4]>=t/100)).sum()) for c in [0,1] for t in T);check(counts==roi_counts[key],'Confidence histogram parity '+str(key));g=gt[n];check((len(g),int((d[:,4]>=.25).sum()))==refs[key],'Count parity '+str(key));l=match(d,[v.box for v in g],[v.class_id for v in g]);row=len(frames);frames.append((seq,n,len(g)));scores.append(d[:,4].copy());classes.append(d[:,5].astype(np.uint8));labels.append(l);rowids.append(np.full(len(d),row,dtype=np.int32))
        check(n==reports[seq]['processed'] and seen==eligible,'Sequence coverage '+seq);processed+=n;print(seq,n,'probability labels complete',flush=True)
    check(processed==54864 and len(frames)==53519,'Final coverage');sc=np.concatenate(scores);cl=np.concatenate(classes);lab=np.concatenate(labels);ri=np.concatenate(rowids);check(len(sc)==len(cl)==len(lab)==len(ri),'Array parity');np.savez_compressed(out/'probability_development.npz',sequence=np.asarray([f[0] for f in frames],dtype='U12'),frame=np.asarray([f[1] for f in frames],dtype=np.int32),gt=np.asarray([f[2] for f in frames],dtype=np.int32),score=sc,vehicle_class=cl,matched=lab,frame_row=ri)
    summary={'status':'B7_DEVELOPMENT_EXTRACTION_COMPLETE','frames_processed':processed,'frames_evaluated':len(frames),'detections':len(sc),'matches':int(lab.sum()),'per_class':{str(c):{'detections':int((cl==c).sum()),'matches':int(lab[cl==c].sum())} for c in [0,1]},'npz_sha256':sha(out/'probability_development.npz'),'xml_sha256':xml_hashes,'detector_inference_rerun':False,'independent_test_access':False};(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('TRSR08B B7 EXTRACTION: PASS',flush=True)
if __name__=='__main__':main()
