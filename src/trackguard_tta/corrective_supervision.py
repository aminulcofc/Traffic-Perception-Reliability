"""Fixed-lag causal corrective-label proposals (development pilot, no learning)."""
from collections import defaultdict
import numpy as np
from .trajectory_evidence import iou


def overlap(box, boxes):
    return iou([box], np.asarray(boxes).reshape(-1,4))[0]


def proposal(c, box, score, **extra):
    return dict(cls=int(c), box=np.asarray(box,dtype=float).tolist(), score=float(score), **extra)


def dedup(items):
    out=[]
    for p in sorted(items,key=lambda p:-p['score']):
        same=[q['box'] for q in out if q['cls']==p['cls']]
        if len(same) and overlap(p['box'],same).max()>=.5: continue
        out.append(p)
    return out


class CorrectiveHistory:
    """At arrival t, generate candidates for t using past high-score observations;
    close candidates for older frames with same-ID high-score observations at t.
    No labels, images or tensors retained. Emit each frame once after lag K.
    """
    def __init__(self, lag=3):
        self.lag=lag; self.last=None; self.history={}; self.pending={}
        self.max_pending=0

    def step(self,t,shape,pb,pc,low,observed,baselines,tensor_shape=None):
        if self.last is not None and t!=self.last+1: raise ValueError('Noncontiguous frame')
        # observed: high-score, current, class-specific tracker matches only.
        if any(k[0] not in (0,2) for k in observed): raise ValueError('Unexpected class')
        h,w=shape
        def clip(b): return np.clip(b,[0,0,0,0],[w,h,w,h])
        def accepted(c,b,boxes,classes):
            same=np.asarray(boxes).reshape(-1,4)[np.asarray(classes)==c]
            return len(same)>0 and overlap(b,same).max()>=.5
        # Start unresolved candidates from prior observations. Two high observations
        # required, even if the current tracker emits a low-score observation.
        seeds={}
        for key,obs in self.history.items():
            if len(obs)<2: continue
            s0,b0,_=obs[-2]; s1,b1,conf=obs[-1]
            if not 1<=t-s1<=self.lag: continue
            c,tid=key
            pred=clip(b1+(b1-b0)*((t-s1)/(s1-s0)))
            if np.any(pred[2:]<=pred[:2]) or accepted(c,pred,pb,pc): continue
            # A current high-confidence same-ID observation is not a missing observation.
            if key in observed: continue
            seeds[key]=(s1,b1.copy(),conf)
        # Verify pending candidates at first high-score reappearance (not best future match).
        for s,rec in self.pending.items():
            if not 1<=t-s<=self.lag: continue
            for key,(left,b0,conf0) in list(rec['seeds'].items()):
                if key not in observed: continue
                del rec['seeds'][key]
                b1,conf1=observed[key]; c,tid=key
                H,W=rec['shape']; b=np.clip(b0+(b1-b0)*((s-left)/(t-left)),[0,0,0,0],[W,H,W,H])
                if np.any(b[2:]<=b[:2]) or accepted(c,b,rec['pb'],rec['pc']): continue
                meta=dict(track_id=int(tid),left_frame=int(left),verified_frame=int(t),lag=int(t-s))
                rec['strategies']['interpolation'].append(proposal(c,b,min(conf0,conf1),**meta))
                candidates=[p for p in rec['low'] if p['cls']==c]
                if not candidates: continue
                ovs=overlap(b,[p['box'] for p in candidates]); j=int(np.argmax(ovs)); p=candidates[j]
                if ovs[j]<.5 or accepted(c,p['box'],rec['pb'],rec['pc']): continue
                # Historical detector localization is corroborated by interpolation.
                rec['strategies']['verified'].append(proposal(c,p['box'],min(conf0,conf1)*float(ovs[j])*p['score'],agreement=float(ovs[j]),**meta))
        # Update history only after generating current-frame seeds.
        self.history={k:v for k,v in self.history.items() if t-v[-1][0]<=self.lag}
        for key,(box,conf) in observed.items():
            self.history[key]=(self.history.get(key,[])+[(t,np.asarray(box,dtype=float).copy(),float(conf))])[-2:]
        self.pending[t]=dict(frame=t,shape=tuple(shape),tensor_shape=tuple(tensor_shape) if tensor_shape is not None else None,pb=np.asarray(pb).tolist(),pc=np.asarray(pc).tolist(),low=low,seeds=seeds,strategies={**baselines,'interpolation':[],'verified':[]})
        self.last=t
        out=[]
        for s in sorted(list(self.pending)):
            if t-s>=self.lag: out.append(self._finish(s))
        self.max_pending=max(self.max_pending,len(self.pending)+len(out))
        return out

    def _finish(self,s):
        rec=self.pending.pop(s)
        del rec['low'],rec['seeds']
        for name in ('interpolation','verified'):
            rec['strategies'][name]=dedup(rec['strategies'][name])
        return rec

    def finish(self):
        return [self._finish(s) for s in sorted(list(self.pending))]
