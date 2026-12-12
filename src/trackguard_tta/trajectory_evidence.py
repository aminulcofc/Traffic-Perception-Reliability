"""Causal observation-history extrapolation; not ByteTrack Kalman internals."""
import numpy as np

def iou(a,b):
    a=np.asarray(a).reshape(-1,4); b=np.asarray(b).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    union=np.maximum(0,a[:,2:]-a[:,:2]).prod(1)[:,None]+np.maximum(0,b[:,2:]-b[:,:2]).prod(1)[None,:]-inter
    return inter/np.maximum(union,1e-12)

class History:
    def __init__(self,max_age=3):
        self.max_age=max_age; self.history={}; self.last_frame=None
    def candidates(self,frame,accepted_boxes,accepted_classes,shape):
        """Call BEFORE ingesting current tracker outputs; only history through t-1."""
        if self.last_frame is not None and frame <= self.last_frame:
            raise ValueError('Nonchronological frame')
        h,w=shape; output=[]
        for (c,tid), observations in sorted(self.history.items()):
            if len(observations)<2: continue
            (s0,b0),(s1,b1)=observations
            age=frame-s1
            if not 1<=age<=self.max_age: continue
            box=b1+(b1-b0)*(age/(s1-s0))
            box=np.clip(box,[0,0,0,0],[w,h,w,h])
            if np.any(box[2:]<=box[:2]): continue
            same=np.asarray(accepted_boxes).reshape(-1,4)[np.asarray(accepted_classes)==c]
            if len(same) and iou(box,same).max()>=0.5: continue
            output.append((c,tid,box,age))
        return output
    def ingest(self,frame,tracking):
        if self.last_frame is not None and frame<=self.last_frame: raise ValueError('Nonchronological frame')
        self.history={k:v for k,v in self.history.items() if frame-v[-1][0]<=self.max_age}
        for primary,result in tracking.per_class.items():
            c={0:0,1:2}[primary]
            for tid,box in zip(result.output_track_ids,result.output_boxes):
                key=(c,int(tid)); obs=self.history.get(key,[])
                self.history[key]=(obs+[(frame,np.asarray(box,dtype=float).copy())])[-2:]
        self.last_frame=frame
