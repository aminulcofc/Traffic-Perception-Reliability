"""Read-only native TAL instrumentation for Ultralytics 8.4.131."""
import torch
from ultralytics.utils.tal import make_anchors

@torch.no_grad()
def assign(criterion, raw, boxes, classes):
    """Single image; boxes are xyxy in actual letterboxed pixel coordinates.
    Classes MUST use source detector IDs, not UA-DETRAC evaluator IDs.
    """
    scores = raw['scores'].permute(0, 2, 1).contiguous()
    dist = raw['boxes'].permute(0, 2, 1).contiguous()
    assert scores.shape[0] == 1 and scores.shape[-1] == 4
    anchors, strides = make_anchors(raw['feats'], criterion.stride, 0.5)
    boxes = torch.as_tensor(boxes, device=scores.device, dtype=scores.dtype).reshape(1,-1,4)
    classes = torch.as_tensor(classes, device=scores.device, dtype=scores.dtype).reshape(1,-1,1)
    assert boxes.shape[1] == classes.shape[1]
    assert torch.isfinite(boxes).all() and ((boxes[...,2:] - boxes[...,:2]) > 0).all()
    assert ((classes == classes.long()) & (classes >= 0) & (classes < 4)).all()
    decoded = criterion.bbox_decode(anchors, dist)
    _, target_boxes, targets, fg, indices = criterion.assigner(
        scores.detach().sigmoid(), (decoded.detach()*strides).type(boxes.dtype),
        anchors*strides, classes, boxes, boxes.sum(2,keepdim=True).gt(0))
    return dict(logits=scores[0], targets=targets[0], foreground=fg[0].bool(),
                target_indices=indices[0], target_boxes=target_boxes[0],
                anchors=anchors*strides, denominator=targets.sum().clamp_min(1))
