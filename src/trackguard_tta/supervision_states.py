"""Class-specific mask and offline assignment discrepancy metrics."""
import torch

PRIMARY_SOURCE_IDS = (0, 2)

def inside(points, boxes):
    boxes = torch.as_tensor(boxes, device=points.device, dtype=points.dtype).reshape(-1,4)
    return ((points[:,None,:] >= boxes[None,:,:2]) &
            (points[:,None,:] < boxes[None,:,2:])).all(-1)

def unresolved_mask(pseudo, candidate_boxes, candidate_classes):
    """True = suppress. Never suppress any term at an accepted foreground anchor."""
    hits = inside(pseudo['anchors'], candidate_boxes)
    classes = torch.as_tensor(candidate_classes, device=hits.device).reshape(-1)
    assert hits.shape[1] == len(classes)
    mask = torch.zeros_like(pseudo['targets'], dtype=torch.bool)
    for c in PRIMARY_SOURCE_IDS:
        mask[:,c] = hits[:,classes == c].any(1)
    return mask & (pseudo['targets'] == 0) & ~pseudo['foreground'][:,None]

@torch.no_grad()
def measure(pseudo, reference, mask, missed_gt_indices, eligible_anchors, known_background):
    """Offline only. known_background is conservative geometry proxy, not oracle truth.
    eligible_anchors excludes ignored/padded/ambiguous regions as specified by caller.
    """
    p, g = pseudo['targets'], reference['targets']
    assert p.shape == g.shape == mask.shape
    eligible = eligible_anchors[:,None].bool()
    primary = torch.zeros_like(mask); primary[:,list(PRIMARY_SOURCE_IDS)] = True
    discrepancy = (p == 0) & (g > 0) & eligible & primary
    missed = torch.as_tensor(missed_gt_indices,device=p.device,dtype=torch.long).reshape(-1)
    owned = (reference['target_indices'][:,None] == missed[None,:]).any(1) & reference['foreground']
    errors = discrepancy & owned[:,None]
    bg = (p == 0) & (g == 0) & known_background[:,None].bool() & eligible & primary
    burden = pseudo['logits'].sigmoid() / pseudo['denominator']
    return dict(discrepancies=int(discrepancy.sum()), missed_object_discrepancies=int(errors.sum()),
                protected=int((errors & mask).sum()), background_proxy_negatives=int(bg.sum()),
                background_proxy_suppressed=int((bg & mask).sum()),
                negative_logit_gradient_proxy=float(burden[errors].sum()),
                protected_gradient_proxy=float(burden[errors & mask].sum()))
