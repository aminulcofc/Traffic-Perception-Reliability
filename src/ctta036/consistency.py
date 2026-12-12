"""
EXP-036D Consistency Loss

Student learns from EMA teacher predictions
using KL divergence consistency.
"""

import torch
import torch.nn.functional as F


def compute_consistency_loss(
    student_logits,
    teacher_logits,
):
    """
    Compute teacher-student consistency loss.

    Parameters
    ----------
    student_logits:
        Raw student outputs before softmax.

    teacher_logits:
        Raw teacher outputs before softmax.

    Returns
    -------
    torch.Tensor:
        KL divergence loss.
    """

    teacher_prob = (
        F.softmax(
            teacher_logits,
            dim=-1,
        )
        .detach()
    )

    student_log_prob = (
        F.log_softmax(
            student_logits,
            dim=-1,
        )
    )

    loss = F.kl_div(
        student_log_prob,
        teacher_prob,
        reduction="batchmean",
    )

    return loss
