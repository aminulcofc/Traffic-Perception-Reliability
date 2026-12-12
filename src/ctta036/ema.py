"""
EXP-036D EMA Teacher Update

Maintains a stable teacher model using
exponential moving average of student parameters.
"""

import torch


DEFAULT_EMA_ALPHA = 0.999


@torch.no_grad()
def update_ema_teacher(
    teacher,
    student,
    alpha: float = DEFAULT_EMA_ALPHA,
):
    """
    Update teacher parameters using EMA.

    Parameters
    ----------
    teacher:
        EMA teacher model.

    student:
        Updated student model.

    alpha:
        EMA decay factor.
    """

    teacher_params = dict(
        teacher.named_parameters()
    )

    student_params = dict(
        student.named_parameters()
    )

    for name, teacher_param in teacher_params.items():

        student_param = student_params[name]

        teacher_param.data.mul_(alpha)

        teacher_param.data.add_(
            student_param.data,
            alpha=(1.0 - alpha),
        )


def copy_student_to_teacher(
    teacher,
    student,
):
    """
    Initialize teacher with student weights.
    """

    teacher.load_state_dict(
        student.state_dict()
    )

    teacher.eval()

    for param in teacher.parameters():
        param.requires_grad = False
