"""Shared identity and independent nuisance parameters, explicit device support."""

import torch
from torch import nn


class SubjectParameters(nn.Module):
    def __init__(self, model, views):
        super().__init__()
        self.identity = nn.Parameter(torch.zeros(model.identity_components, device=model.v_template.device))
        self.expression = nn.Parameter(
            torch.zeros(views, model.expression_components, device=model.v_template.device)
        )
        self.pose = nn.Parameter(torch.zeros(views, len(model.parents), 3, device=model.v_template.device))
        self.log_scale = nn.Parameter(torch.zeros(views, device=model.v_template.device))
        self.translation = nn.Parameter(torch.zeros(views, 2, device=model.v_template.device))


def choose_device(requested="auto"):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be cpu, cuda, mps or auto")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("cuda_unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("mps_unavailable")
    return requested
