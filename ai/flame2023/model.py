"""Original PyTorch implementation of blend shapes and linear blend skinning.

No code or arrays are copied from MICA/DECA/EMOCA or legacy FaceVerse.
Basis partition must be supplied with a documented asset-specific source.
"""

from __future__ import annotations

import torch
from torch import nn


def axis_angle_matrix(axis_angle):
    # torch.sinc avoids the zero-angle singularity and has finite derivatives.
    theta = torch.linalg.vector_norm(axis_angle, dim=-1, keepdim=True)
    x, y, z = axis_angle.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*x.shape, 3, 3)
    a = torch.sinc(theta / torch.pi)[..., None]
    b = (0.5 * torch.sinc(theta / (2 * torch.pi)).square())[..., None]
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)
    return eye + a * skew + b * (skew @ skew)


class FlameModel(nn.Module):
    def __init__(self, arrays, *, identity_components, basis_layout_source):
        super().__init__()
        if not basis_layout_source or not 0 < identity_components < arrays["shapedirs"].shape[2]:
            raise ValueError("documented identity/expression basis partition required")
        self.identity_components = identity_components
        self.expression_components = arrays["shapedirs"].shape[2] - identity_components
        self.basis_layout_source = basis_layout_source
        for name in ("v_template", "shapedirs", "posedirs", "J_regressor", "weights"):
            self.register_buffer(name, torch.as_tensor(arrays[name].copy(), dtype=torch.float32))
        self.register_buffer("faces", torch.as_tensor(arrays["f"].copy(), dtype=torch.long))
        self.parents = tuple(int(p) for p in arrays["parents"])

    def neutral_identity(self, identity):
        """Exactly the zero-expression/zero-pose decoder, without redundant LBS."""
        if identity.shape != (self.identity_components,):
            raise ValueError("one shared identity vector required")
        return self.v_template + torch.einsum(
            "vck,k->vc", self.shapedirs[:, :, : self.identity_components], identity
        )

    def forward(self, identity, expression, pose):
        if identity.shape != (self.identity_components,):
            raise ValueError("one shared identity vector required")
        batch = expression.shape[0]
        if expression.shape != (batch, self.expression_components) or pose.shape != (
            batch,
            len(self.parents),
            3,
        ):
            raise ValueError("independent per-view expression and joint axis-angle pose required")
        beta = torch.cat((identity.expand(batch, -1), expression), dim=-1)
        shaped = self.v_template + torch.einsum("vck,bk->bvc", self.shapedirs, beta)
        joints = torch.einsum("jv,bvc->bjc", self.J_regressor, shaped)
        rotation = axis_angle_matrix(pose)
        feature = (rotation[:, 1:] - torch.eye(3, device=pose.device, dtype=pose.dtype)).reshape(batch, -1)
        posed = shaped + torch.einsum("vck,bk->bvc", self.posedirs, feature)
        global_transform = []
        bottom = pose.new_tensor([0, 0, 0, 1]).expand(batch, 1, 4)
        for j, parent in enumerate(self.parents):
            offset = joints[:, j] if parent < 0 else joints[:, j] - joints[:, parent]
            local = torch.cat((torch.cat((rotation[:, j], offset[..., None]), dim=-1), bottom), dim=-2)
            global_transform.append(local if parent < 0 else global_transform[parent] @ local)
        transforms = torch.stack(global_transform, 1)
        correction = torch.cat(
            (
                torch.zeros_like(transforms[..., :3]),
                (transforms @ torch.cat((joints, torch.zeros_like(joints[..., :1])), -1)[..., None]),
            ),
            -1,
        )
        skin = torch.einsum("vj,bjkl->bvkl", self.weights, transforms - correction)
        homogeneous = torch.cat((posed, torch.ones_like(posed[..., :1])), -1)
        return (skin @ homogeneous[..., None])[..., :3, 0]
