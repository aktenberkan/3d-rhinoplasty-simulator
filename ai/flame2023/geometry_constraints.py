"""Topology-preserving identity constraints; no local residual or template fallback."""

import torch


class IdentityOrientationConstraint:
    def __init__(self, model, minimum_ratio):
        self.model = model
        self.minimum_ratio = minimum_ratio
        triangle = model.v_template[model.faces]
        self.reference = torch.linalg.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
        self.reference_energy = self.reference.square().sum(-1)
        if not torch.isfinite(self.reference_energy).all() or (self.reference_energy <= 1e-24).any():
            raise ValueError("degenerate_reference_geometry")

    def ratios(self, identity):
        triangle = self.model.neutral_identity(identity)[self.model.faces]
        cross = torch.linalg.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
        return (cross * self.reference).sum(-1) / self.reference_energy

    def barrier(self, identity):
        # A small positive buffer discourages repeated proposals at the hard boundary.
        return torch.relu(self.minimum_ratio + 0.05 - self.ratios(identity)).square().amax()

    @torch.no_grad()
    def constrain(self, previous, proposed, max_steps):
        for step in range(max_steps + 1):
            fraction = 2.0 ** (-step)
            candidate = previous + (proposed - previous) * fraction
            ratios = self.ratios(candidate)
            if torch.isfinite(ratios).all() and ratios.min() >= self.minimum_ratio:
                return candidate, fraction
        if self.ratios(previous).min() < self.minimum_ratio:
            raise ValueError("invalid_geometry_checkpoint")
        return previous.clone(), 0.0
