"""Person 3 injection seam. This module does not implement AI inference."""

from typing import Optional, Protocol


class AdapterUnavailable(RuntimeError):
    pass


class InvalidViewError(ValueError):
    """A required input photo failed the adapter's view validation."""


class ReconstructionAdapter(Protocol):
    def reconstruct_subject(
        self,
        front_path: str,
        right_45_path: str,
        left_45_path: str,
        right_profile_path: Optional[str] = None,
        left_profile_path: Optional[str] = None,
        video_path: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> dict:
        """Return {'model': model contract, 'artifacts': named relative output paths}."""
        ...


class UnavailableAdapter:
    def reconstruct_subject(self, **kwargs):
        raise AdapterUnavailable("adapter_unavailable")
