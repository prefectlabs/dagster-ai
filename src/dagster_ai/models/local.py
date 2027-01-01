"""Adapters for project-owned engines. No weights are downloaded by Dagster AI."""

import base64
import io
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Any

from ..adapters import Adapter
from ..types import ConfigurationError, InvalidResponse, Reply, Request


@dataclass(frozen=True, kw_only=True)
class SeasonalNaive(Adapter):
    """Repeat the last complete season, a deterministic forecast baseline."""

    capabilities = frozenset({"forecast"})
    estimated_cost: float | None = 0
    period: int

    def __post_init__(self):
        if type(self.period) is not int or self.period < 1:
            raise ConfigurationError("seasonal period must be positive")
        object.__setattr__(self, "revision", f"{self.revision}-period-{self.period}")

    def invoke(self, request):
        cycle = request.state["history"][-self.period :]
        if len(cycle) != self.period:
            raise ConfigurationError("need at least one complete season")
        values = [cycle[i % self.period] for i in range(request.state["horizon"])]
        return Reply(key=request.key, value=values, tokens=0)


@dataclass(frozen=True, kw_only=True)
class TimesFM(Adapter):
    """Bind a preloaded TimesFM 3 forecaster with predict_batch support."""

    capabilities = frozenset({"forecast"})
    estimated_cost: float | None = 0
    engine: Any = field(repr=False, compare=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def check(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            raise ConfigurationError("TimesFM requires numpy on the worker") from None

    def batch_key(self, request: Request, identity: list) -> str:
        return str(request.state["horizon"])

    def combine(self, requests: list[Request]) -> Request:
        return replace(
            requests[0],
            state={
                "histories": [r.state["history"] for r in requests],
                "horizon": requests[0].state["horizon"],
            },
        )

    def invoke(self, request):
        import numpy as np

        batch = "histories" in request.state
        histories = request.state["histories"] if batch else [request.state["history"]]
        series = [np.asarray(history, dtype=np.float32) for history in histories]
        with self._lock:
            predictions = self.engine.predict_batch(
                series, horizon=request.state["horizon"], return_quantiles=False
            )
            values = [out.forecast.tolist() for out in predictions]
        if len(values) != len(series):
            raise InvalidResponse("expected one forecast per history")
        return Reply(key=request.key, value=values if batch else values[0], tokens=0)


@dataclass(frozen=True, kw_only=True)
class Sam3(Adapter):
    """Use a preloaded Transformers Sam3VideoModel and Sam3VideoProcessor."""

    capabilities = frozenset({"segment", "track"})
    estimated_cost: float | None = 0
    model: Any = field(repr=False, compare=False)
    processor: Any = field(repr=False, compare=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def check(self):
        try:
            import numpy  # noqa: F401
            import torch  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError:
            raise ConfigurationError(
                "Sam3 requires torch, numpy, and Pillow on the worker"
            ) from None

    def invoke(self, request):
        import numpy as np
        import torch
        from PIL import Image

        frames = []
        for data in request.state["frames"]:
            with Image.open(io.BytesIO(base64.b64decode(data))) as image:
                frames.append(np.asarray(image.convert("RGB")))
        if len({f.shape for f in frames}) != 1:
            raise ConfigurationError("Sam3 requires equal frame sizes")
        height, width = frames[0].shape[:2]
        tracks: dict[int, list[Any]] = {}
        seen = set()
        with self._lock, torch.inference_mode():
            session = self.processor.init_video_session(
                video=np.stack(frames),
                inference_device=self.model.device,
                processing_device="cpu",
                video_storage_device="cpu",
            )
            session = self.processor.add_text_prompt(
                inference_session=session, text=request.question
            )
            for step in self.model.propagate_in_video_iterator(inference_session=session):
                index = step.frame_idx
                if index in seen or not 0 <= index < len(frames):
                    raise InvalidResponse("unexpected frame index")
                seen.add(index)
                output = self.processor.postprocess_outputs(session, step)
                ids = output["object_ids"].tolist()
                if len(set(ids)) != len(ids):
                    raise InvalidResponse("duplicate track ID")
                for key, mask in zip(ids, output["masks"], strict=True):
                    if tuple(mask.shape[-2:]) != (height, width) or mask.numel() != height * width:
                        raise InvalidResponse("mask dimensions do not match the image")
                    foreground = mask.detach().cpu().numpy().reshape(-1) > 0
                    edges = np.flatnonzero(np.diff(foreground, prepend=False, append=False))
                    if edges.size:
                        tracks.setdefault(key, [None] * len(frames))[index] = {
                            "width": width,
                            "height": height,
                            "runs": edges.reshape(-1, 2).tolist(),
                        }
        if len(seen) != len(frames):
            raise InvalidResponse("incomplete video")
        if request.operation == "segment":
            return Reply(key=request.key, value=[m[0] for m in tracks.values()], tokens=0)
        return Reply(
            key=request.key, value=[{"id": k, "frames": v} for k, v in tracks.items()], tokens=0
        )
