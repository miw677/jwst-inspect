"""Supply prepared BC rows from device-resident tensors or two bounded pinned transfer buffers.

Dataset validation, frozen partitions and feature-frame derivation remain owned by PreparedTrainingData.
This module only manages placement and transfer; it never changes row order or sampling probabilities.
"""
from __future__ import annotations

import math
import torch


NORMALIZATION_METHOD = "cpu-float32-population-v1"


class DeviceTrainingData:
    """Retain the train/validation feature rows on the model device when capacity permits."""

    def __init__(self, tensors, device, mode="auto", memory_workers=1, memory_budget_bytes=None):
        """Choose residency using current free memory; explicit CUDA requests fail rather than silently fallback."""
        if mode not in ("auto", "cpu", "cuda"):
            raise ValueError("training_data_device must be auto, cpu or cuda")
        self.device = torch.device(device)
        self.mode = mode
        if mode == "cuda" and self.device.type != "cuda":
            raise ValueError("CUDA training data requires a CUDA training device")
        self.cpu = tensors
        self.resident = {}
        self.buffers = [{}, {}]
        self.events = [None, None]
        self.next_buffer = 0
        self.residency = "cpu"
        self._normalization = None
        required = sum(value.numel() * value.element_size()
                       for name in ("train", "validation") for value in tensors[name])
        should_cache = self.device.type == "cuda" and mode != "cpu"
        if should_cache:
            free, total = torch.cuda.mem_get_info(self.device)
            free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            if type(memory_workers) is not int or memory_workers < 1:
                raise ValueError("Training memory worker count must be positive")
            budget = total / memory_workers if memory_budget_bytes is None else memory_budget_bytes
            if not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget <= 0:
                raise ValueError("Training memory budget must be positive")
            get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
            if get_fraction is not None:
                budget = min(budget, total * get_fraction(self.device))
            remaining = max(0, budget - torch.cuda.memory_allocated(self.device))
            # Leave room for model, Adam moments, activations and other independently allocated workers.
            if mode == "auto":
                should_cache = required <= min(free, remaining) * 0.35
            elif required > min(free, remaining):
                raise RuntimeError("Requested CUDA BC data cache exceeds the awarded training-worker memory budget")
        if should_cache:
            try:
                for name in ("train", "validation"):
                    self.resident[name] = tuple(value.to(self.device) for value in tensors[name])
                self.residency = "cuda"
            except torch.cuda.OutOfMemoryError:
                self.resident.clear()
                if mode == "cuda":
                    raise
        self.bytes = required

    def normalization(self, saved=None):
        """Use one CPU population reduction regardless of placement; recovery reuses its saved statistics."""
        if saved is not None:
            mean, std = (value.detach().cpu().clone() for value in saved)
            if (mean.shape != self.cpu["train"][0].shape[1:] or std.shape != mean.shape
                    or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 1e-3).any()):
                raise ValueError("Invalid saved BC normalization statistics")
            self._normalization = (mean, std)
        if self._normalization is None:
            features = self.cpu["train"][0]
            self._normalization = (features.mean(dim=0), features.std(dim=0, unbiased=False).clamp_min(1e-3))
        return self._normalization

    def batch(self, name, selection):
        """Gather exactly the CPU sampler's rows, transferring a bounded batch only when rows are not resident."""
        source = self.resident.get(name)
        if source is not None:
            if isinstance(selection, torch.Tensor):
                selection = selection.to(self.device, non_blocking=True)
            return tuple(value[selection] for value in source)
        rows = tuple(value[selection] for value in self.cpu[name])
        if self.device.type != "cuda":
            return tuple(value.to(self.device) for value in rows)
        slot = self.next_buffer
        self.next_buffer = (slot + 1) % 2
        if self.events[slot] is not None:
            self.events[slot].synchronize()
        buffers = self.buffers[slot]
        result = []
        for index, value in enumerate(rows):
            buffer = buffers.get(index)
            if buffer is None or buffer.shape[1:] != value.shape[1:] or len(buffer) < len(value):
                buffer = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                buffers[index] = buffer
            active = buffer[:len(value)]
            active.copy_(value)
            result.append(active.to(self.device, non_blocking=True))
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        self.events[slot] = event
        return tuple(result)


