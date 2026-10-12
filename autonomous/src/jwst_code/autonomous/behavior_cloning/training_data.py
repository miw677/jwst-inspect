"""Supply prepared BC rows from device-resident tensors or two bounded pinned transfer buffers.

Dataset validation, frozen partitions and history construction remain owned by PreparedTrainingData.
This module only manages placement and transfer; it never changes row order or sampling probabilities.
"""
from __future__ import annotations

import torch
from gpu.gpu_limits import awarded_memory_bytes


class DeviceTrainingData:
    """Retain one history's train/validation rows on the model device when capacity permits."""

    def __init__(self, tensors, device, mode="auto", memory_workers=1):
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
            budget = awarded_memory_bytes(total, workers=memory_workers)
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

    def normalization(self):
        """Compute training-only statistics once per cached history, on CUDA when rows already reside there."""
        if self._normalization is None:
            features = self.resident.get("train", self.cpu["train"])[0]
            try:
                self._normalization = (_device_normalization(features) if features.is_cuda else
                                       (features.mean(dim=0), features.std(dim=0, unbiased=False).clamp_min(1e-3)))
            except torch.cuda.OutOfMemoryError:
                if self.mode != "auto":
                    raise
                self.resident.clear()
                self.residency = "cpu"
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


def _device_normalization(features):
    """Combine bounded population-variance blocks; full-column CUDA std can require multiples of data memory."""
    rows = max(1, min(4096, 1024 * 1024 // features.shape[1]))
    count, mean, squared_deviations = 0, None, None
    for start in range(0, len(features), rows):
        block = features[start:start + rows]
        variance, block_mean = torch.var_mean(block, dim=0, unbiased=False)
        block_mean = block_mean.double()
        block_deviations = variance.double() * len(block)
        if mean is None:
            mean, squared_deviations = block_mean, block_deviations
        else:
            delta = block_mean - mean
            combined = count + len(block)
            squared_deviations = squared_deviations + block_deviations + delta.square() * count * len(block) / combined
            mean = mean + delta * (len(block) / combined)
        count += len(block)
    return mean.to(features.dtype), (squared_deviations / count).sqrt().to(features.dtype).clamp_min(1e-3)
