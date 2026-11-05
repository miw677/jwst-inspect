"""w58: visible is not the same as allowed, and the run picks its lanes from the cards it is allowed.

`_gpus` is every card NVML can see, which is the right thing for an inventory and the wrong thing to index a
lane into. Inside a Slurm allocation the two coincide, because the allocation is the only card the run can see,
and that is why this has held. Outside one they do not: this node's NVML index 0 is the administrative card at
PCI C1, minor 1, and the shared team card is index 1, minor 0. So `gpu_step_cmd(0, ...)` on an unconstrained
session exports the administrative card's UUID as CUDA_VISIBLE_DEVICES, and the GPU diagnostic, which walks the
whole list, runs its stress test on both cards. The site's rule about that card has one exception, a recorded
grant, and neither of those paths asks about it.

The site already names the team card, in the file this notebook already reads to size its slice request:
GPU_SHARD_DEVICE=/dev/nvidia0. A device node is a minor number, and a minor number is a property of the card
rather than of an enumeration order, so it survives the difference between NVML's index and DCGM's. RUN_GPUS is
the visible cards filtered to that one, and every place that picks a device for work uses it. The dual profile
still reaches both cards, and still only with the grant that already gates it.

The inventory stays as it is. What is visible is worth recording, and the env report records it.
"""

INVENTORY_OLD = '''_gpus = [{"index": i, "name": pynvml.nvmlDeviceGetName(h), "uuid": pynvml.nvmlDeviceGetUUID(h),'''
INVENTORY_NEW = '''_gpus = [{"index": i, "name": pynvml.nvmlDeviceGetName(h), "uuid": pynvml.nvmlDeviceGetUUID(h),
          # The device node, which is how the site names the card it publishes in slices. NVML's index is an
          # enumeration order and DCGM's id is another one; the minor number is the card.
          "minor": pynvml.nvmlDeviceGetMinorNumber(h), "pci_bus_id": pynvml.nvmlDeviceGetPciInfo(h).busId,'''

ALLOWED_OLD = '''assert 0 < TEAM_SHARDS < GPU_SHARD_COUNT,'''
ALLOWED_NEW = '''# Which cards this run may put work on, as opposed to which it can see. In a job these are the same list and
# this filter changes nothing. On an unconstrained session they are not: the administrative card enumerates
# first here, so a lane index of zero named it, and the diagnostic walked onto it a step later.
GPU_SHARD_MINOR = int("".join(c for c in Path(_shard_site["GPU_SHARD_DEVICE"]).name if c.isdigit()))
RUN_GPUS = _gpus if (GPU_PROFILE == "dual" and DUAL_GPU_GRANT.strip()) else [g for g in _gpus if g["minor"] == GPU_SHARD_MINOR]
assert RUN_GPUS, (
    f"the site publishes the shared team card as {_shard_site['GPU_SHARD_DEVICE']}, minor {GPU_SHARD_MINOR}, and none "
    f"of the {len(_gpus)} visible card(s) is it: " + ", ".join(f"{g['name']} minor {g['minor']} at {g['pci_bus_id']}" for g in _gpus)
    + ". Every other card on this node is administrative, and this run does not place work on one without the grant "
    "the dual profile asks for")
assert 1 <= GPU_LANES <= len(RUN_GPUS), (
    f"GPU_LANES {GPU_LANES} against {len(RUN_GPUS)} card(s) this run may use of {len(_gpus)} visible; a lane above that "
    "count would index into a card the run holds no claim on")
print(f"cards this run may place work on: " + ", ".join(f"{g['name']} (minor {g['minor']}, {g['pci_bus_id']}, {g['uuid']})" for g in RUN_GPUS)
      + (f"; {len(_gpus) - len(RUN_GPUS)} further card(s) visible and not used" if len(_gpus) > len(RUN_GPUS) else ""))

assert 0 < TEAM_SHARDS < GPU_SHARD_COUNT,'''

LANES_OLD = '''assert 1 <= GPU_LANES <= len(_gpus), f"GPU_LANES {GPU_LANES} outside the visible device count {len(_gpus)}"
'''
LANES_NEW = ''''''

STEP_OLD = '''    device_uuid = _gpus[device_index]["uuid"] if device_index < len(_gpus) else ""'''
STEP_NEW = '''    device_uuid = RUN_GPUS[device_index]["uuid"] if device_index < len(RUN_GPUS) else ""'''

DCGM_OLD = '''        if "Device UUID" in line and current_id is not None and any(g["uuid"] in line for g in _gpus):'''
DCGM_NEW = '''        if "Device UUID" in line and current_id is not None and any(g["uuid"] in line for g in RUN_GPUS):'''

DCGM_ASSERT_OLD = '''    assert dcgm_gpu_ids, f"none of the allocated GPU UUIDs appear in dcgmi discovery: {[g['uuid'] for g in _gpus]}"'''
DCGM_ASSERT_NEW = '''    assert dcgm_gpu_ids, f"none of the UUIDs this run may use appear in dcgmi discovery: {[g['uuid'] for g in RUN_GPUS]}"'''


def apply(nbk):
    nbk.sub(INVENTORY_OLD, INVENTORY_NEW)
    nbk.sub(LANES_OLD, LANES_NEW)
    nbk.sub(ALLOWED_OLD, ALLOWED_NEW)
    nbk.sub(STEP_OLD, STEP_NEW)
    nbk.sub(DCGM_OLD, DCGM_NEW)
    nbk.sub(DCGM_ASSERT_OLD, DCGM_ASSERT_NEW)
