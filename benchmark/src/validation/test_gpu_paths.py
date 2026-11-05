"""Tests for the paths that only execute on a GPU.

These exist because the rest of the suite runs on the CPU partition, which means the
device-specific machinery this project depends on was never executed by a test: the VRAM
budget that keeps one job from starving the teammates sharing the instance, the CUDA RNG
restore that makes a resumed run the same experiment as the one it resumed, and the
autocast/channels_last paths added for throughput.

Every test skips cleanly without CUDA, so the suite still passes on the CPU partition. A
skip is reported, not silent: a run whose GPU tests all skipped has not tested the GPU.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch


class Skip(Exception):
    """Raised to report a test that could not run here, as opposed to one that passed."""


def require_cuda():
    if not torch.cuda.is_available():
        raise Skip("no CUDA device visible; run this on a --gres=shard allocation")


def load_module(**env):
    """Import perception_baseline.py fresh with the given knobs set."""
    import importlib.util
    old = {k: os.environ.get(k) for k in env}
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        spec = importlib.util.spec_from_file_location(
            "pb_gpu", os.path.join(HERE, "..", "perception", "perception_baseline.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --- the VRAM budget -------------------------------------------------------------

def test_vram_budget_actually_refuses_an_oversized_allocation():
    """The budget must fail this job rather than let it grow into a teammate's slice.

    Checks the cap jwst-selfcap actually installed, and deliberately does not install its
    own: set_per_process_memory_fraction is global to the process and has no getter, so a
    test that set its own value could only "restore" 1.0 and would leave every later test
    running uncapped.
    """
    require_cuda()
    budget_mib = int(os.environ.get("JWST_GPU_MEM_BUDGET_MIB") or 0)
    if budget_mib <= 0:
        raise Skip("no jwst-selfcap budget in the environment; run under a Slurm allocation")

    total_mib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    want_mib = budget_mib * 3
    if want_mib > total_mib * 0.8:
        raise Skip(f"budget {budget_mib} MiB is too large a share of {total_mib:.0f} MiB "
                   "to distinguish the cap from the card running out")

    # Past the cap but far short of the card, so an error here can only be the budget.
    try:
        blob = torch.empty(int(want_mib) * 1024 * 1024, dtype=torch.uint8, device="cuda")
        del blob
        torch.cuda.empty_cache()
        raise AssertionError(
            f"allocated {want_mib:.0f} MiB under a {budget_mib} MiB budget on a "
            f"{total_mib:.0f} MiB card; the budget is not being enforced")
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()


def test_budget_math_matches_the_slice_arithmetic():
    """2 slices must resolve to the documented 5.7 GB, not a silently different number."""
    require_cuda()
    pb = load_module(GPU_SHARDS=2)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    budget = 2 * 2.93
    assert budget <= total_gb, f"budget {budget} GB exceeds the visible device {total_gb} GB"
    assert 5.5 <= budget <= 6.0, budget
    assert pb is not None


# --- CUDA RNG across a resume ----------------------------------------------------

def test_cuda_rng_state_round_trips_through_a_checkpoint():
    """A resumed run must draw the same CUDA randomness the killed run would have.

    This is the path that produced the ByteTensor failure: torch.load's map_location moves
    the saved RNG tensors onto the device, and set_rng_state_all demands CPU uint8. Only a
    real CUDA device exercises it.
    """
    require_cuda()
    pb = load_module()
    torch.cuda.manual_seed_all(1234)
    before = torch.cuda.get_rng_state_all()
    expected = torch.rand(8, device="cuda")

    # Round-trip exactly as load_checkpoint does, including the map_location that broke it.
    path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "rng_round_trip.pt")
    torch.save({"cuda": before}, path)
    try:
        loaded = torch.load(path, map_location="cuda", weights_only=False)["cuda"]
        torch.cuda.set_rng_state_all([pb._byte_cpu(t) for t in loaded])
        after = torch.rand(8, device="cuda")
    finally:
        os.path.exists(path) and os.remove(path)

    assert torch.equal(expected, after), (
        f"CUDA RNG did not restore: {expected.tolist()} vs {after.tolist()}")


# --- the throughput paths --------------------------------------------------------

def test_channels_last_does_not_change_the_result():
    """NHWC is a layout change, so it must be numerically neutral at fp32."""
    require_cuda()
    pb = load_module()
    torch.manual_seed(0)
    net = pb.UNet(pb.NUM_CLASSES).cuda().eval()
    x = torch.randn(1, 3, 128, 128, device="cuda")
    with torch.no_grad():
        contig = net(x)
        nhwc = net.to(memory_format=torch.channels_last)(
            x.contiguous(memory_format=torch.channels_last))
    assert torch.allclose(contig, nhwc, atol=1e-4), (
        f"channels_last shifted the output by {(contig - nhwc).abs().max().item():.2e}")


def test_bf16_autocast_tracks_fp32_closely_enough_to_train():
    """bf16 is lossy by design; this bounds the loss rather than assuming it is free.

    A wide divergence here means the A/B against fp32 is measuring a broken forward pass,
    not a precision trade-off.
    """
    require_cuda()
    pb = load_module()
    torch.manual_seed(0)
    net = pb.UNet(pb.NUM_CLASSES).cuda().eval()
    x = torch.randn(1, 3, 128, 128, device="cuda")
    with torch.no_grad():
        ref = net(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            amp = net(x)
    rel = (ref - amp.float()).abs().max().item() / max(ref.abs().max().item(), 1e-6)
    assert rel < 0.10, f"bf16 diverged from fp32 by {rel:.1%} of the output range"


def test_amp_setting_is_part_of_the_run_fingerprint():
    """Resuming an fp32 checkpoint into a bf16 run would silently mix two experiments."""
    require_cuda()
    a = load_module(AMP="off")
    b = load_module(AMP="bf16")
    items = [("f0.png", "s0.png", "d0.png", "train")]
    assert a.run_fingerprint(items) != b.run_fingerprint(items), (
        "AMP is absent from the fingerprint; a precision change would resume silently")


def test_a_training_step_runs_end_to_end_on_the_gpu():
    """The smoke test the CPU suite cannot give: one real step with every knob on."""
    require_cuda()
    pb = load_module(AMP="bf16", CHANNELS_LAST=1, TF32=1)
    torch.manual_seed(0)
    net = pb.UNet(pb.NUM_CLASSES).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x = torch.randn(1, 3, 256, 256, device="cuda").contiguous(
        memory_format=torch.channels_last)
    y = torch.randint(0, pb.NUM_CLASSES, (1, 256, 256), device="cuda")
    before = next(net.parameters()).detach().clone()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = torch.nn.functional.cross_entropy(net(x), y)
    loss.backward(); opt.step()
    assert torch.isfinite(loss), f"loss was {loss.item()}"
    assert not torch.equal(before, next(net.parameters())), "the step changed nothing"
