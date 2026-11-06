"""The smaller student's network (models/unet_width.py): Group 2's UNet layout at another width."""
import pytest
import torch

from G2_benchmark.models.checkpoints import load_checkpoint, save_checkpoint, state_signature
from G2_benchmark.models.group2_nets import UNet
from G2_benchmark.models.unet_width import UNetWidth
from tests.G2_benchmark.dataset_fixtures import FAMILY_IDS


def test_at_width_32_it_is_group_2s_unet():
    ours, theirs = UNetWidth(10), UNet(10)
    assert state_signature(ours.state_dict()) == state_signature(theirs.state_dict())
    theirs.load_state_dict(ours.state_dict(), strict=True)
    x = torch.rand(1, 3, 64, 80, generator=torch.Generator().manual_seed(50))
    with torch.no_grad():
        assert torch.equal(ours.eval()(x), theirs.eval()(x))


def test_a_half_width_unet_has_half_the_channels_and_a_quarter_of_the_weights():
    half, full = UNetWidth(10, 16), UNetWidth(10, 32)
    shapes = state_signature(half.state_dict())
    assert shapes["d1.0.weight"] == [16, 3, 3, 3] and shapes["b.3.weight"] == [128, 128, 3, 3]
    assert shapes["c3.0.weight"] == [64, 128, 3, 3] and shapes["out.weight"] == [10, 16, 1, 1]

    def count(net):
        return sum(p.numel() for p in net.parameters())

    assert 0.24 < count(half) / count(full) < 0.26
    with torch.no_grad():
        assert half.eval()(torch.rand(1, 3, 64, 80)).shape == (1, 10, 64, 80)
    with pytest.raises(ValueError):
        UNetWidth(10, 0)


def test_a_checkpoint_records_the_width_and_loads_it_back(tmp_path):
    torch.manual_seed(3)
    half = UNetWidth(10, 16).eval()
    arch = {"class": "UNetWidth", "kwargs": {"nc": 10, "width": 16}}
    save_checkpoint(tmp_path / "half.pt", "unet_ft", half.state_dict(), classes=FAMILY_IDS, provenance={}, arch=arch)
    net, meta = load_checkpoint(tmp_path / "half.pt")
    assert meta["arch"] == arch and isinstance(net, UNetWidth) and net.width == 16
    x = torch.rand(1, 3, 32, 40)
    with torch.no_grad():
        assert torch.equal(net.eval()(x), half(x))
    save_checkpoint(tmp_path / "full.pt", "unet_ft", UNet(10).state_dict(), classes=FAMILY_IDS, provenance={})
    assert load_checkpoint(tmp_path / "full.pt")[1]["arch"] == {"class": "UNet", "kwargs": {"nc": 10}}
    with pytest.raises(ValueError, match="Unknown network"):
        save_checkpoint(tmp_path / "x.pt", "unet_ft", half.state_dict(), classes=FAMILY_IDS, provenance={},
                        arch={"class": "Other", "kwargs": {}})
