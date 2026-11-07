"""The DINOv2 contender (models.dinov2_seg): the published checkpoints' layout, the start checkpoint, position grids,
input sizes, and a run trained, resumed, loaded and staged from its start (small synthetic backbones, CPU)."""
import json
import threading

import pytest
import torch

from G2_benchmark.dataset.build import build_dataset, load_split_spec, write_dataset
from G2_benchmark.dataset.images import build_cache
from G2_benchmark.models import checkpoints, dinov2_seg as V
from G2_benchmark.training import run_inputs as R, train
from tests.G2_benchmark.dataset_fixtures import write_g2_root


def official_layout(dim, depth, grid):
    """name -> shape of a published DINOv2 ViT checkpoint (dinov2_vits14_pretrain.pth: 384 wide, 12 blocks, a 37 x 37
    position grid; 175 tensors)."""
    shapes = {"cls_token": (1, 1, dim), "pos_embed": (1, 1 + grid * grid, dim), "mask_token": (1, dim),
              "patch_embed.proj.weight": (dim, 3, 14, 14), "patch_embed.proj.bias": (dim,), "norm.weight": (dim,),
              "norm.bias": (dim,)}
    for i in range(depth):
        shapes.update({f"blocks.{i}.{name}": shape for name, shape in (
            ("norm1.weight", (dim,)), ("norm1.bias", (dim,)), ("attn.qkv.weight", (3 * dim, dim)),
            ("attn.qkv.bias", (3 * dim,)), ("attn.proj.weight", (dim, dim)), ("attn.proj.bias", (dim,)),
            ("ls1.gamma", (dim,)), ("norm2.weight", (dim,)), ("norm2.bias", (dim,)),
            ("mlp.fc1.weight", (4 * dim, dim)), ("mlp.fc1.bias", (4 * dim,)), ("mlp.fc2.weight", (dim, 4 * dim)),
            ("mlp.fc2.bias", (dim,)), ("ls2.gamma", (dim,)))})
    return shapes


def fake_weights(path, dim=64, depth=4, grid=4, seed=0):
    """A published-layout state dict of random values, saved as the published files are (a plain dict)."""
    generator = torch.Generator().manual_seed(seed)
    state = {name: torch.randn(shape, generator=generator) * 0.05
             for name, shape in official_layout(dim, depth, grid).items()}
    torch.save(state, path)
    return state


def test_the_backbone_has_the_published_layout_of_both_sizes():
    for dim in (384, 768):                                     # ViT-S/14 and ViT-B/14
        vit = V.DinoViT(dim, 12, 37)
        assert {key: tuple(value.shape) for key, value in vit.state_dict().items()} == official_layout(dim, 12, 37)
        assert len(vit.state_dict()) == 175 and vit.blocks[0].attn.heads == dim // 64


def test_the_start_loads_the_published_weights_strictly_and_draws_the_decoder_from_its_seed(tmp_path):
    state = fake_weights(tmp_path / "w.pth")
    model, kwargs = V.start_model(tmp_path / "w.pth", 10, 50)
    assert kwargs == {"nc": 10, "dim": 64, "depth": 4, "grid": 4} and model.blocks == (0, 1, 2, 3)
    assert all(torch.equal(model.backbone.state_dict()[key], value) for key, value in state.items())
    again, _ = V.start_model(tmp_path / "w.pth", 10, 50)
    other, _ = V.start_model(tmp_path / "w.pth", 10, 51)
    decoder = [key for key in model.state_dict() if not key.startswith("backbone.")]
    assert decoder and all(torch.equal(model.state_dict()[key], again.state_dict()[key]) for key in decoder)
    assert not all(torch.equal(model.state_dict()[key], other.state_dict()[key]) for key in decoder)
    assert V.DinoV2Seg(dim=64, depth=12, grid=4).blocks == (2, 5, 8, 11)
    torch.save({**state, "register_tokens": torch.zeros(1, 4, 64)}, tmp_path / "registers.pth")
    with pytest.raises(ValueError, match="register"):
        V.start_model(tmp_path / "registers.pth", 10, 50)
    torch.save({key: value for key, value in state.items() if key != "mask_token"}, tmp_path / "short.pth")
    with pytest.raises(RuntimeError, match="mask_token"):
        V.start_model(tmp_path / "short.pth", 10, 50)


def test_position_grids_keep_the_pretrained_grid_and_resize_rows_as_rows():
    torch.manual_seed(0)
    vit = V.DinoViT(64, 2, 4)
    torch.nn.init.normal_(vit.pos_embed)
    assert vit.position(4, 4) is vit.pos_embed
    with torch.no_grad():                                      # a grid that changes down the rows only
        vit.pos_embed[:, 1:] = torch.arange(4.0).view(1, 4, 1, 1).expand(1, 4, 4, 64).reshape(1, 16, 64)
    for rows, cols in ((7, 3), (3, 9), (16, 5)):
        pos = vit.position(rows, cols)
        assert pos.shape == (1, 1 + rows * cols, 64) and torch.equal(pos[:, 0], vit.pos_embed[:, 0])
        grid = pos[0, 1:].reshape(rows, cols, 64)
        assert torch.allclose(grid, grid[:, :1].expand(rows, cols, 64), atol=1e-5)       # constant along a row
        assert not torch.allclose(grid, grid[:1].expand(rows, cols, 64), atol=1e-3)      # changing down the rows


def test_the_segmenter_gives_logits_at_every_input_size_from_unit_range_input(tmp_path):
    fake_weights(tmp_path / "w.pth")
    model, _ = V.start_model(tmp_path / "w.pth", 10, 50)
    model.eval()
    assert "mean" not in model.state_dict() and torch.allclose(model.mean.flatten(), torch.tensor(V.IMAGENET_MEAN))
    with torch.no_grad():
        for height, width in ((32, 45), (14, 14), (57, 30)):
            logits = model(torch.rand(2, 3, height, width))
            assert logits.shape == (2, 10, height, width) and torch.isfinite(logits).all()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("dinov2")
    root = tmp_path / "G2_model_output"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(write_g2_root(root, optionb=False)), encoding="utf-8")
    rows, meta = build_dataset(load_split_spec(spec_path), g2_root=root, dataset_id="tiny", workers=2)
    write_dataset(root / "datasets" / "tiny", rows, meta)
    build_cache(root / "datasets" / "tiny", root / "datasets" / "cache", workers=2)
    return root / "datasets" / "tiny"


def _start(dataset, folder, model="dinov2_s14"):
    folder.mkdir(parents=True, exist_ok=True)
    fake_weights(folder / "w.pth")
    out = folder / "start.pt"
    assert V.main(["--weights", str(folder / "w.pth"), "--dataset", str(dataset), "--out", str(out),
                   "--model", model]) == 0
    return out


def _args(dataset, out, start, *extra, model="dinov2_s14"):
    return train.parse_args(["--model", model, "--dataset", str(dataset), "--out", str(out), "--device", "cpu",
                             "--crop", "32", "--workers", "4", "--eval-workers", "0", "--epochs", "1",
                             "--val-every", "0", "--probe-every", "0", "--train-renderers", "raster",
                             "--init-checkpoint", str(start), *extra])


def _state(out):
    return torch.load(out / train.CKPT_LAST, map_location="cpu", weights_only=True)


def test_a_dinov2_run_trains_from_its_start_resumes_bitwise_loads_and_stages_its_start(dataset, tmp_path):
    start = _start(dataset, tmp_path / "start")
    blob = torch.load(start, map_location="cpu", weights_only=True)
    assert blob["model"] == "dinov2_s14" and blob["arch"] == {"class": "DinoV2Seg",
                                                              "kwargs": {"nc": 10, "dim": 64, "depth": 4, "grid": 4}}
    assert blob["provenance"]["init_kind"] == "dinov2" and blob["provenance"]["train_fingerprint"] is None
    straight = tmp_path / "campaign" / "models" / "r1"
    assert train.train(_args(dataset, straight, start)) == 0
    config = json.loads((straight / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["init_checkpoint"]["arch"]["class"] == "DinoV2Seg"
    assert config["init_checkpoint"]["train_fingerprint"] is None
    assert config["recipe"]["lr"] == train.RECIPES["dinov2_s14"]["lr"]
    stop = threading.Event()

    def on_step(run):
        if run.step == 2:
            stop.set()

    resumed = tmp_path / "resumed"
    assert train.train(_args(dataset, resumed, start), stop_event=stop, on_step=on_step) == train.EXIT_INTERRUPTED
    assert train.train(_args(dataset, resumed, start)) == 0
    a, b = _state(straight), _state(resumed)
    for part in ("model", "ema"):
        assert all(torch.equal(a[part][key], b[part][key]) for key in a[part]), part
    # Both parts learn, the published backbone at its lower rate.
    moved = {part: max(float((a["model"][key] - value).abs().max()) for key, value in blob["state_dict"].items()
                       if key.startswith("backbone.") == (part == "backbone")) for part in ("backbone", "decoder")}
    assert 0 < moved["backbone"] < moved["decoder"]
    net, meta = checkpoints.load_checkpoint(straight / train.SNAPSHOT_DIR / "epoch_001_ema.pt")
    assert isinstance(net, V.DinoV2Seg) and meta["model"] == "dinov2_s14" and meta["arch"] == blob["arch"]
    with torch.no_grad():
        assert net.eval()(torch.rand(1, 3, 40, 50)).shape == (1, 10, 40, 50)
    # A campaign of it stages its start and no Group 2 original.
    campaign = {"schema": "g3-seg-campaign-v1", "root": str(tmp_path / "campaign"), "dataset": str(dataset),
                "model": "dinov2_s14", "train_renderers": ["raster"], "score_set": "val", "doublings": [1],
                "rule": {}, "runs": [{"name": "r1", "target": 1, "args": ["--init-checkpoint", str(start)]}]}
    paths, totals = R.campaign_inputs(campaign)
    assert start.resolve() in {path.resolve() for path in paths} and totals["original"]["files"] == 0


def test_a_dinov2_run_needs_its_own_kind_of_start(dataset, tmp_path):
    base = ["--model", "dinov2_s14", "--dataset", str(dataset), "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        train.parse_args(base)                                # no Group 2 original to start from
    with pytest.raises(ValueError, match="no Group 2 original"):
        checkpoints.build_contender("dinov2_s14", tmp_path)
    start = _start(dataset, tmp_path / "start")
    with pytest.raises(ValueError, match="checkpoint of dinov2_b14"):
        train.train(_args(dataset, tmp_path / "b14", start, model="dinov2_b14"))
    blob = torch.load(start, map_location="cpu", weights_only=True)
    for provenance, match in (({**blob["provenance"], "train_fingerprint": "another split"}, "another split"),
                              ({**blob["provenance"], "init_kind": "imagenet"}, "None")):
        torch.save({**blob, "provenance": provenance}, tmp_path / "foreign.pt")
        with pytest.raises(ValueError, match=match):
            train.train(_args(dataset, tmp_path / "foreign", tmp_path / "foreign.pt"))
        assert not (tmp_path / "foreign").exists()
