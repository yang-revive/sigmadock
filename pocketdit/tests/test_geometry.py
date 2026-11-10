"""Local ligand-pocket geometry (``ModelConfig.lp_geometry``), surface vectors, pair FiLM and dropout."""

import json
import math
from dataclasses import replace

import pytest
import torch
from rdkit import Chem

from conftest import DUMMY, load_item, tiny_config
from test_cli import TINY
from test_model import noisy_pose, random_rotation
from pocketdit import data, dock, train
from pocketdit.chem import ELEMENTS, VDW_RADII
from pocketdit.data import SURFACE_SCALES, PocketCrop, collate, crop_pocket, surface_vectors
from pocketdit.flow import FlowConfig, flow_matching_loss, rmsd, sample
from pocketdit.model import SHORT_GRID, VDW_GRID, GridRBF, PocketDiT, envelope

LOCAL = ("short", "short+long")


def config(geometry: str, film: bool = False, **kw):
    return replace(tiny_config(), lp_geometry=geometry, pair_film=film, **kw)


def randomised(cfg, seed: int = 0) -> PocketDiT:
    """All weights random, so zero-initialised layers do not hide bugs."""
    torch.manual_seed(seed)
    model = PocketDiT(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.2)
    return model


def moved(batch: dict, R: torch.Tensor, shift: torch.Tensor) -> dict:
    return dict(
        batch,
        poc_pos=batch["poc_pos"] @ R.T + shift,
        pocket_com=batch["pocket_com"] @ R.T + shift,
        poc_surface=batch["poc_surface"] @ R.T,  # directions: they turn but do not shift
    )


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------
def test_vdw_radii_put_the_posebusters_clash_line_where_it_should_be():
    r = dict(zip(ELEMENTS, VDW_RADII, strict=False))
    assert len(VDW_RADII) == len(ELEMENTS) + 1  # the "other" slot
    assert 0.75 * (r["O"] + r["O"]) == pytest.approx(2.325)
    assert 0.75 * (r["C"] + r["O"]) == pytest.approx(2.4375)
    assert 0.75 * (r["C"] + r["C"]) == pytest.approx(2.55)


def test_short_grid_is_finest_where_contacts_are_decided():
    rbf = GridRBF(SHORT_GRID)
    mu, sigma = rbf.mu, rbf.sigma
    fine = (mu >= 2.0) & (mu <= 4.6)
    assert int(fine.sum()) == 14 and torch.allclose(sigma[fine], torch.full((14,), 0.2))
    assert ((mu > 2.3) & (mu < 2.65)).sum() >= 2  # PoseBusters' clash line, 2.33-2.62 Å
    assert torch.allclose(sigma[mu < 2.0], torch.full((int((mu < 2.0).sum()),), 0.4))
    assert torch.all(mu[1:] > mu[:-1])
    vdw = GridRBF(VDW_GRID).mu
    assert torch.isclose(vdw, torch.tensor(0.75)).any()  # a centre on the clash line itself


def test_envelope_is_one_then_a_smooth_cosine_then_zero():
    d = torch.linspace(0.0, 6.0, 601)
    e = envelope(d, 4.0, 5.0)
    assert torch.all(e[d <= 4.0] == 1) and torch.all(e[d >= 5.0] == 0)
    assert torch.all(e[1:] <= e[:-1])  # monotone
    assert (e[1:] - e[:-1]).abs().max() < 0.02  # no step
    assert envelope(torch.tensor(4.5), 4.0, 5.0).item() == pytest.approx(0.5)


# --------------------------------------------------------------------------------------
# Surface vectors
# --------------------------------------------------------------------------------------
def slab() -> torch.Tensor:
    """Protein filling z <= 0 on a 1.5 Å lattice, wide enough that its sides are out of range."""
    ax = torch.arange(-15.0, 15.01, 1.5)
    depth = torch.arange(-21.0, 0.01, 1.5)
    return torch.cartesian_prod(ax, ax, depth)


def test_surface_vectors_point_out_of_the_protein():
    shell = slab()
    surface, middle = torch.tensor([0.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, -10.5])
    v = surface_vectors(torch.stack([surface, middle]), shell)  # [2, scales, 3]
    for s in range(len(SURFACE_SCALES)):
        top = v[0, s]
        assert top[2] / top.norm() > 0.99 and top.norm() > 0.3  # out of the slab, and clearly one-sided
        assert v[1, s].norm() < 0.05  # deep inside: no preferred direction


def test_surface_vectors_turn_with_the_complex():
    shell = slab()[::7] + 0.3 * torch.randn(len(slab()[::7]), 3, generator=torch.Generator().manual_seed(0))
    pos = shell[:20]
    R, shift = random_rotation(3), torch.tensor([5.0, -2.0, 9.0])
    assert torch.allclose(surface_vectors(pos @ R.T + shift, shell @ R.T + shift), surface_vectors(pos, shell) @ R.T,
                          atol=1e-5)  # fmt: skip


def test_crop_takes_surface_vectors_from_the_whole_shell(items_uncropped):
    """The crop's outer atoms are missing their far side; the vectors must not be."""
    item = items_uncropped[0]
    out = crop_pocket(item, PocketCrop(), train=False)
    assert out["poc_surface"].shape == (len(out["poc_pos"]), len(SURFACE_SCALES), 3)
    assert torch.allclose(out["poc_surface"], surface_vectors(out["poc_pos"], item["poc_pos"]))
    from_crop_only = surface_vectors(out["poc_pos"], out["poc_pos"])
    assert (out["poc_surface"] - from_crop_only).norm(dim=-1).max() > 0.2


def test_collate_pads_surface_vectors_with_zeros(items):
    batch = collate(items[::-1])
    m = len(items[1]["poc_pos"])
    assert batch["poc_surface"].shape[:2] == batch["poc_pos"].shape[:2]
    assert torch.equal(batch["poc_surface"][0, :m], items[1]["poc_surface"])
    assert torch.all(batch["poc_surface"][0, m:] == 0)


# --------------------------------------------------------------------------------------
# The model in the local geometries
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("geometry", LOCAL)
@pytest.mark.parametrize("film", [False, True])
def test_zero_init_returns_input(items, geometry, film):
    model = PocketDiT(config(geometry, film, dropout=0.1)).eval()
    batch = collate(items)
    x_t = noisy_pose(batch)
    with torch.no_grad():
        assert torch.allclose(model(batch, x_t, torch.full((2,), 0.3)), x_t)


@pytest.mark.parametrize("geometry", LOCAL)
@pytest.mark.parametrize("film", [False, True])
def test_se3_equivariance(items, geometry, film):
    model = randomised(config(geometry, film))
    batch = collate(items)
    x_t, t = noisy_pose(batch, t=0.8), torch.tensor([0.2, 0.7])
    R, shift = random_rotation(0), torch.tensor([3.0, -7.0, 11.0])
    with torch.no_grad():
        out = model(batch, x_t, t)
        out_moved = model(moved(batch, R, shift), x_t @ R.T + shift, t)
    mask = batch["lig_mask"]
    assert (out - x_t)[mask].abs().max() > 0.5  # the randomised model really moves atoms
    assert torch.allclose(out_moved[mask], out[mask] @ R.T + shift, atol=1e-3)


@pytest.mark.parametrize("geometry", LOCAL)
def test_reflection_changes_output_for_chiral_ligand(items, geometry):
    model = randomised(config(geometry))
    batch = collate(items[:1])
    x_t, t = noisy_pose(batch, t=0.8), torch.tensor([0.5])
    mirrored = dict(batch, poc_pos=-batch["poc_pos"], pocket_com=-batch["pocket_com"], poc_surface=-batch["poc_surface"])
    with torch.no_grad():
        out = model(batch, x_t, t)
        out_mirror = model(mirrored, -x_t, t)
    assert not torch.allclose(out_mirror, -out, atol=1e-2)


@pytest.mark.parametrize("geometry", LOCAL)
@pytest.mark.parametrize("film", [False, True])
def test_padding_invariance(items, geometry, film):
    model = randomised(config(geometry, film))
    alone, padded = collate(items[1:]), collate(items[::-1])
    n = int(alone["lig_mask"].sum())
    x_t = noisy_pose(padded, t=0.8)
    with torch.no_grad():
        out_alone = model(alone, x_t[:1, :n], torch.tensor([0.4]))
        out_padded = model(padded, x_t, torch.tensor([0.4, 0.9]))
    assert torch.allclose(out_alone[0], out_padded[0, :n], atol=1e-4)
    assert math.isfinite(out_padded.abs().sum().item())


def test_short_sees_only_the_pocket_atoms_in_reach(items):
    """With the pocket tokens held fixed, moving atoms that stay out of reach changes nothing -- in
    "short". In "short+long" it does: that is the long channel."""
    batch = collate(items[:1])
    x_t, t = noisy_pose(batch, t=0.9), torch.tensor([0.6])
    far = torch.cdist(batch["poc_pos"][0], x_t[0]).min(1).values > 7.0
    assert far.sum() > 20
    nudge = torch.zeros_like(batch["poc_pos"])
    nudge[0, far] = 0.3 * torch.randn(int(far.sum()), 3, generator=torch.Generator().manual_seed(0))
    nudged = dict(batch, poc_pos=batch["poc_pos"] + nudge)
    assert torch.cdist(nudged["poc_pos"][0, far], x_t[0]).min() > 5.0  # still out of reach
    changed = {}
    for geometry in LOCAL:
        model = randomised(config(geometry))
        with torch.no_grad():
            h_p = model.encode_pocket(batch)
            changed[geometry] = (model(nudged, x_t, t, h_p=h_p) - model(batch, x_t, t, h_p=h_p)).abs().max().item()
    assert changed["short"] < 1e-5
    assert changed["short+long"] > 1e-3


def test_an_atom_with_nothing_in_reach_stays_finite_and_ignores_the_pocket(items):
    batch = collate(items[:1])
    x_t = noisy_pose(batch, t=0.9) + torch.tensor([60.0, 0.0, 0.0])  # far out in solvent
    model = randomised(config("short"))
    with torch.no_grad():
        h_p = model.encode_pocket(batch)
        out = model(batch, x_t, torch.tensor([0.5]), h_p=h_p)
        shuffled = dict(batch, poc_pos=batch["poc_pos"] + torch.randn_like(batch["poc_pos"]))
        out2 = model(shuffled, x_t, torch.tensor([0.5]), h_p=h_p)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, out2, atol=1e-6)


def test_pair_film_starts_as_the_unconditioned_model(items):
    batch = collate(items)
    x_t, t = noisy_pose(batch, t=0.8), torch.tensor([0.1, 0.8])
    plain = randomised(config("short+long"))
    film = PocketDiT(config("short+long", film=True)).eval()
    missing, unexpected = film.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("film_") for k in missing) and missing
    with torch.no_grad():
        assert torch.allclose(film(batch, x_t, t), plain(batch, x_t, t), atol=1e-6)
        for name in missing:
            film.get_parameter(name).normal_(0, 0.2)
        assert not torch.allclose(film(batch, x_t, t), plain(batch, x_t, t), atol=1e-3)


def test_dropout_is_on_in_training_and_off_in_eval(items):
    batch = collate(items)
    x_t, t = noisy_pose(batch, t=0.8), torch.tensor([0.3, 0.6])
    dropped = randomised(config("short", dropout=0.3))
    plain = PocketDiT(config("short")).eval()
    plain.load_state_dict(dropped.state_dict())  # dropout has no parameters
    with torch.no_grad():
        assert torch.equal(dropped(batch, x_t, t), plain(batch, x_t, t))
        dropped.train()
        a, b = dropped(batch, x_t, t), dropped(batch, x_t, t)
    assert not torch.allclose(a, b)


def test_legacy_keeps_the_original_parameters_and_ignores_surface_vectors(items):
    legacy = PocketDiT(tiny_config())
    names = set(legacy.state_dict())
    assert not any(k.startswith(("short_", "long_", "film_", "null_token")) or "null_bias" in k for k in names)
    assert not any("exposure" in k or "_far" in k for k in names)
    model = randomised(tiny_config())
    batch = collate(items)
    x_t, t = noisy_pose(batch), torch.tensor([0.3, 0.6])
    with torch.no_grad():
        noisy = dict(batch, poc_surface=torch.randn_like(batch["poc_surface"]))
        assert torch.equal(model(batch, x_t, t), model(noisy, x_t, t))


def test_local_geometry_needs_surface_vectors(items):
    batch = collate(items)
    del batch["poc_surface"]
    with pytest.raises(KeyError, match="poc_surface"):
        PocketDiT(config("short")).encode_pocket(batch)


def test_unknown_geometry_is_refused():
    with pytest.raises(ValueError, match="lp_geometry"):
        PocketDiT(config("medium"))


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("geometry", LOCAL)
def test_loss_and_backward(items, geometry):
    torch.manual_seed(0)
    model = PocketDiT(config(geometry, film=True, dropout=0.1))
    loss, _ = flow_matching_loss(model, collate(items), FlowConfig())
    loss.backward()
    assert torch.isfinite(loss)
    grads = {n: p.grad for n, p in model.named_parameters()}
    assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
    assert grads["short_dist.0.weight"].abs().sum() > 0 or grads["head.w_lp.3.weight"].abs().sum() > 0


@pytest.mark.parametrize("geometry", LOCAL)
def test_overfit_single_complex(geometry):
    """The same sanity check as test_flow.test_overfit_single_complex, in the local geometries."""
    if not DUMMY.exists():
        pytest.skip("example data not found")
    torch.manual_seed(0)
    batch = collate([load_item("1U1C_BAU", crop=PocketCrop(max_atoms=96, cutoff=5.0))] * 8)
    model = PocketDiT(config(geometry, film=True))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    cfg = FlowConfig()
    for _ in range(600):
        loss, _ = flow_matching_loss(model, batch, cfg)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    r = rmsd(sample(model, batch, cfg), batch["lig_pos"], batch["lig_mask"])
    assert r.median() < 1.5, r


def test_cli_trains_and_docks_with_the_local_geometry(tmp_path):
    cache, run = tmp_path / "cache", tmp_path / "run"
    data.main(["--root", str(DUMMY), "--out", str(cache), "--workers", "1"])
    flags = ["--model.lp_geometry", "short+long", "--model.pair_film", "true", "--model.dropout", "0.1"]
    train.main(["--train_dir", str(cache), "--val_dir", str(cache), "--out_dir", str(run), "--max_steps", "4",
                "--batch_size", "4", "--num_workers", "0", "--log_every", "2", "--val_every", "4",
                "--val_num_sampled", "4", "--flow.num_steps", "3", *TINY, *flags])  # fmt: skip
    ckpt = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    assert ckpt["config"]["model"]["lp_geometry"] == "short+long"
    assert ckpt["config"]["model"]["pair_film"] is True and ckpt["config"]["model"]["dropout"] == 0.1
    logged = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert any(math.isfinite(entry.get("val/rmsd_median", math.nan)) for entry in logged)

    model, _, _ = dock.load_model(run / "last.pt", torch.device("cpu"))
    assert model.cfg.lp_geometry == "short+long" and not model.training
    folder = DUMMY / "1G9V_RQ3"
    dock.main(["--ckpt", str(run / "last.pt"), "--protein", str(folder / "1G9V_RQ3_protein.pdb"),
               "--ligand", str(folder / "query_1V4S_MRK.sdf"), "--ref", str(folder / "1G9V_RQ3_ligand.sdf"),
               "--num_samples", "2", "--out_dir", str(tmp_path / "docked")])  # fmt: skip
    poses = [m for m in Chem.SDMolSupplier(str(tmp_path / "docked" / "1G9V_RQ3__query_1V4S_MRK.sdf")) if m]
    assert len(poses) == 2
