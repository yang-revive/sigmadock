import pytest
import torch
from torch import nn

from conftest import DUMMY, load_item, tiny_config
from pocketdit.data import TEMPLATE_KEY, PocketCrop, collate
from pocketdit.flow import (
    FlowConfig,
    centroid_error,
    draw_prior,
    flow_matching_loss,
    rmsd,
    sample,
    sample_conformer_prior,
    sample_prior,
)
from pocketdit.model import PocketDiT


class Oracle(nn.Module):
    """Always predicts the true pose: the sampler must then land exactly on it."""

    def encode_pocket(self, batch):
        return None

    def forward(self, batch, x_t, t, h_p=None):
        return batch["lig_pos"]


def test_sampler_integrates_to_prediction(items):
    batch = collate(items)
    x = sample(Oracle(), batch, FlowConfig(), num_steps=7)
    assert torch.allclose(x, batch["lig_pos"], atol=1e-4)


def test_loss_and_backward(items):
    torch.manual_seed(0)
    model = PocketDiT(tiny_config())
    loss, metrics = flow_matching_loss(model, collate(items), FlowConfig())
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert set(metrics) == {"loss", "coord_mse", "dist_mse", "centroid_err"}


def test_prior_is_centred_on_the_pocket_not_the_ligand(items):
    """The prior must not hand the model the answer's centroid. See flow.sample_prior."""
    batch = collate(items * 400)
    torch.manual_seed(0)
    x0 = sample_prior(batch, std=FlowConfig().prior_std, center_noise=0.0)
    mask = batch["lig_mask"].unsqueeze(-1).float()
    mean = (x0 * mask).sum(1) / mask.sum(1)
    # Averaged over many draws the prior sits on pocket_com, which is not the ligand's centroid.
    for b in range(len(items)):
        draws = mean[b :: len(items)]
        assert torch.allclose(draws.mean(0), batch["pocket_com"][b], atol=0.2)
        assert (batch["pocket_com"][b] - batch["lig_pos"][b][batch["lig_mask"][b]].mean(0)).norm() > 0.5


def test_centre_noise_widens_the_offset_the_model_must_correct(items):
    batch = collate(items * 200)
    cfg = FlowConfig()
    torch.manual_seed(0)
    quiet = centroid_error(sample_prior(batch, cfg.prior_std, 0.0), batch["lig_pos"], batch["lig_mask"])
    noisy = centroid_error(sample_prior(batch, cfg.prior_std, cfg.center_noise), batch["lig_pos"], batch["lig_mask"])
    assert noisy.mean() > quiet.mean()
    # Sampling keeps the same jitter on, just a smaller one, so x_0 stays in distribution.
    assert 0 < cfg.sample_center_noise <= cfg.center_noise


def test_centroid_error_ignores_padding(items):
    batch = collate(items)
    x = batch["lig_pos"].clone()
    shift = torch.tensor([0.0, 3.0, 4.0])
    x[batch["lig_mask"]] += shift
    assert torch.allclose(centroid_error(x, batch["lig_pos"], batch["lig_mask"]), torch.full((2,), 5.0), atol=1e-4)
    x[~batch["lig_mask"]] += 100.0  # padded rows must not leak in
    assert torch.allclose(centroid_error(x, batch["lig_pos"], batch["lig_mask"]), torch.full((2,), 5.0), atol=1e-4)


def test_overfit_single_complex():
    """A tiny model must learn to dock one complex from noise (sanity check of the whole stack)."""
    if not DUMMY.exists():
        pytest.skip("example data not found")
    torch.manual_seed(0)
    batch = collate([load_item("1U1C_BAU", crop=PocketCrop(max_atoms=96, cutoff=5.0))] * 8)
    model = PocketDiT(tiny_config())
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    cfg = FlowConfig()
    for _ in range(600):  # ~40 s on 4 CPU cores; medians 0.3-0.9 Å over seeds 0-2
        loss, _ = flow_matching_loss(model, batch, cfg)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    r = rmsd(sample(model, batch, cfg), batch["lig_pos"], batch["lig_mask"])
    assert r.median() < 1.5, r


# --------------------------------------------------------------------------------------
# Conformer prior
# --------------------------------------------------------------------------------------
def test_conformer_prior_is_a_rigid_copy_of_the_template(items):
    batch = collate(items)
    torch.manual_seed(0)
    x0 = sample_conformer_prior(batch, trans_std=2.0, atom_std=0.0, center_noise=0.0)
    for b in range(len(items)):
        m = batch["lig_mask"][b]
        # Re-centre before taking distances: cdist's matrix-multiply path loses ~0.1 Å on the diagonal
        # at |x| ~ 140 Å, which is a property of fp32, not of the prior.
        local = x0[b][m] - x0[b][m].mean(0)
        d0 = torch.cdist(local, local)
        dt = torch.cdist(batch[TEMPLATE_KEY][b][m], batch[TEMPLATE_KEY][b][m])
        assert (d0 - dt).abs().max() < 2e-2  # the template's geometry, to fp32 precision at |x| ~ 140 Å
        assert torch.all(x0[b][~m] == 0)  # padding stays at the origin
        # The template is an ETKDG conformer, not the bound one: a free ligand is never the crystal pose.
        d1 = torch.cdist(batch["lig_pos"][b][m], batch["lig_pos"][b][m])
        assert (dt - d1).abs().max() > 0.3


def test_conformer_prior_rotations_are_uniform_and_centred_on_the_pocket(items):
    batch = collate(items * 500)
    torch.manual_seed(0)
    x0 = sample_conformer_prior(batch, trans_std=2.0, atom_std=0.0, center_noise=0.0)
    mask = batch["lig_mask"].unsqueeze(-1).float()
    centroid = (x0 * mask).sum(1) / mask.sum(1)
    for b in range(len(items)):
        draws = centroid[b :: len(items)]
        assert torch.allclose(draws.mean(0), batch["pocket_com"][b], atol=0.4)
        assert 1.5 < draws.std(0).mean() < 2.5  # trans_std, per axis
        # Uniform rotations average every atom's offset from the centroid to zero, while each
        # individual draw keeps it at the template's radius.
        rel = (x0[b :: len(items)] - draws[:, None]) * mask[b :: len(items)]
        n = int(batch["lig_mask"][b].sum())
        assert rel.mean(0)[:n].norm(dim=-1).max() < 0.4
        assert rel[0, :n].norm(dim=-1).max() > 2.0


def test_draw_prior_dispatches_and_checks(items):
    batch = collate(items)
    torch.manual_seed(0)
    a = draw_prior(batch, FlowConfig(prior="atoms", sample_center_noise=0.0), train=False)
    torch.manual_seed(0)
    assert torch.equal(a, sample_prior(batch, FlowConfig().prior_std, 0.0))
    c = draw_prior(batch, FlowConfig(prior="conformer"), train=True)
    assert c.shape == batch["lig_pos"].shape
    with pytest.raises(ValueError, match="prior"):
        draw_prior(batch, FlowConfig(prior="banana"), train=True)
    without = {k: v for k, v in batch.items() if k != TEMPLATE_KEY}
    with pytest.raises(KeyError, match="lig_template"):
        draw_prior(without, FlowConfig(prior="conformer"), train=True)


def test_conformer_prior_loss_backward_and_sampler(items):
    torch.manual_seed(0)
    batch = collate(items)
    cfg = FlowConfig(prior="conformer")
    model = PocketDiT(tiny_config())
    loss, metrics = flow_matching_loss(model, batch, cfg)
    loss.backward()
    assert torch.isfinite(loss) and set(metrics) == {"loss", "coord_mse", "dist_mse", "centroid_err"}
    assert torch.allclose(sample(Oracle(), batch, cfg, num_steps=5), batch["lig_pos"], atol=1e-4)


def test_conformer_prior_makes_draws_differ(items):
    """A zero-initialised model returns x_0, so the samples show the prior's own spread: whole
    different orientations, not the sub-angstrom jitter the independent-atom prior collapses to."""
    batch = collate(items)
    model = PocketDiT(tiny_config()).eval()
    cfg = FlowConfig(prior="conformer")
    torch.manual_seed(1)
    a = sample(model, batch, cfg, num_steps=3)
    torch.manual_seed(2)
    b = sample(model, batch, cfg, num_steps=3)
    assert (rmsd(a, b, batch["lig_mask"]) > 1.5).all()
    assert (centroid_error(a, b, batch["lig_mask"]) > 0.5).all()
