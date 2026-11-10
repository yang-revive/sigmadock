import json

import pytest
import torch
from rdkit import Chem
from torch.utils.data import DataLoader

from conftest import DUMMY
from pocketdit import data, dock, train

TINY = ["--model.dim", "32", "--model.depth", "1", "--model.heads", "2", "--model.pocket_depth", "1",
        "--model.pair_dim", "8", "--model.head_hidden", "8", "--model.num_rbf", "8"]  # fmt: skip


def test_preprocess_train_sample(tmp_path):
    cache = tmp_path / "cache"
    data.main(["--root", str(DUMMY), "--out", str(cache), "--workers", "1"])
    assert len(list(cache.glob("*.pt"))) == 10

    run = tmp_path / "run"
    train.main(["--train_dir", str(cache), "--val_dir", str(cache), "--out_dir", str(run), "--max_steps", "4",
                "--batch_size", "4", "--num_workers", "0", "--log_every", "2", "--val_every", "4",
                "--val_num_sampled", "4", "--flow.num_steps", "3", "--crop.max_atoms", "128", *TINY])  # fmt: skip
    assert (run / "last.pt").exists()
    logged = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert sum("val/rmsd_median" in entry for entry in logged) == 1
    assert all("centroid_err" in entry for entry in logged if "coord_mse" in entry)
    assert any("val/centroid_err_median" in entry for entry in logged)

    # The budget travels in the checkpoint, so docking reproduces the pocket that was trained on.
    ckpt = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    assert ckpt["config"]["crop"]["max_atoms"] == 128

    # Checkpoint selection: best.pt is the min val/rmsd_median, in the same state-dict layout as
    # last.pt (so docking loads it). Validation itself must be deterministic and leave the training
    # RNG alone, or selecting the minimum validation score is picking noise.
    best = json.loads((run / "best.json").read_text())
    medians = [entry["val/rmsd_median"] for entry in logged if "val/rmsd_median" in entry]
    assert (run / "best.pt").exists()
    assert best["metric"] == "val/rmsd_median" and best["path"] == "best.pt" and best["step"] == 4
    assert best["value"] == min(medians)
    dock.load_model(run / "best.pt", torch.device("cpu"))

    model, flow, crop = dock.load_model(run / "last.pt", torch.device("cpu"))
    cfg = train.TrainConfig(val_num_sampled=4, flow=flow)
    loader = DataLoader(data.ComplexDataset(cache, crop, train=False), batch_size=4, collate_fn=data.collate)
    rng_before = torch.get_rng_state()
    first = train.validate(model, loader, cfg, torch.device("cpu"))
    assert torch.equal(torch.get_rng_state(), rng_before)  # the training RNG is put back
    torch.manual_seed(999)  # a different global RNG state must not move the val numbers
    assert train.validate(model, loader, cfg, torch.device("cpu")) == first
    assert "val/rmsd_median" in first

    # A restart must keep the best score it already found instead of resetting the record.
    (run / "best.json").write_text(json.dumps({**best, "value": -1.0}))
    train.main(["--train_dir", str(cache), "--val_dir", str(cache), "--out_dir", str(run),
                "--resume", str(run / "last.pt"), "--max_steps", "8", "--batch_size", "4",
                "--num_workers", "0", "--log_every", "2", "--val_every", "4",
                "--val_num_sampled", "4", "--flow.num_steps", "3", "--crop.max_atoms", "128", *TINY])  # fmt: skip
    assert json.loads((run / "best.json").read_text())["value"] == -1.0  # no later val beat it

    folder = DUMMY / "1G9V_RQ3"
    dock.main(["--ckpt", str(run / "last.pt"), "--protein", str(folder / "1G9V_RQ3_protein.pdb"),
                 "--ligand", str(folder / "query_1V4S_MRK.sdf"), "--ref", str(folder / "1G9V_RQ3_ligand.sdf"),
                 "--num_samples", "3", "--out_dir", str(tmp_path / "docked")])  # fmt: skip
    poses = [m for m in Chem.SDMolSupplier(str(tmp_path / "docked" / "1G9V_RQ3__query_1V4S_MRK.sdf")) if m]
    assert len(poses) == 3


def test_dock_from_an_explicit_centre(tmp_path):
    """--center gives a point, so the shell has to reach out by a ligand radius to find a pocket."""
    cache, run = tmp_path / "cache", tmp_path / "run"
    data.main(["--root", str(DUMMY), "--out", str(cache), "--workers", "1"])
    train.main(["--train_dir", str(cache), "--out_dir", str(run), "--max_steps", "2", "--batch_size", "2",
                "--num_workers", "0", "--log_every", "2", "--flow.num_steps", "2", *TINY])  # fmt: skip

    folder = DUMMY / "1V4S_MRK"
    ligand = next(folder.glob("*_ligand.sdf"))
    centre = Chem.SDMolSupplier(str(ligand))[0].GetConformer().GetPositions().mean(axis=0)
    model, flow, crop = dock.load_model(run / "last.pt", torch.device("cpu"))
    poses = dock.dock(
        model, flow, crop,
        folder / "1V4S_MRK_protein.pdb", ligand, None,
        center=[float(c) for c in centre], num_samples=2, num_steps=2,
        pocket_cutoff=8.0, center_margin=6.0, device=torch.device("cpu"),
    )  # fmt: skip
    assert len(poses) == 2
    # A pose generated from a bare centre still lands inside the pocket, not out in solvent.
    pos = poses[0].GetConformer().GetPositions()
    assert ((pos - centre) ** 2).sum(axis=1).max() ** 0.5 < 25.0


def test_fragment_mode_end_to_end(tmp_path):
    """--fragments caches the targets, --flow.fragments trains on them, and docking reads the mode
    back from the checkpoint."""
    cache, run = tmp_path / "cache", tmp_path / "run"
    data.main(["--root", str(DUMMY), "--out", str(cache), "--workers", "1", "--fragments"])
    files = sorted(cache.glob("*.pt"))
    assert len(files) == 10
    item = torch.load(files[0], weights_only=True)
    assert set(data.FRAGMENT_KEYS + data.FRAGMENT_TARGET_KEYS) <= set(item)
    assert len(item["frag_idx"]) == len(item["lig_pos"])

    train.main(["--train_dir", str(cache), "--val_dir", str(cache), "--out_dir", str(run), "--max_steps", "4",
                "--batch_size", "4", "--num_workers", "0", "--log_every", "2", "--val_every", "4",
                "--val_num_sampled", "4", "--flow.num_steps", "3", "--flow.fragments", "true", *TINY])  # fmt: skip
    logged = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert all("rot_loss" in entry for entry in logged if "coord_mse" in entry)
    floors = [entry["val/floor_median"] for entry in logged if "val/floor_median" in entry]
    assert len(floors) == 1 and 0 < floors[0] < 0.3  # ETKDG templates, as cached
    ckpt = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    assert ckpt["config"]["flow"]["fragments"] is True

    folder = DUMMY / "1G9V_RQ3"
    dock.main(["--ckpt", str(run / "last.pt"), "--protein", str(folder / "1G9V_RQ3_protein.pdb"),
               "--ligand", str(folder / "query_1V4S_MRK.sdf"), "--ref", str(folder / "1G9V_RQ3_ligand.sdf"),
               "--num_samples", "3", "--template", "etkdg", "--out_dir", str(tmp_path / "docked")])  # fmt: skip
    poses = [m for m in Chem.SDMolSupplier(str(tmp_path / "docked" / "1G9V_RQ3__query_1V4S_MRK.sdf")) if m]
    assert len(poses) == 3
    assert all(pose.HasProp("max_joint_dev") for pose in poses)


def test_fragment_training_needs_a_fragment_cache(tmp_path):
    cache = tmp_path / "cache"
    data.main(["--root", str(DUMMY), "--out", str(cache), "--workers", "1"])
    with pytest.raises(ValueError, match="--fragments"):
        train.main(["--train_dir", str(cache), "--out_dir", str(tmp_path / "run"), "--max_steps", "1",
                    "--num_workers", "0", "--flow.fragments", "true", *TINY])  # fmt: skip


def test_a_ligand_over_the_fragment_cap_is_filed_as_a_failure(tmp_path):
    """Over rigid.MAX_LIGAND_ATOMS the fragment target refuses, and preprocessing lists the
    complex in failures.txt rather than caching something that cannot be trained on."""
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("C" * 52))
    AllChem.EmbedMolecule(mol, randomSeed=0)
    site = Chem.SDMolSupplier(str(DUMMY / "1U1C_BAU" / "1U1C_BAU_ligand.sdf"))[0].GetConformer().GetPositions()
    conf = mol.GetConformer()  # into the binding site, or there is no pocket to cut
    shift = site.mean(0) - conf.GetPositions().mean(0)
    for i, p in enumerate(conf.GetPositions() + shift):
        conf.SetAtomPosition(i, p.tolist())
    folder = tmp_path / "data" / "big"
    folder.mkdir(parents=True)
    with Chem.SDWriter(str(folder / "big_ligand.sdf")) as w:
        w.write(Chem.RemoveHs(mol))
    (folder / "big_protein.pdb").write_text((DUMMY / "1U1C_BAU" / "1U1C_BAU_protein.pdb").read_text())
    data.main(["--root", str(tmp_path / "data"), "--out", str(tmp_path / "plain"), "--workers", "1"])
    data.main(["--root", str(tmp_path / "data"), "--out", str(tmp_path / "frag"), "--workers", "1", "--fragments"])
    assert len(list((tmp_path / "plain").glob("*.pt"))) == 1  # the all-atom cache is not capped at 50
    assert not list((tmp_path / "frag").glob("*.pt"))
    assert "out of scope" in (tmp_path / "frag" / "failures.txt").read_text()


def test_conformer_prior_end_to_end(tmp_path):
    """Preprocess (templates on by default) -> train with --flow.prior conformer -> dock, and the
    docked poses differ from one another; a cache made with --no_lig_template is refused."""
    cache = tmp_path / "cache"
    data.main(["--root", str(DUMMY), "--out", str(cache), "--workers", "1"])
    item = torch.load(next(cache.glob("*.pt")), weights_only=True)
    assert data.TEMPLATE_KEY in item and item[data.TEMPLATE_KEY].shape == item["lig_pos"].shape
    assert item[data.TEMPLATE_KEY].mean(0).abs().max() < 1e-4  # centred

    run = tmp_path / "run"
    train.main(["--train_dir", str(cache), "--val_dir", str(cache), "--out_dir", str(run), "--max_steps", "4",
                "--batch_size", "4", "--num_workers", "0", "--log_every", "2", "--val_every", "4",
                "--val_num_sampled", "4", "--flow.num_steps", "3", "--flow.prior", "conformer", *TINY])  # fmt: skip
    ckpt = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    assert ckpt["config"]["flow"]["prior"] == "conformer"

    folder = DUMMY / "1G9V_RQ3"
    dock.main(["--ckpt", str(run / "last.pt"), "--protein", str(folder / "1G9V_RQ3_protein.pdb"),
               "--ligand", str(folder / "1G9V_RQ3_ligand.sdf"), "--num_samples", "3",
               "--out_dir", str(tmp_path / "docked")])  # fmt: skip
    poses = [m for m in Chem.SDMolSupplier(str(tmp_path / "docked" / "1G9V_RQ3__1G9V_RQ3_ligand.sdf")) if m]
    assert len(poses) == 3
    xyz = [m.GetConformer().GetPositions() for m in poses]
    assert all(((xyz[i] - xyz[j]) ** 2).sum(1).mean() ** 0.5 > 1.0 for i in range(3) for j in range(i))

    bare = tmp_path / "bare"
    data.main(["--root", str(DUMMY), "--out", str(bare), "--workers", "1", "--no_lig_template"])
    assert data.TEMPLATE_KEY not in torch.load(next(bare.glob("*.pt")), weights_only=True)
    with pytest.raises(ValueError, match="lig_template"):
        train.main(["--train_dir", str(bare), "--out_dir", str(tmp_path / "run2"), "--max_steps", "1",
                    "--num_workers", "0", "--flow.prior", "conformer", *TINY])  # fmt: skip
