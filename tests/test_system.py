import numpy as np
import pandas as pd
import pytest
import torch

from xmorl.analysis import trace
from xmorl.audit import COALITIONS, dtw, sat_contacts, shapley
from xmorl.evaluate import SUITES, unpack
from xmorl.learn import RESULTS, SEEDS, VARIANTS, Actor, Instruments, advantages, tensor
from xmorl.proof import main as verify
from xmorl.world import DT, RADIUS, Fleet, contacts, scene, unsafe


def test_segment_grazing_parallel_and_tunneling():
    box = np.array([[1.0, 1.0, 1.0, 3.0, 3.0, 3.0]])
    assert contacts(np.array([0.0, 2.0, 2.0]), np.array([5.0, 2.0, 2.0]), box, 0.0)
    assert contacts(np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0]), box, 0.0)
    assert not contacts(np.array([0.0, 1.0, 1.0]), np.array([0.0, 4.0, 4.0]), box, 0.75)
    assert contacts(np.array([0.0, 0.25, 1.0]), np.array([1.0, 0.25, 1.0]), box, 0.75)


def test_two_independent_collision_implementations():
    rng = np.random.default_rng(734)
    p, q = rng.normal(size=(2, 5000, 3))
    box = rng.normal(size=(5000, 3, 3))
    box = np.concatenate([box, box + 0.4], axis=2)
    assert np.array_equal(contacts(p, q, box, 0.1), sat_contacts(p, q, box, 0.1))


def test_shapley_linear_and_interaction():
    value = COALITIONS[:, 0] * COALITIONS[:, 2] * 2 + COALITIONS[:, 1] * 3
    np.testing.assert_allclose(shapley(value[:, None])[0], [1, 3, 1, 0, 0], atol=2e-6)
    assert dtw([1, 2, 3], [1, 2, 3]) == 0


def test_no_gae_leakage():
    adv = advantages(
        tensor([[1], [2], [47]]),
        tensor([[1], [1], [0]]),
        tensor([[1], [2], [120]]),
        1,
        1,
    )
    torch.testing.assert_close(adv, tensor([[2], [0], [0]]))


def test_symbolic_obligations():
    verify()


@pytest.mark.parametrize("domain", ["grid", "city", "storm"])
def test_planner(domain):
    for k in range(15):
        s = scene(13000 + k, domain)
        assert not contacts(s.route[:-1], s.route[1:], s.boxes, 2.15).any()
        if domain == "grid":
            assert np.ptp(s.route[:, 2]) == 0
        np.testing.assert_equal(s.route, scene(13000 + k, domain).route)


def test_paired_intervention():
    m = Instruments.load()
    assert int((m.mask == 0).sum()) == 3
    a, b = [
        Fleet([scene(i, domain) for i in range(500, 508)])
        for domain in ("city", "matched")
    ]
    x, y = [tensor(f.sense(m.encode)) for f in [a, b]]
    assert not torch.equal(x, y)
    assert torch.equal(x * m.mask, y * m.mask)
    for seed in SEEDS:
        pi = Actor.load("xmorl", seed)
        assert torch.equal(pi(x)[0], pi(y)[0])
        assert not torch.equal(
            Actor.load("raw", seed)(x)[0], Actor.load("raw", seed)(y)[0]
        )


def test_guard_against_arbitrary_large_proposals():
    rng = np.random.default_rng(668)
    f = Fleet([scene(i, "grid") for i in range(40)])
    n = 0
    for _ in range(50):
        p = f.p.copy()
        f.sense()
        out = f.advance(rng.normal(size=(40, 4)) * 4, np.ones((40, 5)) * 0.2)
        n += out["shield"].sum()
        assert not sat_contacts(p, f.p, f.box, RADIUS).any()
        assert not unsafe(p, f.p, f.box).any()
    assert n > 0


def test_frozen_actors():
    for kind in VARIANTS:
        for seed in SEEDS:
            pi = Actor.load(kind, seed)
            mu, gate = pi(torch.zeros((2, 3, 5, 8)))
            assert mu.shape == (2, 4) and torch.isfinite(mu).all()
            torch.testing.assert_close(gate.sum(1), torch.ones(2))


def test_intervention_example():
    a = trace(11, 20166)
    b = trace(47, 20166)
    assert a["shield"].sum() == 1 and b["shield"].sum() == 68
    assert (b["vel"][10:] == 0).all()
    assert np.allclose(a["post"][10], 0)
    pi = Actor.load("xmorl", 11)
    m = Instruments.load()
    f = Fleet([scene(20166)])
    for k in range(11):
        x = tensor(f.sense(m.encode))
        if k == 10:
            mu = pi(x * tensor(COALITIONS)[:, None, :, None])[0].detach().tanh().numpy()
            p = f.p.repeat(32, 0)
            q = p + DT * (0.22 * f.v + 0.78 * (f.ref + 2.4 * mu[:, :3] + 0.43 * f.wind))
            assert unsafe(p, q, f.box).all()
        cmd = pi(x)[0].tanh().detach().numpy()
        f.advance(cmd, m.weights(f.obs))
        np.testing.assert_allclose(f.p[0], a["end"][k], atol=1e-4)


def test_every_recorded_step():
    city = pd.read_csv(RESULTS / "city.csv")
    count = 0
    for seed in SEEDS:
        with np.load(RESULTS / f"traces-{seed}.npz") as z:
            df = city[(city.method == "xmorl") & (city.seed == seed)]
            np.testing.assert_array_equal(z["steps"], df.steps)
            data = unpack(z["data"])
            count += len(data["p"])
            for key in ["gate", "weight"]:
                np.testing.assert_allclose(data[key].sum(1), 1, atol=2e-6)
            np.testing.assert_allclose(
                data["end"] - data["p"], data["vel"] * DT, atol=1e-5
            )
            assert np.isfinite(z["data"]).all()
            assert data["shield"].sum() == df.overrides.sum()
    assert count == city[city.method == "xmorl"].steps.sum()


@pytest.mark.parametrize("domain", SUITES)
def test_trial_integrity(domain):
    df = pd.read_csv(RESULTS / f"{domain}.csv")
    assert (df[["success", "collision", "battery", "timeout"]].sum(axis=1) == 1).all()
    assert df.loc[df.method != "open", "collision"].sum() == 0
    assert not df.duplicated(["seed", "scene", "method"]).any()
    assert len(df) == 23 * len(SUITES[domain])
    assert set(df.scene) == set(SUITES[domain])
