"""Independent plant stress test. MuJoCo integrates rigid bodies at 100 Hz.
Each body belongs to a different map. Collision queries run externally, at
every integration step. Policy, route and wind observations stay at 2 Hz.
"""

import mujoco as mj
import numpy as np
import torch

from .evaluate import save_csv
from .learn import RESULTS, SEEDS, Actor, Instruments, tensor
from .world import CAPACITY, DT, HORIZON, Fleet, norm, scene, unit, unsafe


def create(n):
    body = '<body><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="0.014 0.014 0.023"/></body>'
    model = mj.MjModel.from_xml_string(
        '<mujoco><option timestep=".01" integrator="implicitfast"/><worldbody>'
        + body * n
        + "</worldbody></mujoco>"
    )
    return model, mj.MjData(model)


# Inverse mixer for an X quadrotor. Levers in m, reaction coefficient in m.
MIX = np.array(
    [
        [1.0, 1.0, 1.0, 1.0],
        [0.16, 0.16, -0.16, -0.16],
        [-0.16, 0.16, 0.16, -0.16],
        [0.016, -0.016, 0.016, -0.016],
    ]
)
INV = np.linalg.inv(MIX)


def integrate(sc, seed):
    pi = Actor.load("xmorl", seed) if seed else None
    sensors = Instruments.load()
    f = Fleet(sc, shield=False)
    m, d = create(f.n)
    pos = d.qpos.reshape(-1, 7)
    vel = d.qvel.reshape(-1, 6)
    pos[:, :3] = f.p
    mj.mj_forward(m, d)
    rotor = np.full((f.n, 4), 9.81 / 4)
    tally = np.zeros((f.n, 6))
    while not f.done.all():
        x = f.sense(sensors.encode)
        with torch.no_grad():
            act = pi(tensor(x))[0].tanh().numpy() if pi else np.zeros((f.n, 4))
        cmd = f.ref + 2.4 * act[:, :3]
        rate = np.clip(1.6 * f.turn + 0.7 * act[:, 3], -2, 2)
        active = ~f.done
        hit = np.zeros(f.n, bool)
        for _ in range(round(DT / m.opt.timestep)):
            # z-axis tilt target and body-rate torque, then allocation and motor lag.
            rot = d.xmat[1:].reshape(-1, 3, 3)
            drag = 0.8 * (f.wind - vel[:, :3])
            desired = np.clip(4.5 * (cmd - vel[:, :3]), -8, 8) + [0, 0, 9.81]
            desired[:, 2] = np.maximum(desired[:, 2], 4.0)
            zbody = rot[:, :, 2]
            err = np.cross(zbody, unit(desired))
            err_body = np.einsum("nij,ni->nj", rot, err)
            torque = 5.4 * err_body - 0.5 * vel[:, 3:]
            torque[:, 2] = 0.14 * (rate - vel[:, 5])
            target = np.column_stack([np.sum(desired * zbody, 1), torque]) @ INV.T
            rotor += 0.4 * (np.clip(target, 0.05, 6) - rotor)
            wrench = rotor @ MIX.T
            d.xfrc_applied[1:, :3] = zbody * wrench[:, :1] + drag
            d.xfrc_applied[1:, 3:] = np.einsum("nij,nj->ni", rot, wrench[:, 1:])
            prev = pos[:, :3].copy()
            mj.mj_step(m, d)
            hit |= unsafe(prev, pos[:, :3], f.box)
            tally[:, 4] += norm(pos[:, :3] - prev) * active
            tally[:, 5] += 0.01 * np.sum(rotor**1.5, 1) * active
        f.acc = (vel[:, :3] - f.v) / DT
        f.v = vel[:, :3].copy()
        f.p = pos[:, :3].copy()
        f.yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
        f.energy += (
            DT
            * (
                0.59
                + 0.029 * norm(cmd) ** 2
                + 0.012 * norm(f.acc) ** 2
                + 0.1 * np.maximum(cmd[:, 2], 0)
            )
            * active
        )
        f.step += 1
        flat = f.energy > CAPACITY
        win = (norm(f.goal - f.p) < 1.65) & ~(hit | flat)
        tally[:, :4] += (
            np.column_stack([active, win, hit, flat & ~hit]) * active[:, None]
        )
        f.done |= hit | win | flat | (f.step >= HORIZON)
    assert np.isfinite(tally).all()
    return [
        {
            "scene": s.seed,
            "seed": seed,
            "steps": int(t),
            "success": int(w),
            "collision": int(h),
            "battery": int(b),
            "timeout": int(1 - w - h - b),
            "length_m": length,
            "rotor_load": load,
            "energy": f.energy[i],
        }
        for i, (s, (t, w, h, b, length, load)) in enumerate(zip(sc, tally))
    ]


if __name__ == "__main__":
    sc = [scene(i, "city") for i in range(40000, 40100)]
    out = []
    for seed in [0, *SEEDS]:
        data = integrate(sc, seed)
        print(
            seed,
            sum(r["success"] for r in data),
            sum(r["collision"] for r in data),
            flush=True,
        )
        out += data
    save_csv(RESULTS / "physics.csv", out)
