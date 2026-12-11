"""
Batch Normalization from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Batch Normalization from Scratch in PyTorch (Ioffe and Szegedy, 2015).

Story: show that a normalization computed outside the gradient step lets a bias drift
while the loss stays fixed; build the Batch Normalizing Transform and its chain-rule
backward pass and check them against PyTorch; make the layer, estimate population
statistics, reduce the frozen layer to a scale and a shift, and measure scale invariance; then rerun the
paper's MNIST experiment (three sigmoid layers of 100 units, mini-batches of 60) with
and without batch normalization, and the learning-rate study at 1, 5 and 30 times.
Takes about a minute on a CPU.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def main():
    # ---- 1. Why the normalization must be inside the gradient step ----
    u = torch.tensor([0.0, 1.0, 2.0, 5.0])
    t = torch.tensor([1.0, 1.0, 1.0, 1.0])
    b_out, l_out = bias_drift(u, t, steps=100, lr=0.1, inside=False)
    b_in, l_in = bias_drift(u, t, steps=100, lr=0.1, inside=True)
    print("[1] mean subtraction outside the gradient: b after 1, 10, 100 steps = "
          + ", ".join(f"{b_out[k]:.1f}" for k in (0, 9, 99)) + f"; loss stays {l_out[0]:.3f} -> {l_out[-1]:.3f}")
    print(f"    inside the gradient: b after 100 steps = {b_in[-1]:.1e}, loss {l_in[-1]:.3f}")

    # ---- 2. The transform and its backward pass ----
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(32, 6, generator=g, dtype=torch.float64) * 4 + 3).requires_grad_()
    gamma = (torch.rand(6, generator=g, dtype=torch.float64) + 0.5).requires_grad_()
    beta = torch.randn(6, generator=g, dtype=torch.float64).requires_grad_()
    y, (xhat, _, _) = batch_norm_forward(x, gamma, beta)
    ref = F.batch_norm(x, None, None, gamma, beta, training=True, eps=1e-5)
    print(f"\n[2] transform vs F.batch_norm: max |difference| {(y - ref).abs().max().item():.1e}; "
          f"xhat mean {xhat.mean().item():+.1e}, mean square {(xhat ** 2).mean().item():.4f}")
    print(f"    hand-written backward passes gradcheck: {torch.autograd.gradcheck(BatchNormFn.apply, (x, gamma, beta, 1e-5))}")

    # ---- 3. Inference: population statistics and the frozen transform ----
    torch.manual_seed(0)
    lin, bn = nn.Linear(8, 4, bias=False), BatchNorm(4)
    net = nn.Sequential(lin, bn)
    batches = [torch.randn(60, 8, generator=g) * 2 + 1 for _ in range(50)]
    for xb in batches:
        net(xb)
    moving = bn.running_var.clone()
    population_statistics(net, batches)
    scale, shift = inference_transform(bn)
    xt = torch.randn(5, 8, generator=g)
    with torch.no_grad():
        alone = net(xt[:1])
        together = net(xt)[:1]
        frozen_err = (apply_inference(lin(xt), scale, shift) - net(xt)).abs().max().item()
    print(f"\n[3] running variance, moving average vs population estimate: {moving.mean().item():.3f} vs {bn.running_var.mean().item():.3f}")
    print(f"    inference output is per example: {torch.allclose(alone, together)}; scale * x + shift vs the layer in eval mode: max |difference| {frozen_err:.1e}")

    # ---- 4. Scale invariance ----
    u = torch.randn(60, 20, generator=g, dtype=torch.float64)
    W = torch.randn(10, 20, generator=g, dtype=torch.float64)
    r = torch.randn(60, 10, generator=g, dtype=torch.float64)
    print("\n[4] BN(aWu) vs BN(Wu): (output difference, input-gradient ratio, weight-gradient ratio)")
    for a in (0.5, 5.0, 30.0):
        d, gi, gw = scale_invariance(u, W, a, r)
        print(f"    a = {a:>4}: {d:.1e}, {gi:.3f}, {gw:.4f}  (1/a = {1 / a:.4f})")

    # ---- 5. The paper's MNIST experiment ----
    data = load_mnist()
    print(f"\n[5] MNIST, binary images: {len(data['x_train'])} train, {len(data['x_test'])} test; "
          "3 sigmoid layers of 100 units, mini-batches of 60, SGD at lr 0.1")
    res = compare_bn(data, steps=3000, lr=0.1, eval_every=500, target=0.8)
    print("    step      " + "".join(f"{s:>7}" for s in res["bn"]["history"]["step"]))
    for name in ("baseline", "bn"):
        h = res[name]["history"]
        print(f"    {name:9s} " + "".join(f"{a:7.3f}" for a in h["acc"]))
    for name in ("baseline", "bn"):
        h = res[name]["history"]
        print(f"    {name:9s} sigmoid input (15th, 50th, 85th percentile): "
              + "  ".join("[" + ", ".join(f"{v:+.2f}" for v in p) + "]" for p in h["pct"][::2]))
    sb, sn = res["baseline"]["steps_to_target"], res["bn"]["steps_to_target"]
    print(f"    steps to 80% test accuracy: baseline {sb}, bn {sn}; distribution shift per checkpoint: "
          f"baseline {res['baseline']['shift']:.3f}, bn {res['bn']['shift']:.3f}")

    # ---- 6. Higher learning rates ----
    study = learning_rate_study(data, base_lr=0.1, factors=(1, 5, 30), steps=1000)
    print("\n[6] ReLU network, 1000 steps, test accuracy at 1x, 5x and 30x the base rate of 0.1:")
    for name in ("baseline", "bn"):
        cells = [f"x{f}: " + ("diverged" if v["diverged"] else f"{v['acc']:.3f}") for f, v in study[name].items()]
        print(f"    {name:9s} " + "   ".join(cells))


if __name__ == "__main__":
    main()

