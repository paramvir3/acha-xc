"""Does attention over the coupling constant beat an MLP with the same output?

The lambda-transformer's coupling tokens are a shared context plus a fixed
embedding per node, so every token is a function of (h, eta) alone and the
attention sees nothing a (Q+1)-output MLP on (h, eta) cannot.  The question is
whether its parametrization trains better.  LambdaCurveMLP keeps everything
else identical -- nodes, softmax-with-leftover increments, zero-initialized
gain, difference against the analytic descent -- so this compares exactly one
thing.

Protocol: that of experiments/ablate_ontop_anchor_ac.py, so the numbers are
comparable -- the CCSD(T)/cc-pVDZ set of experiments/build_mini_tae.py, seven
reactions training, H2O, N2 and C2H2 held out, three paired seeds.  With the
same seed every module built before the lambda head is initialized identically
in both arms, so the pairing is genuine.

Two held-out metrics are reported.  "best" is the minimum over epochs, as in
the earlier ablations; it selects on the held-out set and is optimistic.
"final" is the last epoch, which is not.

Usage:  PYTHONPATH=src python experiments/ablate_lambda_head.py DATASET [EPOCHS] [DEVICE]
"""
import sys, time, numpy as np, torch
sys.path.insert(0, "src")
from attn_dft import SemilocalACFunctional
from attn_dft.training import molecule_total_energy

torch.set_default_dtype(torch.float64)
H2KCAL = 627.5094740631
ds = torch.load(sys.argv[1], weights_only=False)
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
DEVICE = torch.device(sys.argv[3] if len(sys.argv) > 3 else "cpu")
mols, rxns = ds["molecules"], ds["reactions"]
HOLD = {"H2O", "N2", "C2H2"}
train = [r for r in rxns if r["label"] not in HOLD]
valid = [r for r in rxns if r["label"] in HOLD]


def run(seed: int, head: str):
    torch.manual_seed(seed)
    model = SemilocalACFunctional(
        hidden_dim=64, num_layers=2, nonlocal_mode="local",
        use_dispersion=False, lambda_nodes=8, lambda_head=head,
    ).double().to(DEVICE)
    head_parameters = sum(p.numel() for p in model.lambda_curve.parameters())

    def taes(rs):
        cache, out = {}, []
        for r in rs:
            pred = 0.0
            for k, c in r["stoich"].items():
                if k not in cache:
                    cache[k] = molecule_total_energy(model, mols[k])
                pred = pred + c * cache[k]
            out.append((pred - float(r["reference_energy"])) * H2KCAL)
        return torch.stack(out)

    def mae(rs):
        with torch.no_grad():
            return float(taes(rs).abs().mean())

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best = float("inf")
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = taes(train).pow(2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        best = min(best, mae(valid))
    return best, mae(valid), mae(train), head_parameters


t0 = time.time()
print(f"{'seed':>4} {'arm':>12} {'best held-out':>14} {'final held-out':>15} "
      f"{'final train':>12} {'head params':>12} {'elapsed':>8}", flush=True)
rows = {"transformer": [], "mlp": []}
for seed in (0, 1, 2):
    for head in ("transformer", "mlp"):
        best, final, fit, count = run(seed, head)
        rows[head].append((best, final, fit))
        print(f"{seed:>4} {head:>12} {best:14.2f} {final:15.2f} {fit:12.2f} {count:12d} "
              f"{time.time() - t0:7.0f}s", flush=True)

print()
for index, metric in ((0, "best held-out"), (1, "final held-out"), (2, "final train")):
    t = np.array([row[index] for row in rows["transformer"]])
    m = np.array([row[index] for row in rows["mlp"]])
    d = t - m
    sem = d.std(ddof=1) / np.sqrt(len(d))
    print(f"{metric:15s} transformer {t.mean():7.2f} ± {t.std(ddof=1):6.2f}   "
          f"mlp {m.mean():7.2f} ± {m.std(ddof=1):6.2f}   "
          f"paired diff {d.mean():+7.2f} ± {sem:5.2f} (sem)   "
          f"t = {d.mean() / sem if sem > 0 else float('nan'):+.2f}   "
          f"transformer better in {int((d < 0).sum())}/3", flush=True)
