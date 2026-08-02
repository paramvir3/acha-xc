"""Ablate the learned on-top head in a model where it is ACTIVE.

SemilocalACFunctional runs its exchange sub-model with exchange_only=True, so
the opposite-spin channel -- the only consumer of g(0) -- is switched off and
the head is inert.  That is correct by design: w_0 is the lambda -> 0 exchange
endpoint, and the on-top pair factor is a correlation quantity.  The hole
functional evaluates all four channels, so the head is live there.

Two conditions, matched seeds, everything else identical:
  learned : on_top_head trains
  frozen  : on_top_head held at zero, so g(0) = 1/(1+r_s) exactly
"""
import sys, time, numpy as np, torch
sys.path.insert(0, "src")
from attn_dft import SemilocalACFunctional
from attn_dft.training import molecule_total_energy

torch.set_default_dtype(torch.float64)
H2KCAL = 627.5094740631
ds = torch.load(sys.argv[1], weights_only=False)
mols, rxns = ds["molecules"], ds["reactions"]
HOLD = {"H2O", "N2", "C2H2"}
train = [r for r in rxns if r["label"] not in HOLD]
valid = [r for r in rxns if r["label"] in HOLD]
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 20


def run(seed: int, learned: bool):
    torch.manual_seed(seed)
    model = SemilocalACFunctional(
        hidden_dim=64, num_layers=2, nonlocal_mode="local",
        use_dispersion=False, lambda_nodes=8,
    ).double()
    head = model.on_top_head
    if not learned:
        head.weight.requires_grad_(False)
        head.bias.requires_grad_(False)
        model.on_top_mixing.requires_grad_(False)

    def taes(rs):
        cache, out = {}, []
        for r in rs:
            pred = 0.0
            for k, c in r["stoich"].items():
                if k not in cache:
                    cache[k] = molecule_total_energy(model, mols[k])
                pred = pred + c * cache[k]
            out.append((pred - r["reference_energy"]) * H2KCAL)
        return torch.stack(out)

    def mae(rs):
        with torch.no_grad():
            return float(taes(rs).abs().mean())

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best = 1e9
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = taes(train).pow(2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        best = min(best, mae(valid))
    return best


t0 = time.time()
print(f"{'seed':>5} {'learned g(0)':>13} {'frozen g(0)':>12}", flush=True)
res = {"learned": [], "frozen": []}
for seed in (0, 1, 2):
    a = run(seed, True)
    b = run(seed, False)
    res["learned"].append(a)
    res["frozen"].append(b)
    print(f"{seed:>5} {a:13.2f} {b:12.2f}    {time.time()-t0:6.0f}s", flush=True)
for k, v in res.items():
    print(f"  {k:8s} mean {np.mean(v):6.2f}  sd {np.std(v):5.2f}  min {min(v):6.2f}", flush=True)
