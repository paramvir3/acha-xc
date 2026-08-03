"""Does the three-point (ISI) anchor earn its place, with w'_inf corrected?

The coefficient was a factor of two too large until now, and the learned
mixing weight settled at -0.0097 -- the network switching the anchor off, which
is the correct response to a systematically wrong endpoint.  With
w'_inf = (3/4)(4 pi/3)^{1/2} n^{3/2} the prediction is materially different
(Phi_ISI at r_s = 10 moves from 0.847 to 0.645), so the question is open again.

Two conditions, matched seeds, everything else identical:
  learned : isi_mixing trains
  frozen  : isi_mixing held at zero, so the anchor is the uniform-gas value

Reports the paired difference, which on this dataset is the only admissible
statistic: a single run's held-out error ranges from 11 to 217 kcal/mol on
initialisation alone.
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
    if not learned:
        model.isi_mixing.requires_grad_(False)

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
        taes(train).pow(2).mean().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        best = min(best, mae(valid))
    mix = float(torch.sigmoid(model.isi_mixing) * 2 - 1)
    return best, mix


t0 = time.time()
print(f"{'seed':>5} {'learned':>9} {'frozen':>9} {'diff':>8} {'m_isi':>8}", flush=True)
res = {"learned": [], "frozen": [], "mix": []}
for seed in (0, 1, 2):
    a, mix = run(seed, True)
    b, _ = run(seed, False)
    res["learned"].append(a); res["frozen"].append(b); res["mix"].append(mix)
    print(f"{seed:>5} {a:9.2f} {b:9.2f} {a-b:8.2f} {mix:8.4f}   {time.time()-t0:6.0f}s", flush=True)
d = np.array(res["learned"]) - np.array(res["frozen"])
print(f"\n  learned mean {np.mean(res['learned']):6.2f}   frozen mean {np.mean(res['frozen']):6.2f}", flush=True)
print(f"  paired diff  mean {d.mean():+6.2f}  sd {d.std(ddof=1):5.2f}  se {d.std(ddof=1)/np.sqrt(3):5.2f}", flush=True)
print(f"  sign test    {int((d<0).sum())}/3 favour the learned anchor", flush=True)
print(f"  learned m_isi values: {[round(x,4) for x in res['mix']]}", flush=True)
