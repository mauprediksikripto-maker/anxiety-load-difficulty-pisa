import numpy as np, pandas as pd, statsmodels.api as sm
sig = lambda x: 1 / (1 + np.exp(-x))

def generate(kappa=0.0, delta=0.0, N=10000, I=60, rho=-0.24, seed=0, dt=0.25, tmax=150.0,
             a=1.5, tau0=40.0, vscale=0.12, step_s=8.0, lam_c=0.0):
    """Simulate students x items.
    Accuracy: diffusion toward the correct solution with drift vscale*(theta - h) and a collapsing bound
    a*exp(-t/tau); anxiety shortens tau (urgency): tau = tau0*exp(-kappa*A).
    Time: decision time + k routine steps of step_s seconds, each lengthened by (1 + delta*A) (efficiency cost)."""
    r = np.random.default_rng(seed)
    th = r.normal(0, 1, N); anx = rho * th + np.sqrt(1 - rho**2) * r.normal(0, 1, N)
    k = r.integers(1, 7, I); h = r.normal(0.0, 1.0, I)
    tau = tau0 * np.exp(-kappa * anx)
    Y = np.zeros((N, I)); T = np.zeros((N, I)); nT = int(tmax / dt)
    for i in range(I):
        # conceptual interference: anxiety lowers the drift in proportion to the item's conceptual demand
        v = vscale * (th - h[i] - lam_c * anx * np.log1p(np.exp(h[i])))
        x = np.zeros(N); done = np.zeros(N, bool); rt = np.full(N, tmax); cor = np.zeros(N, bool)
        for s in range(1, nT + 1):
            t = s * dt; act = ~done
            x[act] += v[act] * dt + np.sqrt(dt) * 0.5 * r.normal(0, 1, act.sum())
            b = a * np.exp(-t / tau)
            up = act & (x >= b); lo = act & (x <= -b)
            cor[up] = True; rt[up | lo] = t; done |= up | lo
            if done.all(): break
        cor[~done] = x[~done] > 0
        Y[:, i] = cor
        T[:, i] = (rt + k[i] * step_s * np.clip(1 + delta * anx, 0.3, None)) * np.exp(r.normal(0, 0.25, N))
    return th, anx, Y, T, k, h, r

def pv_like(Y, anx, r, rel=0.85):
    I = Y.shape[1]; tot = Y.sum(1); xx = np.log((tot + .5) / (I - tot + .5)); xx = (xx - xx.mean()) / xx.std()
    bb = np.polyfit(anx, xx, 1); mu0 = np.polyval(bb, anx); v0 = np.var(xx - mu0); ve = v0 * (1 - rel) / rel
    pvd = (mu0 / v0 + xx / ve) / (1 / v0 + 1 / ve) + np.sqrt(1 / (1 / v0 + 1 / ve)) * r.normal(0, 1, len(anx))
    return (pvd - pvd.mean()) / pvd.std()

def signatures(Y, T, anx, pvd):
    X = sm.add_constant(np.column_stack([pvd, anx])); rows = []
    for i in range(Y.shape[1]):
        pm = Y[:, i].mean()
        if not (0.03 < pm < 0.97): continue
        f = sm.Logit(Y[:, i], X).fit(disp=0); g = sm.OLS(np.log(T[:, i]), X).fit()
        rows.append(dict(diff=-np.log(pm / (1 - pm)), dem=np.median(np.log(T[:, i])), a=f.params[1], b=f.params[2], se=f.bse[2],
                         a_rt=g.params[1], b_rt=g.params[2], se_rt=g.bse[2]))
    t = pd.DataFrame(rows); out = {}
    for lab, y, se, dem, disc in [("acc_time", "b", "se", "dem", "a"), ("acc_diff", "b", "se", "diff", "a"),
                                  ("rt_time", "b_rt", "se_rt", "dem", "a_rt"), ("rt_diff", "b_rt", "se_rt", "diff", "a_rt")]:
        Z = np.column_stack([(t[dem] - t[dem].mean()) / t[dem].std(), (t[disc] - t[disc].mean()) / t[disc].std()])
        out[lab] = np.asarray(sm.WLS(t[y].values, sm.add_constant(Z), weights=1 / t[se].values**2).fit().params)[1]
    out['mean_anx_acc'] = np.average(t.b, weights=1 / t.se**2); out['mean_anx_rt'] = np.average(t.b_rt, weights=1 / t.se_rt**2)
    out['corr_time_diff'] = t.dem.corr(t['diff'])
    return out

def simulate(**kw):
    th, anx, Y, T, k, h, r = generate(**kw)
    return signatures(Y, T, anx, pv_like(Y, anx, r))
