"""Extended process model: conceptual interference (lam_c) + efficiency (delta) +
difficulty-dependent urgency (kap_h): for anxious students the decision bound collapses
faster on items that feel hard, tau_i = tau0 * exp(-kap_h * A * softplus(h_i))."""
import numpy as np
from anx_urgency import pv_like, signatures

def generate(lam_c=0.0, delta=0.0, kap_h=0.0, N=10000, I=120, rho=-0.24, seed=0, dt=0.25, tmax=150.0,
             a=1.5, tau0=40.0, vscale=0.12, step_s=8.0):
    r = np.random.default_rng(seed)
    th = r.normal(0, 1, N); anx = rho * th + np.sqrt(1 - rho**2) * r.normal(0, 1, N)
    k = r.integers(1, 7, I); h = r.normal(0.0, 1.0, I)
    Y = np.zeros((N, I)); T = np.zeros((N, I)); nT = int(tmax / dt)
    for i in range(I):
        sp = np.log1p(np.exp(h[i]))
        v = vscale * (th - h[i] - lam_c * anx * sp)
        tau = tau0 * np.exp(-kap_h * anx * sp)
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
    return th, anx, Y, T, r

def simulate(**kw):
    th, anx, Y, T, r = generate(**kw)
    return signatures(Y, T, anx, pv_like(Y, anx, r))
