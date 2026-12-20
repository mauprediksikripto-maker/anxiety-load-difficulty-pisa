"""Draw Figures 1-6 of the manuscript from the result tables (plain matplotlib).
Run:  python code/make_figures.py
"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
R = str(_ROOT / "results" / "tables") + "/"
OUT = str(_ROOT / "results" / "figures") + "/"; os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREY, DARK = "#1f5fa8", "#a84400", "#9a9a9a", "#222222"
GREYTXT = "#646464"  # text grey with >=4.5:1 contrast on white

def re_meta(b, se):
    w = 1 / se**2; fe = (w * b).sum() / w.sum(); Q = (w * (b - fe)**2).sum(); k = len(b)
    t2 = max(0, (Q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (se**2 + t2); m = (wr * b).sum() / wr.sum(); s = 1 / np.sqrt(wr.sum())
    return m, m - 1.96 * s, m + 1.96 * s

def save(fig, name):
    fig.savefig(OUT + name + ".pdf"); fig.savefig(OUT + name + ".png", dpi=400)

# ---------------- Figure 1: process model schematic ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
    def box(x, y, w, h, t, fc="#eef3fa"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=DARK, lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
    def arrow(x0, y0, x1, y1, c=DARK):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.8, color=c))
    box(0.1, 1.6, 1.5, 1.0, "Item\n(difficulty h,\nk routine steps)")
    box(2.3, 1.6, 2.4, 1.0, "Strategy search\nevidence drift ∝ (θ − h)\nbound collapses over time")
    box(5.4, 1.6, 2.2, 1.0, "Routine execution\nk steps, each\nP = σ(θ − d)")
    box(8.3, 1.6, 1.6, 1.0, "Response\naccuracy, time")
    arrow(1.6, 2.1, 2.3, 2.1); arrow(4.7, 2.1, 5.4, 2.1); arrow(7.6, 2.1, 8.3, 2.1)
    mech = [(3.5, 3.55, "Conceptual interference\n(drift lowered ∝ demand)"), (3.5, 0.45, "Persistence / urgency\n(earlier stop)"),
            (6.5, 3.55, "Capacity / interruption\n(step success lowered)"), (6.5, 0.45, "Efficiency\n(each step slower)")]
    for x, y, t in mech:
        ax.text(x, y, t, ha="center", va="center", fontsize=7, color=ORANGE)
        arrow(x, y - 0.35 if y > 2 else y + 0.35, x, 2.6 if y > 2 else 1.6, c=ORANGE)
    fig.tight_layout(); save(fig, "Figure_1"); return fig

# ---------------- Figure 2: simulated signatures ----------------
def fig2():
    rows = [("Deficit (no causal effect)", -0.004, 0.000), ("Capacity reduction", -0.007, np.nan), ("Interruption (ε = .005)", 0.025, np.nan),
            ("Efficiency (δ = .02)", 0.004, 0.0018), ("Persistence (γ = .25)", 0.082, np.nan), ("Decision urgency (κ = .25)", 0.028, 0.0041),
            ("Conceptual interference (fitted)", -0.0153, 0.0024)]
    obs = dict(acc=(-0.0145, -0.0175, -0.0115), rt=(0.0021, 0.0015, 0.0027))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
    y = np.arange(len(rows))[::-1]
    for ax, key, idx, lab in [(axs[0], "acc", 1, "Accuracy × difficulty signature (logits)"), (axs[1], "rt", 2, "Time × item length signature (log-seconds)")]:
        m, lo, hi = obs[key]; ax.axvspan(lo, hi, color=BLUE, alpha=0.15, lw=0); ax.axvline(m, color=BLUE, lw=1)
        ax.axvline(0, color=GREY, lw=0.6, ls=":")
        for yi, r in zip(y, rows):
            v = r[idx]
            if np.isnan(v): ax.text(0, yi, "n.d.", ha="center", va="center", fontsize=7, color=GREYTXT)
            else:
                col = ORANGE if "fitted" in r[0] else DARK
                ax.plot(v, yi, "o", color=col, ms=5)
        ax.set_xlabel(lab)
    axs[0].set_yticks(y); axs[0].set_yticklabels([r[0] for r in rows])
    axs[0].text(-0.0145, len(rows) - 0.45, "PISA 2022", color=BLUE, fontsize=7, ha="center", va="bottom")
    for ax in axs: ax.margins(x=0.08, y=0.06)
    save(fig, "Figure_2"); return fig

# ---------------- Figure 3: caterpillars per system, 2022 ----------------
def fig3():
    C = pd.read_csv(R + "pisa2022_by_country_rubin10PV_multi.csv")
    spec = [("acc_TT", "Accuracy × item length (logits)"), ("rt_TT", "Time × item length (log-seconds)"),
            ("acc_diff", "Accuracy × difficulty (logits)"), ("rt_diff", "Time × difficulty (log-seconds)")]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0), gridspec_kw=dict(hspace=0.45, wspace=0.45))
    for ax, (t, lab), L in zip(axs.ravel(), spec, "abcd"):
        g = C[C.test == t].sort_values("b").reset_index(drop=True); x = np.arange(len(g))
        sig = (g.b - 1.96 * g.se > 0) | (g.b + 1.96 * g.se < 0)
        ax.vlines(x, g.b - 1.96 * g.se, g.b + 1.96 * g.se, color=np.where(sig, DARK, GREY), lw=0.6)
        ax.plot(x, g.b, "o", ms=2.2, color=DARK)
        m, lo, hi = re_meta(g.b.values, g.se.values)
        ax.axhspan(lo, hi, color=BLUE, alpha=0.2, lw=0); ax.axhline(m, color=BLUE, lw=1); ax.axhline(0, color=GREY, lw=0.6, ls=":")
        ax.set_xticks([]); ax.set_xlabel("72 education systems, ranked", labelpad=6); ax.set_ylabel(lab)
        ax.text(0.02, 0.97, f"RE = {m:+.4f} [{lo:+.4f}, {hi:+.4f}]", transform=ax.transAxes, va="top", fontsize=7, color=BLUE)
        ax.margins(x=0.02, y=0.06); ax.text(-0.16, 1.04, L, transform=ax.transAxes, fontweight="bold", fontsize=10)
    save(fig, "Figure_3"); return fig

# ---------------- Figure 4: item-level slopes (pooled, PV1) ----------------
def fig4():
    I = pd.read_csv(R + "pisa2022_item_anxiety_slopes_PV1.csv"); P = pd.read_csv(R + "pisa2022_item_demand_proxies.csv")
    d = P.merge(I[["item", "b_anx", "se_anx", "a"]], on="item")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, col, lab in [(axs[0], "diff", "Item difficulty (−logit p)"), (axs[1], "med_logTT", "Item length (median log seconds)")]:
        w = 1 / d.se_anx**2
        ax.scatter(d[col], d.b_anx, s=6 + 30 * w / w.max(), color=DARK, alpha=0.55, lw=0)
        X = np.column_stack([np.ones(len(d)), d[col]]); beta = np.linalg.lstsq(X * np.sqrt(w.values)[:, None], d.b_anx * np.sqrt(w.values), rcond=None)[0]
        xx = np.linspace(d[col].min(), d[col].max(), 50); ax.plot(xx, beta[0] + beta[1] * xx, color=BLUE, lw=1.2)
        ax.axhline(0, color=GREY, lw=0.6, ls=":"); ax.set_xlabel(lab); ax.margins(0.04)
    axs[0].set_ylabel("Anxiety slope on accuracy\n(logits per SD, ability held constant)")
    axs[0].text(-0.2, 1.04, "a", transform=axs[0].transAxes, fontweight="bold", fontsize=10); axs[1].text(-0.05, 1.04, "b", transform=axs[1].transAxes, fontweight="bold", fontsize=10)
    save(fig, "Figure_4"); return fig

# ---------------- Figure 5: replication 2012 ----------------
NAME2ISO = {"Albania":"ALB","Argentina":"ARG","Australia":"AUS","Austria":"AUT","Belgium":"BEL","Brazil":"BRA","Bulgaria":"BGR","Canada":"CAN","Chile":"CHL","Chinese Taipei":"TAP","Colombia":"COL","Costa Rica":"CRI","Croatia":"HRV","Czech Republic":"CZE","Denmark":"DNK","Estonia":"EST","Finland":"FIN","France":"FRA","Germany":"DEU","Greece":"GRC","Hong Kong-China":"HKG","Hungary":"HUN","Iceland":"ISL","Indonesia":"IDN","Ireland":"IRL","Israel":"ISR","Italy":"ITA","Japan":"JPN","Jordan":"JOR","Kazakhstan":"KAZ","Korea":"KOR","Latvia":"LVA","Lithuania":"LTU","Macao-China":"MAC","Malaysia":"MYS","Mexico":"MEX","Montenegro":"MNE","Netherlands":"NLD","New Zealand":"NZL","Norway":"NOR","Peru":"PER","Poland":"POL","Portugal":"PRT","Qatar":"QAT","Romania":"ROU","Serbia":"SRB","Singapore":"SGP","Slovak Republic":"SVK","Slovenia":"SVN","Spain":"ESP","Sweden":"SWE","Switzerland":"CHE","Thailand":"THA","Turkey":"TUR","United Arab Emirates":"ARE","United Kingdom":"GBR","United States of America":"USA","Uruguay":"URY","Vietnam":"VNM"}
def fig5():
    C12 = pd.read_csv(R + "pisa2012_replication_by_country_rubin5PV.csv")
    C22 = pd.read_csv(R + "pisa2022_by_country_rubin10PV_multi.csv"); C22 = C22[C22.test == "acc_diff"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.35))
    g = C12.sort_values("b").reset_index(drop=True); x = np.arange(len(g)); ax = axs[0]
    sig = (g.b - 1.96 * g.se > 0) | (g.b + 1.96 * g.se < 0)
    ax.vlines(x, g.b - 1.96 * g.se, g.b + 1.96 * g.se, color=np.where(sig, DARK, GREY), lw=0.6); ax.plot(x, g.b, "o", ms=2.2, color=DARK)
    m, lo, hi = re_meta(g.b.values, g.se.values)
    ax.axhspan(lo, hi, color=BLUE, alpha=0.2, lw=0); ax.axhline(m, color=BLUE, lw=1); ax.axhline(0, color=GREY, lw=0.6, ls=":")
    ax.axhline(-0.014, color=ORANGE, lw=0.8, ls="--"); ax.text(0.02, 0.88, "– – prediction fixed in advance", transform=ax.transAxes, color=ORANGE, fontsize=7, va="top")
    ax.set_xticks([]); ax.set_xlabel("64 education systems, ranked (PISA 2012)", labelpad=6); ax.set_ylabel("Accuracy × difficulty (logits)")
    ax.text(0.02, 0.97, f"RE = {m:+.4f} [{lo:+.4f}, {hi:+.4f}]", transform=ax.transAxes, va="top", fontsize=7, color=BLUE); ax.margins(x=0.02, y=0.06)
    C12["CNT3"] = C12.CNT.map(NAME2ISO); M = C12.merge(C22, left_on="CNT3", right_on="CNT", suffixes=("_12", "_22"))
    ax = axs[1]; ax.errorbar(M.b_22, M.b_12, xerr=1.96 * M.se_22, yerr=1.96 * M.se_12, fmt="o", ms=3, color=DARK, ecolor=GREY, elinewidth=0.5, capsize=0)
    lim = [min((M.b_22 - 1.96 * M.se_22).min(), (M.b_12 - 1.96 * M.se_12).min()) - 0.005, max((M.b_22 + 1.96 * M.se_22).max(), (M.b_12 + 1.96 * M.se_12).max()) + 0.005]
    ax.plot(lim, lim, color=GREY, lw=0.6, ls=":"); ax.axhline(0, color=GREY, lw=0.4); ax.axvline(0, color=GREY, lw=0.4)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("PISA 2022 estimate (logits)"); ax.set_ylabel("PISA 2012 estimate (logits)")
    neg = ((M.b_22 < 0) & (M.b_12 < 0)).mean()
    ax.xaxis.set_major_locator(plt.MaxNLocator(4)); ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    for a_, L in zip(axs, "ab"): a_.text(-0.2, 1.04, L, transform=a_.transAxes, fontweight="bold", fontsize=10)
    save(fig, "Figure_5"); return fig, len(M), neg

# ---------------- Figure 6: fitted model and recovery ----------------
def fig6():
    F = pd.read_csv(R + "model_conceptual_fit_PISA2022.csv").iloc[0]; Rr = pd.read_csv(R + "model_conceptual_parameter_recovery.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.4, width_ratios=[1.3, 1]))
    ax = axs[0]; names = [("acc_time", "Accuracy ×\nitem length", 0.00103), ("acc_diff", "Accuracy ×\ndifficulty", 0.00153), ("rt_time", "Time ×\nitem length", 0.00031), ("rt_diff", "Time ×\ndifficulty\n(held out)", 0.00037)]
    x = np.arange(4)
    ob = [F["obs_" + n] for n, _, _ in names]; pr = [F["pred_" + n] for n, _, _ in names]; se = [s for _, _, s in names]
    ax.errorbar(x - 0.12, ob, yerr=1.96 * np.array(se), fmt="o", color=BLUE, ms=4, capsize=2, lw=0.8, label="Observed (PISA 2022)")
    ax.plot(x + 0.12, pr, "D", color=ORANGE, ms=4, label="Fitted model")
    ax.axhline(0, color=GREY, lw=0.6, ls=":"); ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in names]); ax.set_ylabel("Signature coefficient")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2); ax.margins(x=0.08, y=0.08)
    ax = axs[1]; rng = np.random.default_rng(1)
    for col, lab, c, mk in [("lam", "λc (conceptual)", ORANGE, "^"), ("delta", "δ (efficiency)", BLUE, "o")]:
        tv = Rr["true_" + col] if col == "lam" else Rr.true_delta; rv = Rr["rec_" + col] if col == "lam" else Rr.rec_delta
        ax.plot(tv + rng.uniform(-0.002, 0.002, len(tv)), rv + rng.uniform(-0.002, 0.002, len(rv)), mk, ms=4, alpha=0.7, color=c, label=lab)
    ax.plot([0, 0.045], [0, 0.045], color=GREY, lw=0.6, ls=":"); ax.set_xlabel("True value"); ax.set_ylabel("Recovered value")
    ax.legend(frameon=False, fontsize=7, loc="upper left"); ax.set_xlim(-0.005, 0.048); ax.set_ylim(-0.005, 0.048)
    for a_, L in zip(axs, "ab"): a_.text(-0.22, 1.04, L, transform=a_.transAxes, fontweight="bold", fontsize=10)
    save(fig, "Figure_6"); return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
    for fn in (fig1, fig2, fig3, fig4, fig6, fig5):
        out = fn(); plt.close(out[0] if isinstance(out, tuple) else out)
    # file names follow the manuscript order: model fit = Figure 5, PISA 2012 replication = Figure 6
    for ext in ("pdf", "png"):
        os.replace(OUT + f"Figure_5.{ext}", OUT + f"tmp.{ext}"); os.replace(OUT + f"Figure_6.{ext}", OUT + f"Figure_5.{ext}"); os.replace(OUT + f"tmp.{ext}", OUT + f"Figure_6.{ext}")
    print("figures written to", OUT)
