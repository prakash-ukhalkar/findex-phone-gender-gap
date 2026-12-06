"""
Publication figures, built only from saved result files.

    python -m src.figures                 # from results/
    python -m src.figures results/quick_run

Palette: validated categorical slots (blue, orange, aqua, yellow) for the four
regimes; regimes are always labelled directly (axis labels), never by colour alone.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
REGIME_ORDER = ["Digitally mature / bank-led", "Emerging / transitional", "Mobile-money led", "Low inclusion", "High income"]
REGIME_COL = dict(zip(REGIME_ORDER, ["#257de0", "#00b894", "#f47230", "#f2a600", "#8c8c8c"]))
REGIME_LABEL = {"Digitally mature / bank-led": "Digitally mature /\nbank-led", "Emerging / transitional": "Emerging /\ntransitional",
                "Mobile-money led": "Mobile-money led", "Low inclusion": "Low inclusion", "High income": "High income"}
EXPL, UNEX = "#257de0", "#f47230"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})


def _save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_dml_by_regime(res, out):
    """Figure 1: DML association of phone ownership by regime, account ownership and digital payment."""
    het = pd.read_csv(res / "dml_heterogeneity.csv")
    main = pd.read_csv(res / "dml_main.csv").query("treatment == 'owns_phone'").set_index("outcome")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, y, title in zip(axes, ["account", "digital_payment"], ["A. Account ownership", "B. Digital payment"]):
        d = het[(het.outcome == y) & (het.group_var == "regime")].set_index("group").reindex(REGIME_ORDER)
        pos = np.arange(len(REGIME_ORDER))[::-1]
        if y in main.index:
            ax.axvline(main.loc[y, "theta"] * 100, color=INK2, ls="--", lw=1)
            ax.text(main.loc[y, "theta"] * 100, -0.75, f" pooled {main.loc[y, 'theta'] * 100:.1f}",
                    color=INK2, fontsize=7.5, va="bottom")
        ax.set_ylim(-0.9, len(REGIME_ORDER) - 0.5)
        d.loc[d.n_economies < 10, "theta"] = np.nan      # payment items fielded in too few economies
        for p, (g, r) in zip(pos, d.iterrows()):
            if pd.isna(r.theta):
                ax.text(1, p, "too few economies", va="center", fontsize=7.5, color=INK2)
                continue
            ax.plot([r.ci_lo * 100, r.ci_hi * 100], [p, p], color=REGIME_COL[g], lw=2, solid_capstyle="round")
            ax.plot(r.theta * 100, p, "o", ms=7, color=REGIME_COL[g], mec="white", mew=1.5)
            star = "" if g == REGIME_ORDER[0] else (" *" if r.p_diff < .05 else "")
            ax.text(r.ci_hi * 100 + 0.8, p, f"{r.theta * 100:.1f}{star}", va="center", fontsize=8, color=INK)
        ax.set_yticks(pos, [REGIME_LABEL[g] for g in REGIME_ORDER])
        ax.set_title(title, loc="left")
        ax.set_xlabel("Association with phone ownership (pp)")
        ax.set_xlim(0, max(d.ci_hi.max() * 100 + 8, 10))
        ax.grid(axis="y", visible=False)
    fig.text(0, -0.04, "DML partially linear model, economy fixed effects, 95% CI clustered by economy. "
             "* difference from the bank-led regime, p < .05.", fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, out, "fig1_dml_by_regime")


def fig_decomposition_by_regime(res, out):
    """Figure 2: mean gender gap split into explained and unexplained parts, by regime."""
    dec = pd.read_csv(res / "gender_decomposition_account.csv")
    m = dec.groupby("regime")[["explained", "unexplained", "gap"]].mean().reindex(REGIME_ORDER) * 100
    n = dec.groupby("regime").size().reindex(REGIME_ORDER)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    pos = np.arange(len(m))[::-1]
    ax.barh(pos, m.explained, color=EXPL, height=0.55, edgecolor="white", linewidth=2, label="Explained (composition)")
    ax.barh(pos, m.unexplained, left=m.explained, color=UNEX, height=0.55, edgecolor="white", linewidth=2,
            label="Unexplained (returns)")
    for p, (g, r) in zip(pos, m.iterrows()):
        ax.text(r.explained + r.unexplained + 0.3, p, f"gap {r.gap:.1f} pp", va="center", fontsize=8, color=INK)
    ax.set_yticks(pos, [f"{REGIME_LABEL[g]} (n={n[g]})" for g in REGIME_ORDER])
    ax.set_xlabel("Gender gap in account ownership, men minus women (pp)")
    ax.set_title("Gender gap decomposition by inclusion regime", loc="left", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, (m.explained + m.unexplained).max() + 3)
    fig.text(0, -0.05, "Within-economy nonlinear Oaxaca-Blinder decomposition (logit fitted on men); means across economies.",
             fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, out, "fig2_gender_decomposition_by_regime")


def fig_double_dissociation(res, out):
    """Figure 3: legal equality relates to the unexplained gap; income to the explained gap."""
    dec = pd.read_csv(res / "gender_decomposition_account.csv").dropna(subset=["wbl_legal_index", "log_gdp_pcap"])
    meta = pd.read_csv(res / "gender_meta_regression_account.csv") if (res / "gender_meta_regression_account.csv").exists() else None
    panels = [("wbl_legal_index", "unexplained", "WBL Legal Framework Index (0-100)", "A. Unexplained gap vs legal equality"),
              ("log_gdp_pcap", "explained", "log GDP per capita, PPP", "B. Explained gap vs income")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, (x, y, xl, title) in zip(axes, panels):
        cols = dec["regime"].map(REGIME_COL).fillna("#b3b3b3")
        ax.scatter(dec[x], dec[y] * 100, s=18, c=cols, edgecolor="white", linewidth=0.8, zorder=3)
        w = 1 / dec[f"{y}_se"].clip(lower=0.005) ** 2
        b = np.polyfit(dec[x], dec[y] * 100, 1, w=np.sqrt(w))
        xs = np.linspace(dec[x].min(), dec[x].max(), 50)
        ax.plot(xs, np.polyval(b, xs), color=INK, lw=1.5, zorder=4)
        ax.axhline(0, color=INK2, lw=0.8)
        if meta is not None:
            r = meta[(meta.component == y) & (meta.term == x)].iloc[0]
            unit = "per index point" if x == "wbl_legal_index" else "per log point"
            ptxt = "p < .001" if r.p < .001 else f"p = {r.p:.3f}"
            ax.text(0.98, 0.97, f"slope {r.coef * 100:+.2f} pp {unit}" + "\n" + f"({ptxt}, controlling for the other)",
                    transform=ax.transAxes, va="top", ha="right", fontsize=7.5, color=INK, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, alpha=0.9))
        ax.set_xlabel(xl)
        ax.set_ylabel(f"{y.capitalize()} gap (pp)")
        ax.set_title(title, loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, mec="white", ms=6, label=REGIME_LABEL[g].replace("\n", " "))
               for g, c in REGIME_COL.items()] + \
              []
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    _save(fig, out, "fig3_gender_gap_double_dissociation")


def _profile_name(row, bars):
    hi = [c.replace("bar_", "").replace("_", " ") for c in bars if row[c] >= 0.45]
    if len(hi) >= 4:
        return "multiple barriers"
    return " + ".join(hi) if hi else "none listed"


def fig_barriers(res, out):
    """Figure 4: barrier profiles (heatmap) and their prevalence by regime (heatmap)."""
    prof = pd.read_csv(res / "lca_profiles.csv", index_col=0)
    byr = pd.read_csv(res / "lca_by_regime.csv", index_col=0).reindex(REGIME_ORDER)
    bars = [c for c in prof.columns if c.startswith("bar_")]
    order = prof["share_of_unbanked"].sort_values(ascending=False).index
    prof = prof.loc[order]
    labels = [f"{_profile_name(prof.loc[k], bars)} ({prof.loc[k, 'share_of_unbanked'] * 100:.0f}%)" for k in order]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

    def heat(ax, M, vmax, fmt, xt, yt, title):
        ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.55 * vmax else INK)
        ax.set_xticks(range(M.shape[1]), xt, rotation=40, ha="right")
        ax.set_yticks(range(M.shape[0]), yt)
        ax.grid(False)
        ax.set_title(title, loc="left")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), gridspec_kw={"width_ratios": [1.2, 0.8]})
    heat(axes[0], prof[bars].to_numpy(), 1, lambda v: f"{v:.2f}",
         [c.replace("bar_", "").replace("_", " ") for c in bars], labels, "A. Probability of citing each reason, by class")
    M = (byr[[str(k) for k in order]] * 100).to_numpy().T
    heat(axes[1], M, M.max(), lambda v: f"{v:.0f}", [REGIME_LABEL[g].replace(chr(10), " ") for g in REGIME_ORDER],
         [""] * len(order), "B. % of each regime's unbanked")
    fig.text(0, -0.02, "Weighted latent class model of six binary 'reason for no account' items among the unbanked; K chosen by BIC.",
             fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, out, "fig4_barrier_profiles")


def fig_shap(res, out):
    """Figure 5: mean |SHAP| of phone and internet by regime."""
    s = pd.read_csv(res / "shap_by_regime.csv", index_col=0).reindex(REGIME_ORDER)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    pos = np.arange(len(s))[::-1]
    for i, (c, col, lab) in enumerate([("owns_phone", "#257de0", "Owns a mobile phone"), ("internet", "#f47230", "Uses the internet")]):
        ax.barh(pos + (0.18 if i == 0 else -0.18), s[c], height=0.34, color=col, edgecolor="white", linewidth=2, label=lab)
        for p, v in zip(pos, s[c]):
            ax.text(v + 0.01, p + (0.18 if i == 0 else -0.18), f"{v:.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(pos, [REGIME_LABEL[g] for g in REGIME_ORDER])
    ax.set_xlabel("Mean |SHAP| (log-odds of account ownership)")
    ax.set_title("Importance of connectivity by regime", loc="left", pad=26)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_xlim(0, s[["owns_phone", "internet"]].to_numpy().max() * 1.12)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, out, "fig5_shap_connectivity_by_regime")


def fig_reform(res, out):
    """Figure 5: WBL coefficient across economies (cross-section) and within economies (reform panel)."""
    mc = pd.read_csv(res / "gender_meta_regression_controls.csv")
    rp = pd.read_csv(res / "reform_panel_results.csv")
    rows = []
    for sp, lab in [("(1)", "Unexplained gap, across economies"), ("(2)", "  + region fixed effects")]:
        r = mc[(mc.reference == "men") & mc.spec.str.startswith(sp) & (mc.component == "unexplained")
               & (mc.term == "wbl_legal_index")].iloc[0]
        rows.append((lab, r.coef * 100, r.se * 100, "#257de0"))
    for sp, lab in [("(2)", "Total gap, economy + wave FE"), ("(3)", "  + labor-force gap"),
                    ("(4)", "  + parliament, mobile subscriptions"), ("(7)", "Total gap, long difference")]:
        r = rp[rp.spec.str.startswith(sp) & (rp.term == "wbl")].iloc[0]
        rows.append((lab, r.coef, r.se, "#f47230"))
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    pos = np.arange(len(rows))[::-1]
    for p, (lab, b, se, c) in zip(pos, rows):
        ax.plot([b - 1.96 * se, b + 1.96 * se], [p, p], color=c, lw=2, solid_capstyle="round")
        ax.plot(b, p, "o", ms=7, color=c, mec="white", mew=1.5)
        ax.text(b + 1.96 * se + 0.015, p, f"{b:+.2f}", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(pos, [r[0] for r in rows])
    ax.set_xlabel("Change in gender gap per WBL index point (pp), 95% CI")
    ax.set_title("Legal equality and the gender gap: across vs within economies", loc="left", pad=26)
    handles = [plt.Line2D([], [], marker="o", ls="", color="#257de0", mec="white", ms=7, label="Across economies, 2024"),
               plt.Line2D([], [], marker="o", ls="", color="#f47230", mec="white", ms=7, label="Within economies, 2011-2024")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, out, "fig5_reform_test")


def main(res_dir=None):
    res = Path(res_dir) if res_dir else cfg.RESULTS_DIR
    out = (cfg.FIGURES_DIR if res == cfg.RESULTS_DIR else res / "figures")
    out.mkdir(parents=True, exist_ok=True)
    for f in [fig_dml_by_regime, fig_decomposition_by_regime, fig_double_dissociation, fig_barriers, fig_reform]:
        try:
            f(res, out)
            print(f"ok  {f.__name__}")
        except FileNotFoundError as e:
            print(f"skip {f.__name__}: {e.filename} missing")
    print(f"Figures in {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
