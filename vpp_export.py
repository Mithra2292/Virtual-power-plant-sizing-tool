"""Export helpers for the VPP lifetime sizing app: figures (PNG/PDF), Excel workbook, ZIP bundles.
Works for any case study: everything is computed from the data, design and parameters in the app."""
from __future__ import annotations
import io, zipfile
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import vpp_backend_v5 as B

INK, SEC = "#0b0b0b", "#52514e"
C = dict(smr="#2a78d6", pv="#eb6834", wt="#1baf7a", fc="#8e5bd0", grid="#a9a8a2", curt="#d9d8d3", unm="#c0392b")
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def _style():
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9a9a96", "axes.labelcolor": SEC,
                         "xtick.color": SEC, "ytick.color": SEC, "figure.facecolor": "white",
                         "axes.facecolor": "white", "axes.grid": True, "grid.color": "#e6e5e1",
                         "grid.linewidth": .6, "axes.axisbelow": True})


def _title(ax, a, b=None):
    ax.set_title(a, loc="left", fontsize=13, fontweight="bold", color=INK, pad=22 if b else 10)
    if b:
        ax.text(0, 1.03, b, transform=ax.transAxes, fontsize=9, color=SEC)


# ----------------------------------------------------------------------------------------------
# Verification-year run that keeps the hourly series (same steps as B.verify_design)
# ----------------------------------------------------------------------------------------------
def verify_detail(x, ctx):
    p, ver = ctx.p, ctx.bank.ver
    x = np.asarray(x, float)
    ms = ctx.years_M; Mv = len(ms); ib = ctx.i_base
    Lr = ver["L"][None, :] * ctx.load_scale[ib][:, None]
    pv_kw = x[0] * ver["pv"][None, :] * ctx.a_pv[:, None]
    wt_kw = x[1] * ver["wt"][None, :] * ctx.a_wt[:, None]
    E0 = np.full(Mv, 0.5 * x[4])
    e1 = B.dispatch_core(x, Lr, pv_kw, wt_kw, ctx.eta_el, ctx.eta_fc, E0, p, endonly=True)
    sim = B.dispatch_core(x, Lr, pv_kw, wt_kw, ctx.eta_el, ctx.eta_fc, e1, p)
    blk = dict(D=1, T=Lr.shape[1], w=np.array([ver["scale"]]))
    agg = B.aggregate(sim, blk, 1, Mv, p, detail=True)
    ser = B.annual_series(agg, ms, p.N)
    base = B.baseline([(ver["L"][None, :], np.array([ver["scale"]]))], p.replace(g_load=float(ctx.g_s[ib])))
    S = {k: v[0] for k, v in ser.items()}
    econ = B.economics(x, S, base, p, ctx.sched)
    return dict(sim=sim, S=S, econ=econ, label=ver["label"])


def yearly_table(S, e, p):
    yrs = np.arange(1, p.N + 1)
    t = pd.DataFrame(dict(year=yrs, load_MWh=S["load"] / 1e3, smr_used_MWh=S["smr_used"] / 1e3,
                          pv_used_MWh=S["pv_used"] / 1e3, wind_used_MWh=S["wt_used"] / 1e3,
                          fuel_cell_MWh=S["fc"] / 1e3, grid_MWh=S["grid"] / 1e3, unmet_kWh=S["unm"],
                          curtailed_MWh=S["curt"] / 1e3, grid_cost_Mrs=e["grid_t"] / 1e6,
                          fuel_cost_Mrs=e["fuel_t"] / 1e6, allgrid_cost_Mrs=e["B_t"] / 1e6,
                          saving_Mrs=e["delta"] / 1e6))
    L = t.load_MWh.replace(0, np.nan)
    for a, b in (("smr", "smr_used_MWh"), ("pv", "pv_used_MWh"), ("wind", "wind_used_MWh"),
                 ("fuel_cell", "fuel_cell_MWh"), ("grid", "grid_MWh")):
        t[f"{a}_%"] = 100 * t[b] / L
    return t


# ----------------------------------------------------------------------------------------------
# Sensitivity (same cases as the Kanyakumari study, expressed relative to the current settings)
# ----------------------------------------------------------------------------------------------
def sens_cases(p):
    def tk(f):
        t = {k: dict(v) for k, v in p.tech.items()}
        for k in ("PV", "WT", "SMR"):
            t[k]["capex"] = t[k]["capex"] * f
        return t
    return {"Load growth 1% / 5%": (dict(g_cases=[(0.01, 1.0)]), dict(g_cases=[(0.05, 1.0)])),
            "Discount rate 6% / 10%": (dict(r=0.06), dict(r=0.10)),
            "Tariff escalation 0% / 3%": (dict(e_tariff=0.0), dict(e_tariff=0.03)),
            "PV degradation 0.2% / 1%": (dict(d_pv=0.002), dict(d_pv=0.01)),
            "Grid tariff -20% / +20%": (dict(tariff=p.tariff * 0.8), dict(tariff=p.tariff * 1.2)),
            f"SMR fuel -50% / +50%": (dict(smr_fuel=p.smr_fuel * 0.5), dict(smr_fuel=p.smr_fuel * 1.5)),
            f"VoLL Rs {p.voll * 0.5:.0f} / Rs {p.voll * 2:.0f}": (dict(voll=p.voll * 0.5), dict(voll=p.voll * 2.0)),
            "Capex -20% / +20% (PV, wind, SMR)": (dict(tech=tk(0.8)), dict(tech=tk(1.2)))}


def run_sensitivity(x, bank, p):
    return B.sensitivity(x, bank, p, sens_cases(p))


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def fig_load(df):
    d = df.load_kw.resample("D").mean(); H = np.arange(24)
    fig, ax = plt.subplots(2, 1, figsize=(8, 6.2), gridspec_kw={"height_ratios": [1.2, 1]})
    a = ax[0]
    a.plot(df.index, df.load_kw, color="#9db8d6", lw=.5, label="Hourly")
    a.plot(d.index, d.values, color="#1f4e79", lw=1.4, label="Daily mean")
    a.set_ylabel("Load (kW)"); a.set_ylim(0, df.load_kw.max() * 1.35)
    a.legend(frameon=False, loc="upper left", ncol=2)
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    _title(a, "Load profile", f"{len(df) // 24} days of hourly data, {df.index[0]:%d %b %Y} to {df.index[-1]:%d %b %Y}")
    a = ax[1]; wd = df.index.dayofweek < 5
    for m, lab, c in ((wd, "Weekday", "#1f4e79"), (~wd, "Weekend", "#b8860b")):
        if m.sum() == 0:
            continue
        g = df.load_kw[m].groupby(df.index[m].hour)
        a.fill_between(H, g.quantile(.1), g.quantile(.9), color=c, alpha=.18, lw=0)
        a.plot(H, g.mean(), color=c, lw=2, label=lab + " (mean, 10-90th percentile)")
    a.set_xlim(0, 23); a.set_xticks(range(0, 24, 3)); a.set_xlabel("Hour of day"); a.set_ylabel("Load (kW)")
    a.set_ylim(0, df.load_kw.max() * 1.25); a.legend(frameon=False, loc="upper left")
    fig.tight_layout(); return fig


def _heat(df, col, lab, name, cmap, line):
    s = df[col]; d = s.resample("D").mean(); M = s.values.reshape(-1, 24).T
    fig, ax = plt.subplots(2, 1, figsize=(8, 6.2), gridspec_kw={"height_ratios": [1, 1.15]})
    a = ax[0]; a.plot(d.index, d.values, color=line, lw=1.2); a.set_ylabel(lab); a.set_ylim(0, None)
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    _title(a, name, "Upper: daily mean. Lower: hour of day against date.")
    a = ax[1]; x0 = mdates.date2num(d.index[0]); x1 = mdates.date2num(d.index[-1]) + 1
    im = a.imshow(M, aspect="auto", origin="lower", cmap=cmap, extent=[x0, x1, -.5, 23.5])
    a.xaxis_date(); a.xaxis.set_major_formatter(mdates.DateFormatter("%b %y")); a.grid(False)
    a.set_yticks(range(0, 24, 3)); a.set_ylabel("Hour of day")
    fig.colorbar(im, ax=a, pad=.015).set_label(lab)
    fig.tight_layout(); return fig


def fig_solar(df): return _heat(df, "ghi", "GHI (W/m²)", "Solar irradiance", "YlOrBr", "#b8860b")
def fig_wind(df): return _heat(df, "wind_speed", "Wind speed (m/s)", "Wind speed", "GnBu", "#2e7d6b")


def fig_repdays(bank):
    H = np.arange(24); grp = bank.info_t.group.tolist()
    mon = [MONTHS.index(g.split()[0]) for g in grp]; isw = [g.endswith("weekend") for g in grp]
    cm = plt.get_cmap("twilight_shifted")
    fig, ax = plt.subplots(3, 2, figsize=(8.5, 6.2), sharex=True, sharey="row")
    rows = [(bank.L_t, bank.L_s, "Load (kW)"), (bank.pv_t, bank.pv_s, "PV (kW per kW installed)"),
            (bank.wt_t, bank.wt_s, "Wind (kW per kW installed)")]
    for r, (T, Ss, lab) in enumerate(rows):
        for c in range(2):
            a = ax[r, c]
            for i in range(len(grp)):
                if isw[i] == bool(c):
                    a.plot(H, T[i], color=cm(mon[i] / 12), lw=1.2)
            if c == 0:
                for j in range(Ss.shape[0]):
                    a.plot(H, Ss[j], color="black", lw=1.1, ls="--")
            a.set_ylim(0, None)
            if c == 0:
                a.set_ylabel(lab)
            if r == 0:
                a.set_title("Weekday typical days" if c == 0 else "Weekend typical days", loc="left", fontsize=11)
            if r == 2:
                a.set_xlabel("Hour of day"); a.set_xticks(range(0, 24, 3)); a.set_xlim(0, 23)
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 12))
    cax = fig.add_axes([.91, .25, .015, .55]); cb = fig.colorbar(sm, cax=cax, ticks=np.arange(12) + .5)
    cb.ax.set_yticklabels(MONTHS); cb.set_label("Month")
    n_s = bank.L_s.shape[0]
    fig.legend(handles=[Line2D([0], [0], color="black", lw=1.1, ls="--", label=f"{n_s} stress days")],
               loc="lower center", frameon=False, bbox_to_anchor=(.48, 0))
    fig.subplots_adjust(left=.09, right=.89, top=.93, bottom=.13, hspace=.12, wspace=.06)
    return fig


def _techs(p):
    return [k for k in ("smr", "pv", "wt", "fc") if True]


def fig_energy_mix(t, p, x, ub_note=""):
    fig, ax = plt.subplots(figsize=(8, 4.5)); yr = t.year.values
    parts = [("SMR", "smr_%", C["smr"], "#fff"), ("PV", "pv_%", C["pv"], INK), ("Wind", "wind_%", C["wt"], INK),
             ("Fuel cell", "fuel_cell_%", C["fc"], "#fff"), ("Grid import", "grid_%", C["grid"], INK)]
    parts = [q for q in parts if q[1] == "grid_%" or t[q[1]].max() > 0.05]
    ys = [t[q[1]].values for q in parts]
    ax.stackplot(yr, *ys, colors=[q[2] for q in parts], edgecolor="white", linewidth=1.2, alpha=.95)
    ax.set_xlim(1, p.N); ax.set_ylim(0, 100); ax.set_xlabel("Year of operation"); ax.set_ylabel("Share of annual load (%)")
    cum = np.cumsum([np.zeros(len(yr))] + ys, axis=0)
    for i, q in enumerate(parts):
        xx = max(2, int(p.N * .12)) if i < len(parts) - 1 else int(p.N * .84)
        if ys[i][xx - 1] > 4:
            ax.text(xx, (cum[i][xx - 1] + cum[i + 1][xx - 1]) / 2, q[0], color=q[3], fontsize=10, fontweight="bold", va="center")
    g = t["grid_%"].values
    _title(ax, f"Grid import goes from {g[0]:.0f}% to {g[-1]:.0f}% of load",
           "Share of annual load supplied by each source, verification year, base load-growth path")
    ax.grid(False); fig.tight_layout(); return fig


def fig_dispatch_week(sim, p):
    L = sim["L"][0]; pv = sim["pv"][0]; wt = sim["wt"][0]; smr = sim["smr"][0]
    fc = sim["fc"][0]; g = sim["g"][0]; u = sim["u"][0]; cu = sim["curt"][0]
    net = L - pv - wt; Wn = min(168, len(L))
    st = int(np.convolve(net, np.ones(Wn), "valid").argmax()); sl = slice(st, st + Wn); h = np.arange(Wn)
    tot = pv + wt + smr; sh = np.divide(cu, tot, out=np.zeros_like(tot), where=tot > 1e-12)
    comp = [("SMR", (smr * (1 - sh))[sl], C["smr"]), ("PV", (pv * (1 - sh))[sl], C["pv"]),
            ("Wind", (wt * (1 - sh))[sl], C["wt"]), ("Fuel cell", fc[sl], C["fc"]),
            ("Grid import", g[sl], C["grid"]), ("Unserved", u[sl], C["unm"]), ("Curtailed", cu[sl], C["curt"])]
    comp = [c for c in comp if c[1].max() > 1e-6 or c[0] in ("SMR", "PV", "Wind", "Grid import")]
    LL = L[sl]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.stackplot(h, *[c[1] for c in comp], colors=[c[2] for c in comp], edgecolor="none")
    ax.plot(h, LL, color=INK, lw=1.6)
    ax.set_xlim(0, Wn - 1); ax.set_xticks(range(0, Wn + 1, 24))
    ax.set_xticklabels([f"Day {i + 1}" if i < Wn // 24 else "" for i in range(Wn // 24 + 1)])
    ax.set_ylabel("Power (kW)")
    ax.set_ylim(0, max(LL.max(), sum(c[1] for c in comp).max()) * 1.28)
    hd = [mpatches.Patch(color=c[2], label=c[0]) for c in comp] + [plt.Line2D([], [], color=INK, lw=1.6, label="Load")]
    ax.legend(handles=hd, ncol=len(hd), loc="upper center", frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=1.0)
    _title(ax, "Hardest net-load week of the verification year", "Hourly dispatch, year 1; the week with the highest load not met by PV and wind")
    ax.grid(False); fig.tight_layout()
    wk = pd.DataFrame({"hour_of_week": h, "start_hour_in_year": st, **{c[0] + "_kW": c[1] for c in comp}, "Load_kW": LL})
    return fig, wk


def fig_cumulative(e, p):
    cum = e["cum_dcf"] / 1e6; yy = np.arange(0, p.N + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0, color="#9a9a96", lw=1); ax.plot(yy, cum, color=C["smr"], lw=2.2)
    pb = e["payback"]
    if np.isfinite(pb):
        ax.plot([pb], [0], "o", color=C["smr"], ms=8, mec="white", mew=2)
        ax.annotate(f"Payback {pb:.1f} years", (pb, 0), (min(pb + 1.5, p.N - 6), cum.min() * 0.8), fontsize=10, color=INK,
                    arrowprops=dict(arrowstyle="-", color="#9a9a96"))
    ax.annotate(f"NPV Rs {cum[-1]:.1f} M", (p.N, cum[-1]), (p.N * .8, cum[-1] * 0.18 if cum[-1] > 0 else cum[-1] * .5),
                fontsize=10, color=INK, fontweight="bold")
    ax.set_xlim(0, p.N); ax.set_xlabel("Year"); ax.set_ylabel("Cumulative discounted saving (Rs million)")
    ttl = f"Repaid in {pb:.1f} years, NPV Rs {cum[-1]:.1f} million" if np.isfinite(pb) else f"No payback within {p.N} years, NPV Rs {cum[-1]:.1f} million"
    _title(ax, ttl, f"Saving against all-grid supply, {p.r * 100:.0f}% discount rate, residual value included; 8,760-hour verification")
    ax.grid(axis="x", alpha=0); fig.tight_layout(); return fig


def fig_cost_per_kwh(e, p):
    lk = e.get("lcoe_k", {})
    items = [("PV", lk.get("PV"), C["pv"]), ("Wind", lk.get("WT"), C["wt"]), ("SMR (incl. fuel)", lk.get("SMR"), C["smr"]),
             ("Hydrogen chain", lk.get("H2_LCOS"), C["fc"]), ("Grid average", lk.get("GRID_avg_price"), C["grid"])]
    items = [(n, v, c) for n, v, c in items if v is not None and np.isfinite(v)]
    fig, ax = plt.subplots(figsize=(8, 4))
    mx = max(v for _, v, _ in items) if items else 1
    for i, (n, v, c) in enumerate(items):
        ax.barh(i, v, color=c, height=.5); ax.text(v + mx * .01, i, f"{v:.2f}", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _, _ in items], fontsize=11, color=INK); ax.invert_yaxis()
    ax.set_xlim(0, mx * 1.18); ax.set_xlabel("Rs per kWh used (discounted lifetime cost)"); ax.grid(axis="y", alpha=0)
    _title(ax, "Lifetime cost per kWh by source", f"System LCOE Rs {e['lcoe_sys']:.2f}/kWh against grid-only Rs {e['lcoe_grid']:.2f}/kWh")
    fig.tight_layout(); return fig


def fig_convergence(res):
    hi = res["history"]; fig, ax = plt.subplots(figsize=(8, 4))
    g_ = [q["gen"] for q in hi]; b = np.array([q["best_npv"] / 1e6 for q in hi])
    ax.plot(g_, b, color=C["smr"], lw=2.2, marker="o", ms=4)
    if np.isfinite(b[-1]):
        ax.annotate(f"{b[-1]:.1f} M", (g_[-1], b[-1]), (g_[-1] - max(1, len(g_) * .12), b[-1] - (np.nanmax(b) - np.nanmin(b)) * .15 - .1),
                    fontsize=10, fontweight="bold", color=INK)
    ax.set_xlabel("Generation"); ax.set_ylabel("Best feasible NPV (Rs million)"); ax.set_xlim(1, max(g_))
    _title(ax, "NSGA-II convergence", "Screening NPV of the best feasible design in each generation")
    ax.grid(axis="x", alpha=0); fig.tight_layout(); return fig


def fig_pareto(res, i_sel, stretch_to=None, i_maxnpv=None, rule_label="Selected design"):
    """Pareto front: NPV against worst-year EENS. stretch_to: draw the EENS axis out to this value (kWh), e.g. the target."""
    F, X, v = res["F"], res["X"], res["v"]; npv = -F[:, 0] / 1e6; ee = F[:, 1]
    feas = v <= 1e-12
    fig, ax = plt.subplots(figsize=(8, 4.8))
    o = np.argsort(ee)
    if feas.any():
        of = o[feas[o]]; ax.plot(ee[of], npv[of], color=C["smr"], lw=1.2, alpha=.6, zorder=1)
    ax.scatter(ee[feas], npv[feas], s=46, color=C["smr"], edgecolor="white", linewidth=1, label="Feasible design", zorder=2)
    if (~feas).any():
        ax.scatter(ee[~feas], npv[~feas], s=46, color="#c0c0bb", edgecolor="white", linewidth=1, label="Violates EENS target", zorder=2)
    if i_maxnpv is not None and i_maxnpv != i_sel:
        ax.scatter([ee[i_maxnpv]], [npv[i_maxnpv]], s=90, marker="D", color="white", edgecolor=INK, linewidth=1.4, label="Highest NPV", zorder=3)
    ax.scatter([ee[i_sel]], [npv[i_sel]], s=150, color=C["pv"], edgecolor=INK, linewidth=1.6, label=rule_label, zorder=4)
    ax.annotate(f"NPV {npv[i_sel]:.1f} M\nEENS {ee[i_sel]:,.2f} kWh", (ee[i_sel], npv[i_sel]), (14, -34), textcoords="offset points",
                fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color="#9a9a96"))
    if stretch_to:
        ax.set_xlim(-0.02 * stretch_to, stretch_to * 1.02)
    ax.set_xlabel("Worst-year unserved energy, EENS (kWh per year)"); ax.set_ylabel("NPV (Rs million)")
    ax.legend(frameon=False, loc="best", fontsize=9)
    _title(ax, "Pareto front: NPV against worst-year EENS", f"{len(F)} non-dominated designs of the final NSGA-II population" + (f"; EENS axis drawn to {stretch_to:,.0f} kWh" if stretch_to else ""))
    fig.tight_layout(); return fig


def fig_npv_vs_wind(res, i_sel):
    X, F = res["X"], res["F"]
    if X[:, 1].max() <= 0 or len(X) < 2:
        return None
    o = np.argsort(X[:, 1]); fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(X[o, 1], -F[o, 0] / 1e6, color=C["wt"], lw=2, marker="o", ms=5)
    ax.plot([X[i_sel, 1]], [-F[i_sel, 0] / 1e6], "o", color=INK, ms=9, mec="white", mew=2)
    ax.annotate(f"Chosen: {X[i_sel, 1]:.1f} kW, NPV {-F[i_sel, 0] / 1e6:.1f} M", (X[i_sel, 1], -F[i_sel, 0] / 1e6),
                (X[i_sel, 1] + .12 * X[:, 1].max(), -F[i_sel, 0] / 1e6 + .02 * (np.ptp(-F[:, 0] / 1e6) + 1e-9)), fontsize=10, color=INK,
                arrowprops=dict(arrowstyle="-", color="#9a9a96"))
    ax.set_xlabel("Wind capacity in the final designs (kW)"); ax.set_ylabel("Screening NPV (Rs million)")
    _title(ax, "NPV of the final designs against wind capacity", "Final NSGA-II population")
    ax.grid(axis="x", alpha=0); fig.tight_layout(); return fig


def fig_reliability(rep, ctx, p):
    ser = rep["ser"]["unm"]; yrs = np.arange(1, p.N + 1); ib = rep["i_base"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for si in range(ser.shape[0]):
        ax.plot(yrs, ser[si], lw=2.6 if si == ib else 1.1, color=INK if si == ib else None, alpha=1 if si == ib else .8,
                label=ctx.combos[si]["name"] if si == ib or ser.shape[0] <= 6 else None)
    far = p.eens_target > 5 * max(float(ser.max()), 1e-9)
    if not far:
        ax.axhline(p.eens_target, color="#c0392b", ls="--", lw=1.2); ax.text(1, p.eens_target, " EENS target", color="#c0392b", va="bottom", fontsize=9)
    ax.set_ylim(0, max(float(ser.max()), 1e-9) * 1.35 if far else None)
    for t_ in rep["ctx"].sched["T_crit"]:
        ax.axvline(t_, color="#9a9a96", ls=":", lw=1)
    ax.set_xlabel("Year"); ax.set_ylabel("Unserved energy (kWh per year)"); ax.set_xlim(1, p.N)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    _title(ax, "Unserved energy by year and scenario", "Dotted lines: critical years. " + (f"EENS target ({p.eens_target:,.0f} kWh/yr) is far above these values and not drawn." if far else "Dashed line: EENS target."))
    fig.tight_layout(); return fig


def fig_tornado(sdf):
    base = sdf["npv_base"].iloc[0]
    lo = (sdf["npv_low"] - base) / 1e6; hi = (sdf["npv_high"] - base) / 1e6
    span = (lo.abs() + hi.abs()).values; o = np.argsort(span)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, j in enumerate(o):
        ax.barh(k, lo.iloc[j], color="#2a78d6", height=.55)
        ax.barh(k, hi.iloc[j], color="#eb6834", height=.55)
    ax.set_yticks(range(len(o))); ax.set_yticklabels(sdf["case"].values[o], fontsize=9.5, color=INK)
    ax.axvline(0, color="#9a9a96", lw=1)
    ax.legend(handles=[mpatches.Patch(color="#2a78d6", label="First value"), mpatches.Patch(color="#eb6834", label="Second value")],
              frameon=False, loc="lower right", fontsize=9)
    ax.set_xlabel("Change in NPV (Rs million)"); ax.grid(axis="y", alpha=0)
    _title(ax, "Sensitivity of NPV of the selected design", f"One input changed at a time; base NPV Rs {base / 1e6:.2f} million")
    fig.tight_layout(); return fig


# ----------------------------------------------------------------------------------------------
# Bundle: figures + Excel + zips
# ----------------------------------------------------------------------------------------------
def _render(fig):
    png = io.BytesIO(); fig.savefig(png, dpi=200, format="png", facecolor="white")
    pdf = io.BytesIO(); fig.savefig(pdf, format="pdf", facecolor="white")
    plt.close(fig); return png.getvalue(), pdf.getvalue()


def build_bundle(df, bank, p, ctx, res, i_sel, x, rep, ub, settings, tdf, nver, sdf, ok):
    _style()
    vd = verify_detail(x, ctx); e = vd["econ"]; S = vd["S"]
    tab = yearly_table(S, e, p)
    figs, wk = {}, None
    add = lambda name, f: figs.__setitem__(name, _render(f)) if f is not None else None
    add("01_load_profile", fig_load(df)); add("02_solar_irradiance", fig_solar(df)); add("03_wind_speed", fig_wind(df))
    add("04_representative_days", fig_repdays(bank))
    add("05_nsga2_convergence", fig_convergence(res)); add("06_pareto_front", fig_pareto(res, i_sel, i_maxnpv=B.select_recommended(res)[0]))
    add("07_npv_vs_wind_capacity", fig_npv_vs_wind(res, i_sel))
    add("08_energy_mix_by_year", fig_energy_mix(tab, p, x))
    f, wk = fig_dispatch_week(vd["sim"], p); add("09_dispatch_hardest_week", f)
    add("10_cumulative_cashflow", fig_cumulative(e, p)); add("11_cost_per_kwh", fig_cost_per_kwh(e, p))
    add("12_reliability_by_year", fig_reliability(rep, ctx, p)); add("13_sensitivity", fig_tornado(sdf))

    # verification of Pareto designs
    order = np.argsort(res["F"][:, 0])[: int(nver)]
    vrows = []
    for j in order:
        v = B.verify_design(res["X"][j], ctx)
        vrows.append({**{B.TECH_LABELS[k]: round(float(res["X"][j][n]), 1) for n, k in enumerate(B.TECHS)},
                      "NPV_screening_Rs": -res["F"][j, 0], "NPV_8760h_Rs": v["npv"], "EENS_8760h_kWh": v["eens_worst"],
                      "verdict": "feasible" if v["passed"] and v["npv"] > 0 else "fails"})
    chk = B.check_all_years(x, bank, p)
    ee = rep["econ"][rep["i_base"]]

    # ---- workbook
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter") as xw:
        wb = xw.book; hdr = wb.add_format({"bold": True, "bg_color": "#dde6f3", "border": 1})
        def put(df_, name, index=False, widths=None):
            df_.to_excel(xw, sheet_name=name, index=index)
            ws = xw.sheets[name]
            cols = ([df_.index.name or ""] if index else []) + [str(c) for c in df_.columns]
            for ci, c in enumerate(cols):
                ws.write(0, ci, c, hdr); ws.set_column(ci, ci, max(12, min(34, len(c) + 3)))
            ws.freeze_panes(1, 0)
        kp = [("Data used", f"{len(df) // 24} days, {df.index[0]} to {df.index[-1]}"),
              ("Verification year", vd["label"]), ("Horizon (years)", p.N), ("Real discount rate", p.r),
              ("EENS target (kWh/yr)", p.eens_target), ("Grid import cap (kW)", p.grid_cap_kw), ("", "")]
        kp += [(B.TECH_LABELS[k], float(x[n])) for n, k in enumerate(B.TECHS) if k in p.active]
        kp += [("", ""), ("Selected design meets EENS target (screening)", "yes" if ok else "NO"),
               ("Initial investment (Rs)", e["I0"]), ("NPV, screening, base scenario (Rs)", ee["npv"]),
               ("NPV, 8760-hour verification (Rs)", e["npv"]), ("Probability-weighted screening NPV (Rs)", -res["F"][i_sel, 0]),
               ("Worst-year EENS, screening (kWh)", res["F"][i_sel, 1]), ("Worst-year EENS, 8760 h (kWh)", float(e["eens"][ctx.T_crit - 1].max())),
               ("All 25 years checked: worst year = worst critical year", "yes" if chk["holds"] else "NO"),
               ("System LCOE (Rs/kWh)", e["lcoe_sys"]), ("Grid-only LCOE (Rs/kWh)", e["lcoe_grid"]),
               ("Payback (years)", e["payback"] if np.isfinite(e["payback"]) else "none"),
               ("IRR", e["irr"] if np.isfinite(e["irr"]) else "none")]
        put(pd.DataFrame(kp, columns=["Item", "Value"]), "Summary")
        xw.sheets["Summary"].set_column(0, 0, 58); xw.sheets["Summary"].set_column(1, 1, 40)
        put(pd.DataFrame(list(settings.items()), columns=["Setting", "Value"]), "Inputs")
        xw.sheets["Inputs"].set_column(0, 0, 50)
        put(tdf.reset_index(), "Technology_table")
        P = pd.DataFrame(res["X"], columns=[B.TECH_LABELS[k] for k in B.TECHS])
        P["NPV_screening_Rs"] = -res["F"][:, 0]; P["EENS_worst_kWh"] = res["F"][:, 1]; P["violation"] = res["v"]
        P["feasible"] = res["v"] <= 1e-12; P["selected"] = np.arange(len(P)) == i_sel
        put(P.sort_values("EENS_worst_kWh"), "Pareto_designs")
        put(pd.DataFrame(res["history"]), "NSGA2_history")
        put(pd.DataFrame(vrows), "Verification_8760")
        put(tab.round(4), "Yearly_results")
        yrs0 = np.arange(0, p.N + 1)
        put(pd.DataFrame(dict(year=yrs0, cash_flow_Rs=e["cf"], discounted_cf_Rs=e["dcf"], cumulative_discounted_Rs=e["cum_dcf"],
                              capital_events_Rs=e["capital_events"])), "Cash_flow")
        ci = {**{f"PV of {B.TECH_LABELS[k]} (capex, O&M, replacements, net of residual)": v for k, v in e["pvcost"].items()},
              "PV of fuel": e["pv_fuel"], "PV of grid energy": e["pv_grid"]}
        costs = pd.DataFrame(list(ci.items()), columns=["Item", "Rs (discounted)"])
        lk = pd.DataFrame(list(e.get("lcoe_k", {}).items()), columns=["Source", "Rs per kWh used"])
        put(costs, "Cost_items"); put(lk, "Cost_per_kWh")
        ser = rep["ser"]["unm"]
        put(pd.DataFrame(ser.T, columns=[c["name"] for c in ctx.combos], index=np.arange(1, p.N + 1)).rename_axis("year"),
            "Reliability_by_year", index=True)
        put(sdf.assign(**{"low_change_Rs": sdf.npv_low - sdf.npv_base, "high_change_Rs": sdf.npv_high - sdf.npv_base}), "Sensitivity")
        put(bank.info_t, "Typical_days"); put(bank.info_s, "Stress_days")
        put(wk.round(3), "Dispatch_hardest_week")
        ws = wb.add_worksheet("Figures"); r = 0
        for name, (png, _) in figs.items():
            ws.write(r, 0, name, hdr)
            ws.insert_image(r + 1, 0, name + ".png", {"image_data": io.BytesIO(png), "x_scale": .32, "y_scale": .32})
            r += 26
    xlsx = bio.getvalue()

    zp, zf = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, (png, _) in figs.items(): z.writestr(n + ".png", png)
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, (_, pdf) in figs.items(): z.writestr(n + ".pdf", pdf)
    return dict(figs=figs, xlsx=xlsx, zip_png=zp.getvalue(), zip_pdf=zf.getvalue(), tab=tab, verified=e)
