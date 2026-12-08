"""VPP Lifetime Sizing Studio (v7): PV + wind + micro-SMR + grid, 25-year NSGA-II sizing.
Run: streamlit run app_v7.py"""
import os
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
import vpp_backend_v5 as B
import vpp_export as X

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
st.set_page_config(page_title="VPP Lifetime Sizing Studio", page_icon="⚡", layout="wide")

# ------------------------------------------------------------------ style
st.markdown("""
<style>
html, body, [class*="css"] { font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif; }
.block-container { padding-top: 1.4rem; max-width: 1500px; }
#MainMenu, footer { visibility: hidden; }
.hero { background: linear-gradient(100deg,#12355b 0%,#1f5f8b 60%,#2a78d6 100%); color: #fff; padding: 1.1rem 1.5rem;
        border-radius: 12px; margin-bottom: 1rem; }
.hero h1 { font-size: 1.55rem; margin: 0; font-weight: 700; letter-spacing: .2px; color: #fff; }
.hero p { margin: .25rem 0 0 0; opacity: .88; font-size: .93rem; }
div[data-testid="stMetric"] { background: #f6f8fb; border: 1px solid #e3e8ef; border-radius: 10px; padding: .6rem .9rem; }
div[data-testid="stMetricLabel"] p { font-size: .8rem; color: #52606d; }
div[data-testid="stMetricValue"] { font-size: 1.45rem; color: #12355b; }
.stTabs [data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid #e3e8ef; }
.stTabs [data-baseweb="tab"] { padding: .55rem 1rem; font-weight: 600; }
.card { border: 1px solid #e3e8ef; border-radius: 10px; padding: .8rem 1rem; background: #fff; margin-bottom: .6rem; }
.pill { display: inline-block; padding: .15rem .7rem; border-radius: 999px; font-size: .8rem; font-weight: 600; }
.pill.ok { background: #e3f6ec; color: #157347; } .pill.warn { background: #fff3d6; color: #8a5a00; } .pill.bad { background: #fde4e1; color: #b02a1c; }
.step { color:#52606d; font-size:.85rem; }
</style>
""", unsafe_allow_html=True)
PLOTLY_CFG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "vpp_plot"}}
COL = dict(smr="#2a78d6", pv="#eb6834", wt="#1baf7a", grid="#a9a8a2", unm="#c0392b", ink="#12355b")

# ------------------------------------------------------------------ presets
GENERIC = dict(src="Synthetic demo (no site data)", z_ref=50.0, z_hub=50.0, shear=0.14, v_in=2.5, v_rated=11.0, v_out=25.0,
               tariff_x=1.0, ub_pv=3000.0, ub_wt=1000.0, ub_smr=1000.0, grid_cap=1662.5, r=0.08, voll=120.0,
               smr_fuel=0.9, eens_t=50000.0, N=25, eia=False)
KK = dict(GENERIC, src="Bundled: Kanyakumari campus (1x load)", z_hub=100.0, v_in=2.0, v_rated=8.0, tariff_x=2.5,
          ub_pv=30.0, ub_wt=150.0, ub_smr=30.0, grid_cap=200.0, smr_fuel=1.213, eia=True)
KK20 = dict(KK, src="Bundled: Kanyakumari campus (20x load)", ub_pv=3000.0, ub_wt=6000.0, ub_smr=3000.0, grid_cap=4000.0)
PRESETS = {"Kanyakumari campus (paper settings)": KK,
           "Kanyakumari, 20x load, MW-scale limits": KK20,
           "Generic template": GENERIC}
SRC = ["Bundled: Kanyakumari campus (1x load)", "Bundled: Kanyakumari campus (20x load)", "Upload my CSVs", "Synthetic demo (no site data)"]
EIA = {"PV": (1484, 23.60), "WT": (1712, 34.57), "SMR": (9831, 127.62)}   # USD/kW, fixed O&M USD/kW-yr (EIA); 94.24 INR/USD
FX = 94.24


def apply_preset():
    for k, v in PRESETS[st.session_state["preset"]].items():
        st.session_state[k] = v


if "preset" not in st.session_state:
    st.session_state["preset"] = list(PRESETS)[0]
    apply_preset()


def tech_default(eia):
    t = {k: dict(v) for k, v in B.DEFAULT_TECH.items()}
    if eia:
        for k, (c, fo) in EIA.items():
            t[k]["capex"] = round(c * FX); t[k]["om"] = round(fo / c, 4)
    return t


def smr_class(kw):
    """Descriptive size class of one SMR unit (IAEA: SMR <= 300 MWe; microreactor usually quoted ~1-10 MWe or under 20 MWe)."""
    mw = kw / 1000.0
    if mw <= 0:
        return "none", "warn", "No SMR in the design."
    if mw < 1:
        return "below the usual microreactor range", "warn", (f"{mw:.2f} MWe is under the ~1 MWe that microreactor designs are usually quoted from. "
                                                              "No formal lower bound exists, but a unit this small is not a standard product.")
    if mw <= 10:
        return "microreactor range (about 1-10 MWe)", "ok", f"{mw:.2f} MWe sits inside the 1-10 MWe band usually quoted for microreactors."
    if mw <= 20:
        return "upper microreactor / small SMR", "ok", f"{mw:.2f} MWe is above 10 MWe but under the 20 MWe some agencies use for microreactors."
    if mw <= 300:
        return "small modular reactor (up to 300 MWe)", "ok", f"{mw:.1f} MWe is within the IAEA small-modular-reactor class (up to 300 MWe per unit)."
    return "larger than an SMR", "bad", f"{mw:.0f} MWe exceeds the IAEA SMR ceiling of 300 MWe."


def png_pdf(fig, name, key):
    """Render a matplotlib figure, show it, and offer PNG + PDF downloads."""
    png, pdf = X._render(fig)
    st.image(png, width=760)
    a, b, _ = st.columns([1, 1, 4])
    a.download_button("PNG", png, name + ".png", "image/png", key="p_" + key)
    b.download_button("PDF", pdf, name + ".pdf", "application/pdf", key="f_" + key)
    return png, pdf


# ------------------------------------------------------------------ header
st.markdown("""<div class="hero"><h1>VPP Lifetime Sizing Studio</h1>
<p>Solar PV + wind + micro-SMR + grid import, sized over a 25-year life with load growth, degradation and replacements.
Constant rupees, real discount rate. Every plot and table below can be downloaded.</p></div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar
sb = st.sidebar
sb.markdown("### 1. Case")
sb.selectbox("Start from a preset", list(PRESETS), key="preset", on_change=apply_preset,
             help="Fills every setting below. You can still change any of them.")
sb.selectbox("Data source", SRC, key="src")
f_s = f_w = f_l = None
if st.session_state["src"] == "Upload my CSVs":
    f_s = sb.file_uploader("Solar: timestamp, ghi (W/m2)", type="csv")
    f_w = sb.file_uploader("Wind: timestamp, wind_speed (m/s)", type="csv")
    f_l = sb.file_uploader("Load: timestamp, load_kw", type="csv")

with sb.expander("2. Site and wind turbine"):
    z_ref = st.number_input("Wind measurement height (m)", 1.0, 200.0, key="z_ref")
    z_hub = st.number_input("Hub height (m)", 1.0, 200.0, key="z_hub")
    shear = st.number_input("Shear exponent", 0.0, 0.6, key="shear")
    v_in = st.number_input("Cut-in speed (m/s)", 0.5, 6.0, step=0.1, key="v_in")
    v_rated = st.number_input("Rated speed (m/s)", 5.0, 20.0, step=0.5, key="v_rated")
    v_out = st.number_input("Cut-out speed (m/s)", 15.0, 35.0, step=1.0, key="v_out")
    tariff_x = st.number_input("Grid tariff multiplier (x Rs 5 / 7.5 / 10)", 0.1, 5.0, step=0.1, key="tariff_x")

with sb.expander("3. Capacity limits, grid and economics", expanded=True):
    ub = [st.number_input("Max PV (kWp)", 0.0, 1e7, key="ub_pv"),
          st.number_input("Max wind (kW)", 0.0, 1e7, key="ub_wt"),
          st.number_input("Max SMR (kW)", 0.0, 1e7, key="ub_smr")]
    grid_cap = st.number_input("Grid import cap (kW)", 0.0, 1e7, key="grid_cap")
    r = st.number_input("Real discount rate", 0.0, 0.5, step=0.005, key="r")
    voll = st.number_input("Value of lost load (Rs/kWh)", 0.0, 1000.0, key="voll")
    smr_fuel = st.number_input("SMR fuel + variable O&M (Rs/kWh)", 0.0, 50.0, step=0.001, format="%.3f", key="smr_fuel")
    eens_t = st.number_input("EENS target (kWh/yr)", 0.0, 1e9, step=1000.0, key="eens_t")
    N = st.number_input("Horizon N (years)", 5, 40, key="N")
    nu = st.number_input("Replacement threshold nu", 0.0, 1.0, 0.5, 0.05)
use_h2 = False
ub = ub + [0.0, 0.0, 0.0]
active = tuple(k for k, u in zip(B.TECHS, ub) if u > 0)

with sb.expander("4. Scenarios and lifetime assumptions"):
    gl = st.number_input("Low load growth /yr", 0.0, 0.2, 0.02, 0.005)
    gb = st.number_input("Base load growth /yr", 0.0, 0.2, 0.03, 0.005)
    gh = st.number_input("High load growth /yr", 0.0, 0.2, 0.045, 0.005)
    pg_low = st.number_input("Probability low", 0.0, 1.0, 0.25, 0.05)
    pg_high = st.number_input("Probability high", 0.0, 1.0, 0.25, 0.05)
    pv_p10 = st.number_input("Low-resource PV factor", 0.5, 1.0, 0.96, 0.01)
    wt_p10 = st.number_input("Low-resource wind factor", 0.3, 1.0, 0.90, 0.01)
    st.caption("Resource factors apply only when the data has fewer than 3 full years.")
    g_load = gb
    d_pv = st.number_input("PV degradation /yr", 0.0, 0.05, 0.005, 0.001, format="%.3f")
    d_wt = st.number_input("Wind degradation /yr", 0.0, 0.05, 0.003, 0.001, format="%.3f")
    e_pi = st.number_input("Tariff escalation /yr", -0.05, 0.2, 0.01, 0.005)
    e_f = st.number_input("Fuel escalation /yr", -0.05, 0.2, 0.005, 0.005)
    d_el = d_fc = 0.008; ec_el, ec_fc = -0.04, -0.03
    st.caption("Capital cost table (Rs per kW; O&M as a fraction of capex)")
    tdf = pd.DataFrame(tech_default(st.session_state["eia"])).T.loc[["PV", "WT", "SMR"]]
    tdf.index.name = "tech"
    tdf = st.data_editor(tdf, key="tech_" + st.session_state["preset"] + str(st.session_state["eia"]))

with sb.expander("5. Optimizer and weather years"):
    use_syn = st.checkbox("Synthetic weather years (index method)", value=True)
    n_syn = st.number_input("Synthetic years", 20, 300, 100, 10)
    blk = st.number_input("Block length (days)", 1, 15, 7)
    syn_seed = st.number_input("Weather seed", 0, 10**6, 1)
    scen_mode = st.selectbox("Low-resource factors from", ["auto", "assumed", "data"])
    K = st.number_input("Stress days K", 0, 15, 5)
    W = st.number_input("Stress window W (days)", 0, 10, 5)
    pop = st.number_input("Population", 10, 200, 40)
    gens = st.number_input("Generations", 3, 200, 30)
    seed = st.number_input("Seed", 0, 10**6, 0)
    nver = st.number_input("Designs to verify (8760 h)", 1, 15, 8)

sb.markdown("### 6. Design selection")
rule = sb.radio("Pick the design from the Pareto front by", ["Compromise (closest to ideal point)", "Highest NPV"],
                label_visibility="collapsed",
                help="Compromise scales NPV and worst-year EENS to 0-1 over the feasible designs and takes the one closest to (max NPV, min EENS).")

# ------------------------------------------------------------------ parameters
tech = {k: dict(tdf.loc[k]) for k in ("PV", "WT", "SMR")}
for k in ("EL", "TK", "FC"):
    tech[k] = dict(B.DEFAULT_TECH[k])
for k in tech:
    tech[k]["life"] = int(tech[k]["life"])
p = B.Params(N=int(N), r=r, nu=nu, voll=voll, eens_target=eens_t, grid_cap_kw=grid_cap, g_load=g_load,
             g_cases=[(gl, pg_low), (gb, max(0.0, 1 - pg_low - pg_high)), (gh, pg_high)],
             pv_p10=pv_p10, wt_p10=wt_p10, active=active, smr_fuel=smr_fuel,
             d_pv=d_pv, d_wt=d_wt, d_el=d_el, d_fc=d_fc, e_tariff=e_pi, e_fuel=e_f,
             eps_capex=dict(PV=0, WT=0, SMR=0, EL=ec_el, TK=0, FC=ec_fc), z_ref=z_ref, z_hub=z_hub,
             shear=shear, tech=tech, v_in=v_in, v_rated=v_rated, v_out=v_out,
             tariff=B.default_tariff() * tariff_x)
settings = {"Preset": st.session_state["preset"], "Data source": st.session_state["src"],
            "Wind measurement / hub height (m)": f"{z_ref} / {z_hub}", "Shear exponent": shear,
            "Turbine cut-in / rated / cut-out (m/s)": f"{v_in} / {v_rated} / {v_out}", "Grid tariff multiplier": tariff_x,
            "Max PV / wind / SMR (kW)": f"{ub[0]} / {ub[1]} / {ub[2]}", "Grid import cap (kW)": grid_cap,
            "Real discount rate": r, "VoLL (Rs/kWh)": voll, "SMR fuel + variable O&M (Rs/kWh)": smr_fuel,
            "EENS target (kWh/yr)": eens_t, "Horizon N (years)": int(N), "Replacement threshold nu": nu,
            "Load growth low / base / high": f"{gl} / {gb} / {gh}",
            "Probability low / base / high": f"{pg_low} / {max(0.0, 1 - pg_low - pg_high)} / {pg_high}",
            "Low-resource PV / wind factor": f"{pv_p10} / {wt_p10}", "PV / wind degradation per yr": f"{d_pv} / {d_wt}",
            "Tariff / fuel escalation per yr": f"{e_pi} / {e_f}",
            "Synthetic weather years": f"{use_syn}, n={n_syn}, block={blk}, seed={syn_seed}",
            "Low-resource factors from": scen_mode, "Stress days K / window W": f"{K} / {W}",
            "NSGA-II population / generations / seed": f"{pop} / {gens} / {seed}", "Designs to verify (8760 h)": nver,
            "Selection rule": rule}


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_bundled(tag):
    ld = "load_x20.csv" if tag == "x20" else "load.csv"
    return B.align_inputs(B.load_series(os.path.join(DATA, "solar.csv"), "ghi"), B.load_series(os.path.join(DATA, "wind.csv"), "wind_speed"),
                          B.load_series(os.path.join(DATA, ld), "load_kw"))


try:
    src = st.session_state["src"]
    if src.startswith("Bundled"):
        df, info = load_bundled("x20" if "20x" in src else "x1")
        st.success(f"{src.replace('Bundled: ', '')}: {info['n_days']} days, {info['start']} to {info['end']}.")
    elif src == "Upload my CSVs":
        if not (f_s and f_w and f_l):
            st.info("Upload the solar, wind and load CSVs in the sidebar, or pick a bundled case.")
            st.stop()
        df, info = B.align_inputs(B.load_series(f_s, "ghi"), B.load_series(f_w, "wind_speed"), B.load_series(f_l, "load_kw"))
        st.success(f"Using your CSVs: {info['n_days']} days, {info['start']} to {info['end']}.")
    else:
        df = B.synthetic_year()
        st.warning("SYNTHETIC demo data: results are not for any real site.")
except Exception as e:
    st.error(f"CSV problem: {e}")
    st.stop()

ref = (0.5 * ub[0], 0.5 * ub[1])


@st.cache_data(show_spinner="Building synthetic weather years and representative days...")
def get_bank(df, p_repr, _p, ref_pv, ref_wt, K, W, use_syn, n_syn, blk, syn_seed, scen_mode):
    pool = B.synth_pool(df, _p, int(n_syn), int(syn_seed), int(blk)) if use_syn else None
    return B.build_bank(df, _p, ref_pv, ref_wt, K=K, W=W, pool=pool, scen_mode=scen_mode)


bank = get_bank(df, repr(p), p, ref[0], ref[1], int(K), int(W), use_syn, int(n_syn), int(blk), int(syn_seed), scen_mode)
ctx = B.Ctx(bank, p)
sched = ctx.sched
peak25 = float(df.load_kw.max()) * (1 + gh) ** (int(N) - 1)
firm_cap = grid_cap + ub[2] * p.smr_avail

tabs = st.tabs(["Data", "Optimize", "Design", "Reliability", "Dispatch", "Verification", "Sensitivity", "Downloads"])

# ------------------------------------------------------------------ Data
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recorded days", bank.real_days)
    c2.metric("Peak load, year 1", f"{df.load_kw.max():,.0f} kW")
    c3.metric("Peak load, year 25 (high growth)", f"{peak25:,.0f} kW")
    c4.metric("Grid cap + SMR limit", f"{firm_cap:,.0f} kW")
    if firm_cap >= peak25:
        st.info("Grid cap plus the SMR limit exceeds the year-25 peak load, so firm supply can always cover the load and the "
                "reliability objective will show little or no trade-off. Lower the grid cap or SMR limit to explore it.")
    d = df[["load_kw"]].resample("D").mean()
    fg = go.Figure(go.Scatter(x=d.index, y=d.load_kw, line=dict(color=COL["ink"]), name="Daily mean load"))
    fg.update_layout(height=300, yaxis_title="Load (kW)", margin=dict(l=10, r=10, t=30, b=10), title="Daily mean load")
    st.plotly_chart(fg, width="stretch", config=PLOTLY_CFG)
    with st.expander("Input profiles, typical days and stress days"):
        st.info("Low-resource scenario: " + bank.scen_source)
        if bank.syn_yr_pv is not None:
            h1 = go.Figure()
            h1.add_histogram(x=bank.syn_yr_pv / bank.syn_yr_pv.mean(), name="PV", opacity=0.6, nbinsx=25)
            h1.add_histogram(x=bank.syn_yr_wt / max(bank.syn_yr_wt.mean(), 1e-9), name="Wind", opacity=0.6, nbinsx=25)
            h1.update_layout(barmode="overlay", height=280, xaxis_title="Yearly yield / average year", yaxis_title="Synthetic years")
            st.plotly_chart(h1, width="stretch", config=PLOTLY_CFG)
        st.dataframe(B.index_summary(df, p), width="stretch")
        st.write("Typical days"); st.dataframe(bank.info_t, width="stretch")
        st.write("Stress days"); st.dataframe(bank.info_s, width="stretch")
        if bank.info_w:
            st.write("Stress window", bank.info_w)

# ------------------------------------------------------------------ Optimize
with tabs[1]:
    st.markdown("**Objectives:** maximise NPV and minimise worst-year EENS, with EENS at or below the target in every critical year.")
    run_sig = repr(p) + repr(ub) + f"{pop},{gens},{seed},{K},{W},{n_syn},{blk},{syn_seed},{scen_mode},{use_syn}"
    if st.button("Run NSGA-II", type="primary"):
        bar = st.progress(0.0, text="Optimizing...")
        res = B.run_nsga2(ctx, [0] * 6, ub, int(pop), int(gens), int(seed),
                          progress_cb=lambda g, n: bar.progress(g / n, text=f"Generation {g} of {n}"))
        bar.empty()
        st.session_state["res"] = res; st.session_state["res_sig"] = run_sig
        st.session_state.pop("bundle", None)
    res = st.session_state.get("res")
    if not res:
        st.info("Press Run NSGA-II. The Pareto front appears here and can be downloaded as PNG or PDF.")
    else:
        if st.session_state.get("res_sig") != run_sig:
            st.warning("Settings changed since this run. Press Run NSGA-II again to refresh the results.")
        i, ok = B.select_compromise(res) if rule.startswith("Compromise") else B.select_recommended(res)
        i_max = B.select_recommended(res)[0]
        feas = res["v"] <= 1e-12
        a, b, c, d_ = st.columns(4)
        a.metric("Designs on the front", len(res["F"]))
        a.caption(f"{int(feas.sum())} meet the EENS target")
        b.metric("Selected NPV", f"Rs {-res['F'][i, 0] / 1e6:,.1f} M")
        c.metric("Selected worst-year EENS", f"{res['F'][i, 1]:,.2f} kWh")
        d_.metric("Selected SMR", f"{res['X'][i][2] / 1000:,.2f} MWe")
        st.markdown("##### Pareto front")
        o1, o2 = st.columns([1, 1])
        stretch = o1.checkbox("Draw the EENS axis out to the target", value=False,
                              help="Stretches the worst-year EENS axis to the EENS target so the whole allowed range is visible.")
        fig = X.fig_pareto(res, i, stretch_to=p.eens_target if stretch else None, i_maxnpv=i_max,
                           rule_label="Selected design" + (" (compromise)" if rule.startswith("Comp") else " (highest NPV)"))
        X._style()
        png_pdf(fig, "pareto_front", "par")
        P = pd.DataFrame(res["X"][:, :3], columns=[B.TECH_LABELS[k] for k in ("PV", "WT", "SMR")])
        P["NPV (Rs million)"] = -res["F"][:, 0] / 1e6; P["Worst-year EENS (kWh)"] = res["F"][:, 1]
        P["Meets target"] = feas; P["Selected"] = np.arange(len(P)) == i
        st.dataframe(P.round(2), width="stretch")
        st.download_button("Pareto designs (CSV)", P.to_csv(index=False), "pareto_designs.csv", "text/csv")
        with st.expander("Interactive Pareto plot and convergence"):
            fg = go.Figure()
            for flag, nm, col in ((True, "Feasible", COL["smr"]), (False, "Violates EENS target", "#b0b0ab")):
                q = P[P["Meets target"] == flag]
                if len(q):
                    fg.add_scatter(x=q["Worst-year EENS (kWh)"], y=q["NPV (Rs million)"], mode="markers", name=nm,
                                   marker=dict(color=col, size=9), text=q[B.TECH_LABELS["SMR"]].round(0).astype(str) + " kW SMR")
            fg.add_scatter(x=[P["Worst-year EENS (kWh)"][i]], y=[P["NPV (Rs million)"][i]], mode="markers", name="Selected",
                           marker=dict(color=COL["pv"], size=15, line=dict(color="black", width=1.5)))
            fg.update_layout(height=360, xaxis_title="Worst-year EENS (kWh)", yaxis_title="NPV (Rs million)")
            st.plotly_chart(fg, width="stretch", config=PLOTLY_CFG)
            h = pd.DataFrame(res["history"]).set_index("gen")
            st.line_chart(h["best_npv"])

res = st.session_state.get("res")
if not res:
    for t in tabs[2:]:
        with t:
            st.info("Run the optimization first (Optimize tab).")
    st.stop()

i, ok = B.select_compromise(res) if rule.startswith("Compromise") else B.select_recommended(res)
x = res["X"][i]
rep = B.full_report(x, bank, p)
ib = rep["i_base"]
e = rep["econ"][ib]
ser = rep["ser"]

# ------------------------------------------------------------------ Design
with tabs[2]:
    if not ok:
        st.error("No design meets the EENS target. Showing the least-violating design.")
    cl, cc, cm_ = st.columns([1.1, 1.2, 1.2])
    with cl:
        st.markdown("##### Installed capacity")
        cap = pd.DataFrame({"Capacity": [x[0], x[1], x[2], grid_cap]},
                           index=["Solar PV (kWp)", "Wind (kW)", "Micro-SMR (kW)", "Grid import cap (kW)"])
        st.dataframe(cap.round(1), width="stretch")
        label, cls, note = smr_class(x[2])
        st.markdown(f"**SMR size class:** <span class='pill {cls}'>{label}</span>", unsafe_allow_html=True)
        st.caption(note + " Descriptive bands only; there is no IEEE or IAEA formal lower bound.")
    with cc:
        st.markdown("##### Economics (base scenario)")
        a, b = st.columns(2)
        a.metric("NPV", f"Rs {e['npv'] / 1e6:,.1f} M")
        b.metric("Initial investment", f"Rs {e['I0'] / 1e6:,.1f} M")
        a.metric("System LCOE (Rs/kWh)", f"{e['lcoe_sys']:.2f}")
        b.metric("Grid-only LCOE (Rs/kWh)", f"{e['lcoe_grid']:.2f}")
        a.metric("Payback", f"{e['payback']:.1f} yr" if np.isfinite(e["payback"]) else "none")
        b.metric("IRR", f"{e['irr'] * 100:.1f}%" if np.isfinite(e["irr"]) else "none")
    with cm_:
        st.markdown("##### Is the load met?")
        unm_worst = float(ser["unm"].max())
        yr = lambda k, t: float(ser[k][ib][t])
        load1, load25 = yr("load", 0), yr("load", -1)
        pk = df.load_kw.max() * rep["ctx"].load_scale[:, -1]
        st.metric("Worst-year unserved energy", f"{unm_worst:,.2f} kWh")
        st.metric("Firm supply vs year-25 peak (high growth)", f"{grid_cap + x[2]:,.0f} vs {pk.max():,.0f} kW")
        if grid_cap + x[2] >= pk.max():
            st.markdown("<span class='pill ok'>Grid + SMR can cover the peak in every scenario</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='pill warn'>Firm supply is below the peak; solar and wind must cover the gap</span>", unsafe_allow_html=True)
    st.markdown("##### Where the energy comes from")
    mix = pd.DataFrame({"Year": [1, int(N)], "SMR": [100 * yr("smr_used", 0) / load1, 100 * yr("smr_used", -1) / load25],
                        "Solar": [100 * yr("pv_used", 0) / load1, 100 * yr("pv_used", -1) / load25],
                        "Wind": [100 * yr("wt_used", 0) / load1, 100 * yr("wt_used", -1) / load25],
                        "Grid import": [100 * yr("grid", 0) / load1, 100 * yr("grid", -1) / load25]}).set_index("Year")
    cA, cB = st.columns([1, 1])
    with cA:
        st.dataframe(mix.round(1).rename(columns=lambda c: c + " (%)"), width="stretch")
        st.caption(f"Load: {load1 / 1e3:,.0f} MWh in year 1, {load25 / 1e3:,.0f} MWh in year {int(N)}.")
    with cB:
        yrs_ = np.arange(1, p.N + 1)
        fm = go.Figure()
        for key, nm, colr in (("smr_used", "SMR", COL["smr"]), ("pv_used", "Solar", COL["pv"]), ("wt_used", "Wind", COL["wt"]), ("grid", "Grid import", COL["grid"])):
            fm.add_scatter(x=yrs_, y=100 * ser[key][ib] / ser["load"][ib], name=nm, stackgroup="one", line=dict(width=0.5, color=colr))
        fm.update_layout(height=280, yaxis_title="% of annual load", xaxis_title="Year", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fm, width="stretch", config=PLOTLY_CFG)
    f1 = go.Figure(); yy = np.arange(0, p.N + 1)
    f1.add_bar(x=yy, y=e["cf"] / 1e6, name="Cash flow", marker_color="#9db8d6")
    f1.add_scatter(x=yy, y=e["cum_dcf"] / 1e6, name="Cumulative discounted", line=dict(color=COL["smr"], width=3))
    f1.update_layout(yaxis_title="Rs million", xaxis_title="Year", height=330, title="Cash flow and cumulative discounted saving")
    st.plotly_chart(f1, width="stretch", config=PLOTLY_CFG)
    if "lcoe_k" in e:
        with st.expander("Per-technology cost per kWh"):
            st.dataframe(pd.Series(e["lcoe_k"], name="Rs/kWh").round(2).to_frame())

# ------------------------------------------------------------------ Reliability
with tabs[3]:
    ser_all = ser["unm"]; yrs = np.arange(1, p.N + 1)
    f2 = go.Figure()
    for si in range(ser_all.shape[0]):
        f2.add_scatter(x=yrs, y=ser_all[si], name=ctx.combos[si]["name"], line=dict(width=3 if si == ib else 1))
    far = p.eens_target > 5 * max(float(ser_all.max()), 1e-9)
    if not far:
        f2.add_hline(y=p.eens_target, line_dash="dash", annotation_text="target")
    for t in sched["T_crit"]:
        f2.add_vline(x=t, line_dash="dot")
    f2.update_layout(xaxis_title="Year", yaxis_title="Unserved energy (kWh/yr)", height=380)
    st.plotly_chart(f2, width="stretch", config=PLOTLY_CFG)
    if far:
        st.caption(f"The EENS target ({p.eens_target:,.0f} kWh/yr) is far above these values and is not drawn.")
    chk = B.check_all_years(x, bank, p)
    st.write("Worst of all years equals the worst critical year:", "yes" if chk["holds"] else "NO")

# ------------------------------------------------------------------ Dispatch
with tabs[4]:
    cy, ck = st.columns(2)
    yr_ = cy.slider("Year", 1, p.N, 1)
    dd = B.day_dispatch(x, bank, p, yr_)
    kind = ck.selectbox("Block", list(dd.keys()), format_func=lambda k: {"typ": "Typical days", "str": "Stress days", "win": "Stress window (5 days)"}.get(k, k))
    n = dd[kind]["L"].shape[0]
    k = st.slider("Day index", 0, n - 1, 0) if n > 1 else 0
    d_ = dd[kind]
    fd = go.Figure()
    for key, nm, colr in (("smr", "SMR", COL["smr"]), ("pv", "Solar", COL["pv"]), ("wt", "Wind", COL["wt"]), ("g", "Grid import", COL["grid"]), ("u", "Unserved", COL["unm"])):
        fd.add_bar(x=np.arange(d_["L"].shape[1]), y=d_[key][k], name=nm, marker_color=colr)
    fd.add_scatter(x=np.arange(d_["L"].shape[1]), y=d_["L"][k], name="Load", line=dict(color="black", width=2))
    fd.update_layout(barmode="stack", height=400, xaxis_title="Hour", yaxis_title="kW")
    st.plotly_chart(fd, width="stretch", config=PLOTLY_CFG)

# ------------------------------------------------------------------ Verification
with tabs[5]:
    st.write("Chronological 8,760-hour check of the designs on the Pareto front (highest-NPV first).")
    order = np.argsort(res["F"][:, 0])[: int(nver)]
    rows = []
    for j in order:
        v = B.verify_design(res["X"][j], ctx)
        rows.append({"PV (kWp)": round(res["X"][j][0], 1), "Wind (kW)": round(res["X"][j][1], 1), "SMR (kW)": round(res["X"][j][2], 1),
                     "NPV screening (Rs M)": round(-res["F"][j, 0] / 1e6, 2), "NPV 8760 h (Rs M)": round(v["npv"] / 1e6, 2),
                     "EENS 8760 h (kWh)": round(v["eens_worst"], 2),
                     "Verdict": "feasible" if v["passed"] and v["npv"] > 0 else "fails"})
    st.caption(f"Verification year: {ctx.bank.ver['label']}")
    vt = pd.DataFrame(rows)
    st.dataframe(vt, width="stretch")
    st.download_button("Verification table (CSV)", vt.to_csv(index=False), "verification_8760.csv", "text/csv")

# ------------------------------------------------------------------ Sensitivity
with tabs[6]:
    skey = repr(p) + repr(tuple(np.round(x, 6)))
    if st.session_state.get("sens_key") != skey:
        st.session_state["sens_key"] = skey
        with st.spinner("Running sensitivity cases..."):
            st.session_state["sens"] = X.run_sensitivity(x, bank, p)
    sdf = st.session_state["sens"]
    base_npv = sdf["npv_base"].iloc[0]
    fs = go.Figure()
    fs.add_bar(y=sdf["case"], x=(sdf["npv_low"] - base_npv) / 1e6, orientation="h", name="First value", marker_color="#2a78d6")
    fs.add_bar(y=sdf["case"], x=(sdf["npv_high"] - base_npv) / 1e6, orientation="h", name="Second value", marker_color="#eb6834")
    fs.update_layout(barmode="overlay", xaxis_title="Change in NPV (Rs million)", height=440)
    st.plotly_chart(fs, width="stretch", config=PLOTLY_CFG)
    st.dataframe((sdf.set_index("case") / 1e6).round(2).rename(columns=lambda c: c + " (Rs million)"), width="stretch")

# ------------------------------------------------------------------ Downloads
with tabs[7]:
    st.write("Press the button once after the optimization. All figures (PNG and PDF) and the Excel workbook then stay available.")
    sig = repr(p) + repr(tuple(np.round(x, 6))) + str(len(res["history"])) + str(int(nver)) + str(len(df)) + rule
    if st.button("Prepare figures and Excel workbook", type="primary"):
        with st.spinner("Building figures and workbook (about a minute)..."):
            st.session_state["bundle"] = X.build_bundle(df, bank, p, ctx, res, i, x, rep, np.array(ub, float), settings,
                                                        tdf, int(nver), sdf, ok)
            st.session_state["bundle_sig"] = sig
    bd = st.session_state.get("bundle")
    if bd is None:
        st.info("Not prepared yet.")
    else:
        if st.session_state.get("bundle_sig") != sig:
            st.warning("Settings or results changed since these files were prepared. Press the button again to refresh them.")
        c1, c2, c3 = st.columns(3)
        c1.download_button("Results workbook (.xlsx)", bd["xlsx"], "vpp_sizing_results.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
        c2.download_button("All figures (PNG, zip)", bd["zip_png"], "vpp_figures_png.zip", "application/zip")
        c3.download_button("All figures (PDF, zip)", bd["zip_pdf"], "vpp_figures_pdf.zip", "application/zip")
        for name, (png, pdf) in bd["figs"].items():
            with st.expander(name.split("_", 1)[1].replace("_", " ").capitalize(), expanded=name.startswith("06")):
                st.image(png, width=720)
                a, b, _ = st.columns([1, 1, 4])
                a.download_button("PNG", png, name + ".png", "image/png", key="png" + name)
                b.download_button("PDF", pdf, name + ".pdf", "application/pdf", key="pdf" + name)
