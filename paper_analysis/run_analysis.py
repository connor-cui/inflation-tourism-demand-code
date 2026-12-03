"""Reproducible statistics for 'Inflation, Labor Markets, Income, and Tourism Demand'.

Usage: python3 run_analysis.py <csv_dir> <out_dir>
Reads the CSV files from the project's data repository and writes results tables (CSV/markdown)
and figures to <out_dir>. Uses only numpy, pandas, scipy, matplotlib.
"""
import sys, json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC, OUT = sys.argv[1], sys.argv[2]
R = {}  # results collected for the paper

# ---------------------------------------------------------------- helpers
def te_series(fn):
    d = pd.read_csv(f"{SRC}/{fn}")
    d["date"] = pd.to_datetime(d["DateTime"]).dt.to_period("M")
    return d.set_index("date")["Value"].astype(float).sort_index()

def ols(y, X, hac_lags=None, cluster=None, t_index=None):
    """OLS with classical, Newey-West (HAC) or cluster-robust SEs. X includes constant.
    For HAC, t_index (monthly periods) makes the lag-l cross products pair only observations
    exactly l months apart, so excluded months (e.g. the pandemic window) are not treated as adjacent."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    if hac_lags is not None:
        S = (X * e[:, None]).T @ (X * e[:, None])
        u = X * e[:, None]
        if t_index is not None:
            m = np.array([p.ordinal for p in t_index]); pos = {v: i for i, v in enumerate(m)}
        for l in range(1, hac_lags + 1):
            w = 1 - l / (hac_lags + 1)  # Bartlett kernel
            if t_index is None:
                G = u[l:].T @ u[:-l]
            else:
                pairs = [(i, pos[v - l]) for i, v in enumerate(m) if (v - l) in pos]
                G = sum((np.outer(u[i], u[j]) for i, j in pairs), np.zeros((k, k)))
            S += w * (G + G.T)
        V = XtX_inv @ S @ XtX_inv
    elif cluster is not None:
        S = np.zeros((k, k)); g = np.asarray(cluster)
        G_ = np.unique(g)
        for c in G_:
            m = g == c; u = X[m].T @ e[m]; S += np.outer(u, u)
        nc = len(G_)
        V = XtX_inv @ S @ XtX_inv * (nc / (nc - 1)) * ((n - 1) / (n - k))
    else:
        V = XtX_inv * (e @ e) / (n - k)
    se = np.sqrt(np.diag(V))
    t = b / se
    df = (len(np.unique(cluster)) - 1) if cluster is not None else n - k
    p = 2 * stats.t.sf(np.abs(t), df)
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return dict(b=b, se=se, t=t, p=p, r2=r2, n=n)

COVID = (pd.Period("2020-03", "M"), pd.Period("2022-12", "M"))
def drop_covid(s):
    return s[(s.index < COVID[0]) | (s.index > COVID[1])]

# ---------------------------------------------------------------- monthly series
us_cpi = te_series("US_Monthly_CPI.csv")
us_arr = te_series("US_Monthly_Inbound_Tourists.csv")
ar_cpi = te_series("Argentina_Monthly_CPI.csv")
ar_arr = te_series("Argentina_Monthly_Inbound_Tourists.csv")
in_arr = te_series("India_Monthly_Inbound_Tourists.csv")
# Data-quality fix: Dec 2023 is recorded as 101,914, an order of magnitude below adjacent months
# (Nov 2023 948,631; Dec 2024 1,060,621). The Ministry of Tourism reports 1,101,914 for that month (Monthly Tourism Statistics, December 2024).
in_arr.loc[pd.Period("2023-12", "M")] = 1101914.0

h = pd.read_csv(f"{SRC}/US_Monthly_Hotel_Price_Index.csv")
hotel = pd.Series(h.iloc[:, 1].astype(float).values,
                  index=pd.to_datetime(h.iloc[:, 0]).dt.to_period("M"))

f = pd.read_csv(f"{SRC}/US_Monthly_Food_Price_Index.csv", header=None, skiprows=12)
f = f.iloc[:, :13]; f.columns = ["Year"] + list(range(1, 13))
f = f[pd.to_numeric(f["Year"], errors="coerce").notna()]
food = f.melt(id_vars="Year", var_name="m", value_name="v").dropna()
food = pd.Series(food["v"].astype(float).values,
                 index=pd.PeriodIndex([pd.Period(year=int(y), month=int(m), freq="M")
                                       for y, m in zip(food["Year"], food["m"])])).sort_index()

ic = pd.read_csv(f"{SRC}/India_Monthly_CPI.csv")
cols = [c for c in ic.columns if len(c) == 8 and c[4:6] == "-M"]
in_cpi = pd.Series(pd.to_numeric(ic.loc[0, cols], errors="coerce").values,
                   index=pd.PeriodIndex([pd.Period(f"{c[:4]}-{c[6:]}", "M") for c in cols])).dropna()

yoy = lambda s: (s / s.shift(12, freq="M").reindex(s.index) - 1) * 100

# ---- descriptive checks of the paper's numbers
def year_mean(s, y): return s[s.index.year == y].mean(), int((s.index.year == y).sum())
desc = {}
for name, s, ys in [("US arrivals", us_arr, [2023, 2024, 2025]),
                    ("Argentina arrivals", ar_arr, [2023, 2024, 2025]),
                    ("India arrivals", in_arr, [2023, 2024, 2025])]:
    desc[name] = {y: year_mean(s, y) for y in ys}
# matched months for US (2025 may be incomplete)
m25 = us_arr[us_arr.index.year == 2025].index.month
us24m = us_arr[(us_arr.index.year == 2024) & us_arr.index.month.isin(m25)].mean()
us25m = us_arr[us_arr.index.year == 2025].mean()
desc["US matched months"] = dict(months=list(map(int, m25)), mean2024=us24m, mean2025=us25m,
                                 pct=(us25m / us24m - 1) * 100)
# Table 3 compares July-August with the other months available in both years (2025 data end in November)
for y in [2024, 2025]:
    s = us_arr[(us_arr.index.year == y) & us_arr.index.month.isin(m25)]
    pk = s[s.index.month.isin([7, 8])].mean(); ot = s[~s.index.month.isin([7, 8])].mean()
    desc[f"US seasonal {y}"] = dict(peak=pk, other=ot, pct=(pk / ot - 1) * 100)

# inflation rates
def annual_infl(s, y):
    a = s[s.index.year == y].mean(); b = s[s.index.year == y - 1].mean()
    dd = s.get(pd.Period(f"{y}-12", "M")); dp = s.get(pd.Period(f"{y-1}-12", "M"))
    return dict(avg=(a / b - 1) * 100, dec=(dd / dp - 1) * 100 if dd and dp else None)
infl = {}
for name, s, ys in [("US CPI", us_cpi, [2023, 2024, 2025]), ("US hotel PPI", hotel, [2023, 2024, 2025]),
                    ("US food CPI", food, [2023, 2024, 2025]), ("Argentina CPI", ar_cpi, [2023, 2024, 2025]),
                    ("India CPI", in_cpi, [2023, 2024, 2025])]:
    infl[name] = {y: annual_infl(s, y) for y in ys}
R["descriptives"] = desc; R["inflation"] = infl

# hotel seasonality: average month-over-month change by calendar month, 2010-2019 & 2023-2025
hm = (hotel.pct_change() * 100)
hm = hm[((hm.index.year >= 2010) & (hm.index.year <= 2019)) | ((hm.index.year >= 2023) & (hm.index.year <= 2025))]
R["hotel_mom_by_month"] = hm.groupby(hm.index.month).mean().round(2).to_dict()

# ---- Test 1: does inflation predict arrivals growth? YoY arrivals growth on YoY inflation (+12m lag)
tests = []
for cname, arr, cpi in [("United States", us_arr, us_cpi), ("Argentina", ar_arr, ar_cpi), ("India", in_arr, in_cpi)]:
    ga = yoy(arr); pi = yoy(cpi)
    df = pd.concat({"ga": ga, "pi": pi, "pi_l12": pi.shift(12, freq="M").reindex(pi.index)}, axis=1)
    df = drop_covid(df).dropna()
    # also exclude the 12 months after the COVID window, whose YoY base is pandemic-depressed
    df = df[~((df.index >= pd.Period("2023-01", "M")) & (df.index <= pd.Period("2023-12", "M")))]
    for spec, xs in [("contemporaneous", ["pi"]), ("12-month lag", ["pi_l12"])]:
        X = np.column_stack([np.ones(len(df))] + [df[x] for x in xs])
        o = ols(df["ga"], X, hac_lags=12, t_index=df.index)
        r = stats.pearsonr(df[xs[0]], df["ga"])
        tests.append(dict(country=cname, spec=spec, start=str(df.index.min()), end=str(df.index.max()),
                          n=o["n"], slope=o["b"][1], se=o["se"][1], p=o["p"][1], r=r.statistic, r2=o["r2"]))
R["inflation_tests"] = tests
# Argentina same-month model on every month with same-month data (no 12-month-lag restriction), for the Table 4 note
_d = pd.concat({"ga": yoy(ar_arr), "pi": yoy(ar_cpi)}, axis=1)
_d = drop_covid(_d).dropna()
_d = _d[~((_d.index >= pd.Period("2023-01", "M")) & (_d.index <= pd.Period("2023-12", "M")))]
_o = ols(_d["ga"], np.column_stack([np.ones(len(_d)), _d["pi"]]), hac_lags=12, t_index=_d.index)
R["argentina_same_month_all_months"] = dict(n=_o["n"], slope=_o["b"][1], se=_o["se"][1], p=_o["p"][1])

# Levels-on-levels illustration of spurious correlation (US 2024-2025 monthly, the paper's window)
w = pd.concat({"a": us_arr, "c": us_cpi}, axis=1).dropna()
w = w[w.index.year.isin([2024, 2025])]
R["us_levels_corr_2024_25"] = dict(r=stats.pearsonr(w.a, w.c).statistic, n=len(w))
# seasonally-adjusted check: compare same month YoY 2025 vs 2024
ga25 = yoy(us_arr)[us_arr.index.year == 2025]
R["us_yoy_2025_by_month"] = {int(k.month): round(v, 1) for k, v in ga25.items()}

# Argentina exchange-rate proxy is not in the data; record CPI path
R["ar_monthly_infl"] = {str(k): round(v, 1) for k, v in (ar_cpi.pct_change() * 100)
                        [(ar_cpi.index >= pd.Period("2023-06", "M"))].items()}

# ---------------------------------------------------------------- annual panel
out = pd.read_csv(f"{SRC}/Yearly_Outbound_Tourists.csv", encoding="latin1")
out = out.rename(columns={"reporter_area_label": "country", "value": "trips_k"})[["country", "year", "trips_k"]]
un = pd.read_csv(f"{SRC}/Yearly_Unemployment_Rates.csv", encoding="latin1")
un = un.rename(columns={un.columns[0]: "country"}).melt(id_vars="country", var_name="year", value_name="u")
un["year"] = pd.to_numeric(un["year"], errors="coerce"); un["u"] = pd.to_numeric(un["u"], errors="coerce")
inc = pd.read_csv(f"{SRC}/Yearly_Disposable_Income.csv", encoding="latin1")
inc = inc.rename(columns={"Reference area": "country", "TIME_PERIOD": "year", "OBS_VALUE": "inc"})[["country", "year", "inc"]]
for d in (out, un, inc):
    d["country"] = d["country"].astype(str).str.strip()
    d["year"] = pd.to_numeric(d["year"], errors="coerce")
# deflate nominal PPP income with US CPI annual average (PPP dollars are US-dollar denominated)
cpi_a = us_cpi.groupby(us_cpi.index.year).mean(); base = cpi_a.loc[2015]
inc["inc_real"] = inc.apply(lambda r: r["inc"] * base / cpi_a.get(r["year"], np.nan), axis=1)

def panel(df, xvar, countries, logx):
    df = df[df.country.isin(countries) & ~df.year.isin([2020, 2021])].dropna().copy()
    df["ly"] = np.log(df["trips_k"])
    df["x"] = np.log(df[xvar]) if logx else df[xvar]
    rows = []
    for c, g in df.groupby("country"):
        g = g.sort_values("year")
        o = ols(g["trips_k"], np.column_stack([np.ones(len(g)), g[xvar]]))
        ol = ols(g["ly"], np.column_stack([np.ones(len(g)), g["x"]]))
        ot = ols(g["ly"], np.column_stack([np.ones(len(g)), g["x"], g["year"] - 2010]))
        dg0 = g.set_index("year")[["ly", "x"]].sort_index()
        dg = dg0.diff()
        gap = dg0.index.to_series().diff()
        dg = dg[gap == 1].dropna()  # keep only consecutive-year changes
        od = ols(dg["ly"], np.column_stack([np.ones(len(dg)), dg["x"]])) if len(dg) > 3 else None
        rows.append(dict(country=c, years=f"{int(g.year.min())}-{int(g.year.max())}", n=len(g),
                         slope_level=o["b"][1], p_level=o["p"][1], r2_level=o["r2"],
                         semi_or_elast=ol["b"][1], p_log=ol["p"][1],
                         trend_ctrl=ot["b"][1], p_trend=ot["p"][1],
                         first_diff=(od["b"][1] if od else np.nan), p_fd=(od["p"][1] if od else np.nan)))
    # pooled two-way fixed effects (country + year), cluster SE by country
    cs = sorted(df.country.unique()); ys = sorted(df.year.unique())
    X = [np.ones(len(df)), df["x"].values]
    X += [(df.country == c).astype(float).values for c in cs[1:]]
    X1 = np.column_stack(X)
    fe = ols(df["ly"], X1, cluster=df["country"].values)
    X2 = np.column_stack(X + [(df.year == y).astype(float).values for y in ys[1:]])
    fe2 = ols(df["ly"], X2, cluster=df["country"].values)
    return pd.DataFrame(rows), dict(oneway=(fe["b"][1], fe["se"][1], fe["p"][1], fe["n"]),
                                    twoway=(fe2["b"][1], fe2["se"][1], fe2["p"][1], fe2["n"]))

U_C = ["Morocco", "Bulgaria", "Kazakhstan", "Azerbaijan", "Philippines", "Malta"]
I_C = ["Austria", "Belgium", "Brazil", "Colombia", "France", "Luxembourg", "Slovenia"]
pu, fu = panel(out.merge(un, on=["country", "year"]), "u", U_C, logx=False)
pi_, fi = panel(out.merge(inc, on=["country", "year"]), "inc_real", I_C, logx=True)
pu.to_csv(f"{OUT}/table_unemployment.csv", index=False); pi_.to_csv(f"{OUT}/table_income.csv", index=False)
R["unemp_fe"] = fu; R["income_fe"] = fi

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (cname, arr, cpi) in zip(axs, [("United States", us_arr, us_cpi), ("Argentina", ar_arr, ar_cpi), ("India", in_arr, in_cpi)]):
    d = pd.concat({"ga": yoy(arr), "pi": yoy(cpi)}, axis=1)
    d = d[d.index >= pd.Period("2010-01", "M")]
    t = d.index.to_timestamp()
    ax.plot(t, d["ga"], color="#2f5d8a", lw=1, label="Arrivals, YoY %")
    ax2 = ax.twinx(); ax2.plot(t, d["pi"], color="#b5512b", lw=1.2, label="CPI inflation, YoY %")
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2022-12-31"), color="0.9")
    ax.set_title(cname); ax.set_ylim(-100, 150) if cname != "Argentina" else ax.set_ylim(-100, 200)
    ax.set_ylabel("Arrivals growth (%)", color="#2f5d8a"); ax2.set_ylabel("Inflation (%)", color="#b5512b")
plt.close(fig)

json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=lambda x: float(x) if np.isscalar(x) else str(x))
print(json.dumps(R, indent=1, default=lambda x: round(float(x), 4) if np.isscalar(x) else str(x)))
print(pu.round(4).to_string()); print(pi_.round(4).to_string())

# ---------------------------------------------------------------- publication figures
PAL = ["#2f5d8a", "#b5512b", "#4f8a3c", "#7a4f9a", "#c99a2e", "#3d8c8c", "#8a3d5d"]
def save(fig, name): fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=300); plt.close(fig)

# Fig 1: US price inflation by component
fig, ax = plt.subplots(figsize=(7, 3.4))
for s, lab, c, ls in [(us_cpi, "CPI-U, All Items", PAL[0], "-"), (food, "CPI-U, Food and Beverages", PAL[2], "--"), (hotel, "PPI, Hotels and Motels", PAL[1], ":")]:
    y = yoy(s); y = y[y.index >= pd.Period("2019-01", "M")]
    y = y.reindex(pd.period_range(y.index.min(), y.index.max(), freq="M"))
    ax.plot(y.index.to_timestamp(), y, label=lab, color=c, lw=1.6, ls=ls)
ax.axhline(0, color="0.5", lw=0.6); ax.set_ylabel("Year-over-year change (%)"); ax.legend(frameon=False, fontsize=8)
save(fig, "fig1_us_price_inflation")

# Fig 2: US monthly arrivals 2024 vs 2025
fig, ax = plt.subplots(figsize=(7, 3.2)); m = np.arange(1, 13)
for i, (y, c) in enumerate([(2024, PAL[0]), (2025, PAL[1])]):
    s = us_arr[us_arr.index.year == y]; v = s.reindex([pd.Period(f"{y}-{k:02d}", "M") for k in m]).values / 1e6
    ax.bar(m + (i - 0.5) * 0.38, v, width=0.38, color=c, label=str(y), hatch=("" if y == 2024 else "//"), edgecolor="white")
ax.set_xticks(m, ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]); ax.set_ylabel("Arrivals (millions)")
ax.legend(frameon=False); save(fig, "fig2_us_arrivals_2024_2025")

# Fig 4: Argentina monthly inflation and arrivals
fig, ax = plt.subplots(figsize=(7, 3.2))
a = ar_arr[ar_arr.index >= pd.Period("2023-01", "M")]; p = (ar_cpi.pct_change() * 100)[ar_cpi.index >= pd.Period("2023-01", "M")]
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.bar(a.index.to_timestamp(), a / 1e3, width=20, color=PAL[0], label="Inbound tourists (thousands)")
ax.set_ylabel("Inbound tourists (thousands)", color=PAL[0]); ax2 = ax.twinx()
ax2.plot(p.index.to_timestamp(), p, color=PAL[1], lw=1.6, marker="o", ms=2.5); ax2.set_ylabel("Monthly CPI inflation (%)", color=PAL[1])
save(fig, "fig4_argentina")

# Fig 5/6: panel scatters on log scale
def scat(df, xvar, countries, xl, name, logx):
    df = df[df.country.isin(countries) & ~df.year.isin([2020, 2021])].dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, col in zip(countries, PAL):
        g = df[df.country == c]; x = np.log(g[xvar]) if logx else g[xvar]
        ax.scatter(g[xvar], g["trips_k"], s=12, color=col, label=c, alpha=0.8)
        b = np.polyfit(x, np.log(g["trips_k"]), 1); xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(np.exp(xs) if logx else xs, np.exp(np.polyval(b, xs)), color=col, lw=1)
    ax.set_yscale("log"); ax.set_ylabel("Outbound trips (thousands, log scale)"); ax.set_xlabel(xl)
    if logx: ax.set_xscale("log")
    ax.legend(frameon=False, fontsize=7, ncol=2); save(fig, name)
scat(out.merge(un, on=["country", "year"]), "u", U_C, "Unemployment rate (%)", "fig5_unemployment", False)
scat(out.merge(inc, on=["country", "year"]), "inc_real", I_C, "Real disposable income per capita (2015 PPP US$, log scale)", "fig6_income", True)

# Fig 3 (replaces time-series version): scatter of YoY inflation vs arrivals growth, COVID window excluded
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (cname, arr, cpi, col) in zip(axs, [("United States", us_arr, us_cpi, PAL[0]), ("Argentina", ar_arr, ar_cpi, PAL[1]), ("India", in_arr, in_cpi, PAL[2])]):
    d = pd.concat({"ga": yoy(arr), "pi": yoy(cpi)}, axis=1)
    d["lag"] = d["pi"].shift(12, freq="M").reindex(d.index)
    d = drop_covid(d).dropna(); d = d[~((d.index >= pd.Period("2023-01", "M")) & (d.index <= pd.Period("2023-12", "M")))]
    rec = d[d.index >= pd.Period("2024-01", "M")]; old = d[d.index < pd.Period("2024-01", "M")]
    ax.scatter(old.pi, old.ga, s=8, color=col, alpha=0.45, label="Before 2024")
    ax.scatter(rec.pi, rec.ga, s=16, color="k", marker="x", label="2024 onward")
    b = np.polyfit(d.pi, d.ga, 1); xs = np.linspace(d.pi.min(), d.pi.max(), 20); ax.plot(xs, np.polyval(b, xs), color=col, lw=1)
    ax.axhline(0, color="0.6", lw=0.5); ax.set_title(cname); ax.set_xlabel("CPI inflation, YoY (%)")
    if cname == "United States": ax.set_ylabel("Arrivals growth, YoY (%)"); ax.legend(frameon=False, fontsize=7)
save(fig, "fig3_yoy_inflation_arrivals")
