"""Arrival-growth regressions with the real effective exchange rate (Table 5).
Usage: python exchange_rate.py <csv_data_dir>
Requires BIS_Real_Broad_Effective_Exchange_Rates.csv (BIS real broad effective exchange rate
indices, 2020 = 100, retrieved from FRED series RBUSBIS, RBARBIS, RBINBIS). A rise in the index
is a real appreciation: the destination becomes more expensive for foreign visitors.
Re-uses the data preparation in run_analysis.py (same folder)."""
import sys, os, tempfile, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'data')
sys.argv = ['run_analysis.py', SRC_DIR, tempfile.mkdtemp()]
src = open(os.path.join(HERE, 'run_analysis.py')).read().split('# ---------------------------------------------------------------- figures')[0]
exec('\n'.join(l for l in src.split('\n') if not l.startswith('print(')))

e = pd.read_csv(os.path.join(SRC_DIR, "BIS_Real_Broad_Effective_Exchange_Rates.csv"))
e.index = pd.to_datetime(e["observation_date"]).dt.to_period("M")
def lag12(s): return s.shift(12, freq="M").reindex(s.index)
rows = []
for cname, arr, cpi, col in [("United States", us_arr, us_cpi, "RBUSBIS"), ("Argentina", ar_arr, ar_cpi, "RBARBIS"),
                             ("India", in_arr, in_cpi, "RBINBIS")]:
    ga = yoy(arr); pi = yoy(cpi); rr = yoy(e[col])
    df = pd.concat({"ga": ga, "pi": pi, "pi_l12": lag12(pi), "rr": rr, "rr_l12": lag12(rr)}, axis=1)
    df = drop_covid(df).dropna()
    df = df[~((df.index >= pd.Period("2023-01", "M")) & (df.index <= pd.Period("2023-12", "M")))]
    for spec, xs in [("Same month", ["pi", "rr"]), ("12-month lag", ["pi_l12", "rr_l12"])]:
        o = ols(df["ga"], np.column_stack([np.ones(len(df))] + [df[x] for x in xs]), hac_lags=12, t_index=df.index)
        rows.append(dict(country=cname, timing=spec, n=o["n"], b_infl=o["b"][1], se_infl=o["se"][1], p_infl=o["p"][1],
                         b_reer=o["b"][2], se_reer=o["se"][2], p_reer=o["p"][2], r2=o["r2"]))
    rows[-2]["corr_infl_reer"] = df["pi"].corr(df["rr"])
t = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(t.round(3).to_string(index=False))
