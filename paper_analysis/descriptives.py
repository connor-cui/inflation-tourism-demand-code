"""Descriptive statistics for the estimation samples (Table 2).
Usage: python descriptives.py <csv_data_dir>
Re-uses the data preparation in run_analysis.py (same folder)."""
import sys, os, tempfile, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'data')
sys.argv = ['run_analysis.py', SRC_DIR, tempfile.mkdtemp()]
src = open(os.path.join(HERE, 'run_analysis.py')).read().split('# ---------------------------------------------------------------- figures')[0]
exec('\n'.join(l for l in src.split('\n') if not l.startswith('print(')))

def row(name, s):
    s = pd.Series(s).dropna()
    return dict(variable=name, n=len(s), mean=s.mean(), sd=s.std(), min=s.min(), max=s.max())

rows = []
for cname, arr, cpi in [("United States", us_arr, us_cpi), ("Argentina", ar_arr, ar_cpi), ("India", in_arr, in_cpi)]:
    ga = yoy(arr); pi = yoy(cpi)
    df = pd.concat({"ga": ga, "pi": pi, "pi_l12": pi.shift(12, freq="M").reindex(pi.index)}, axis=1)
    df = drop_covid(df).dropna()
    df = df[~((df.index >= pd.Period("2023-01", "M")) & (df.index <= pd.Period("2023-12", "M")))]
    lab = f"{cname} ({df.index.min()} to {df.index.max()})"
    rows += [row(f"{lab}: monthly arrivals", arr.reindex(df.index)),
             row(f"{lab}: YoY arrival growth (%)", df.ga),
             row(f"{lab}: YoY CPI inflation (%)", df.pi)]

def psample(d, countries):
    return d[d.country.isin(countries) & ~d.year.isin([2020, 2021])].dropna()
u = psample(out.merge(un, on=["country", "year"]), U_C)
i = psample(out.merge(inc, on=["country", "year"]), I_C)
rows += [row("Unemployment panel: outbound trips (thousands)", u.trips_k),
         row("Unemployment panel: unemployment rate (%)", u.u),
         row("Income panel: outbound trips (thousands)", i.trips_k),
         row("Income panel: real disposable income per capita (2015 US$, PPP)", i.inc_real)]
t = pd.DataFrame(rows)
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
print(t.round(2).to_string(index=False))
