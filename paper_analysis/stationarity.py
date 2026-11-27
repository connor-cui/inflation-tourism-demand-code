"""Augmented Dickey-Fuller unit-root tests (Section 5.8).
Usage: python stationarity.py <csv_data_dir>
Implemented directly with NumPy; lag length chosen by AIC. Critical values are the
asymptotic MacKinnon (2010) values: constant only 5% = -2.86, 1% = -3.43; constant and
trend 5% = -3.41, 1% = -3.96. Each series is tested on a contiguous pre-pandemic segment:
monthly series from the start of the regression sample to February 2020, annual series on
their longest run of consecutive years before 2020."""
import sys, os, tempfile, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'data')
sys.argv = ['run_analysis.py', SRC_DIR, tempfile.mkdtemp()]
src = open(os.path.join(HERE, 'run_analysis.py')).read().split('# ---------------------------------------------------------------- figures')[0]
exec('\n'.join(l for l in src.split('\n') if not l.startswith('print(')))

def adf(y, maxlag, trend=False):
    y = np.asarray(y, float); dy = np.diff(y)
    best = None
    for p in range(maxlag + 1):
        Y = dy[maxlag:]; n = len(Y)
        cols = [np.ones(n), y[maxlag:-1]]
        if trend: cols.append(np.arange(n, dtype=float))
        for j in range(1, p + 1): cols.append(dy[maxlag - j:-j])
        X = np.column_stack(cols)
        b, *_ = np.linalg.lstsq(X, Y, rcond=None); e = Y - X @ b
        s2 = e @ e / (n - X.shape[1]); se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
        aic = n * np.log(e @ e / n) + 2 * X.shape[1]
        if best is None or aic < best[0]: best = (aic, b[1] / se, p, n)
    return best[1], best[2], best[3]

rows = []
# monthly YoY series, pre-pandemic contiguous segment (start of data to Feb 2020)
for cname, arr, cpi, start in [("United States", us_arr, us_cpi, "1997-01"), ("India", in_arr, in_cpi, "2001-04")]:
    for lab, s in [("YoY arrival growth", yoy(arr)), ("YoY CPI inflation", yoy(cpi))]:
        s = s.dropna(); s = s[(s.index >= pd.Period(start, "M")) & (s.index < pd.Period("2020-03", "M"))]
        t, p, n = adf(s.values, 12)
        rows.append(dict(series=f"{cname}: {lab} (to Feb 2020)", spec="constant", t=t, lags=p, n=n, reject5=t < -2.86))
# annual panel series, country by country (log levels with trend, and first differences)
def panel_tests(df, xvar, countries, logx, label):
    df = df[df.country.isin(countries) & ~df.year.isin([2020, 2021])].dropna()
    for c, g in df.groupby("country"):
        g = g.sort_values("year")
        g = g[g.year < 2020]  # contiguous pre-pandemic years
        yrs = g.year.values
        if len(g) < 12 or not np.all(np.diff(yrs) == 1):
            # keep the longest contiguous run
            runs = np.split(np.arange(len(yrs)), np.where(np.diff(yrs) != 1)[0] + 1)
            g = g.iloc[max(runs, key=len)]
        for nm, s in [("ln trips", np.log(g.trips_k.values)), (label, np.log(g[xvar].values) if logx else g[xvar].values)]:
            t, p, n = adf(s, 2, trend=True)
            td, pd_, nd = adf(np.diff(s), 2)
            rows.append(dict(series=f"{c}: {nm}", spec="level+trend / diff", t=t, lags=p, n=n, reject5=t < -3.41,
                             t_diff=td, reject5_diff=td < -2.86))
panel_tests(out.merge(un, on=["country", "year"]), "u", U_C, False, "unemployment")
panel_tests(out.merge(inc, on=["country", "year"]), "inc_real", I_C, True, "ln real income")
t = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(t.round(2).to_string(index=False))

# Because YoY inflation is highly persistent, re-estimate Equation (1) with the 12-month
# change in YoY inflation as the regressor (same sample as Table 4).
print("\nArrival growth on the 12-month change in inflation (Newey-West, 12 lags):")
for cname, arr, cpi in [("United States", us_arr, us_cpi), ("Argentina", ar_arr, ar_cpi), ("India", in_arr, in_cpi)]:
    ga = yoy(arr); pi = yoy(cpi); pl = pi.shift(12, freq="M").reindex(pi.index)
    df = pd.concat({"ga": ga, "pi": pi, "pl": pl, "dpi": pi - pl}, axis=1)
    df = drop_covid(df).dropna()
    df = df[~((df.index >= pd.Period("2023-01", "M")) & (df.index <= pd.Period("2023-12", "M")))]
    o = ols(df["ga"], np.column_stack([np.ones(len(df)), df["dpi"]]), hac_lags=12, t_index=df.index)
    print(f"  {cname}: n = {o['n']}, slope = {o['b'][1]:.3f}, SE = {o['se'][1]:.3f}, p = {o['p'][1]:.3f}")
