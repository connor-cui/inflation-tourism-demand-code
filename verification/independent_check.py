# Independent re-implementation used to audit Tables 8 (Panel B) and 9; shares no code with paper_analysis/.
"""Fresh independent check of Tables 8 (Panel B) and 9, written for this audit.
Different algorithms from the published code: LSDV with explicit dummy matrices (not within-demeaning),
CR1 sandwich written out by hand, Newey-West on a zero-filled calendar grid, pandas parsing,
and a newly written country-name matcher. Usage: python fresh_indep.py <data_dir>"""
import sys, re, unicodedata, numpy as np, pandas as pd
from scipy import stats
D = sys.argv[1].rstrip('/') + '/'

def key(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r'\(.*?\)', '', s)
    s = re.sub(r"[^a-z ]", ' ', s)
    for w in ['republic of', 'the ', ' the', 'rep ', 'islamic', 'plurinational state of', 'bolivarian',
              'united republic of', 'kingdom of', ' sar', 'people s', 'democratic', 'of']:
        s = s.replace(w, ' ')
    return ' '.join(s.split())
ALIAS = {'turkiye': 'turkey', 'czechia': 'czech', 'czech': 'czech', 'slovak': 'slovakia',
         'korea': 'korea', 'russian federation': 'russia', 'viet nam': 'vietnam', 'iran': 'iran',
         'kyrgyz': 'kyrgyzstan', 'lao': 'laos', 'moldova': 'moldova', 'united states america': 'united states',
         'hong kong china': 'hong kong', 'macao china': 'macao', 'cabo verde': 'cape verde',
         'eswatini': 'eswatini', 'north macedonia': 'north macedonia', 'bahamas': 'bahamas', 'gambia': 'gambia', 'syria': 'syrian arab republic'}
def k2(s):
    k = key(s)
    for a, b in ALIAS.items():
        if k.startswith(a) or k == a: return b
    return k

# outbound trips
o = pd.read_csv(D + 'Yearly_Outbound_Tourists.csv', encoding='latin1')
o = o[o.indicator_code == 'OUTB_TRIP_TOTL_TOTL_TOUR'][['reporter_area_label', 'year', 'value']]
o['k'] = o.reporter_area_label.map(k2); o = o.dropna(subset=['value'])
o = o.groupby(['k', 'year'], as_index=False).value.mean()
# unemployment (IMF wide)
u = pd.read_csv(D + 'Yearly_Unemployment_Rates.csv', encoding='latin1'); u = u.rename(columns={u.columns[0]: 'name'}).dropna(subset=['name'])
u = u.melt(id_vars='name', var_name='year', value_name='ur'); u['year'] = pd.to_numeric(u.year, errors='coerce')
u['ur'] = pd.to_numeric(u.ur, errors='coerce'); u = u.dropna(); u['k'] = u.name.map(k2)
# income (OECD long)
inc = pd.read_csv(D + 'Yearly_Disposable_Income.csv', low_memory=False)
inc = inc[(inc.MEASURE == 'B6GS1M_POP') & (inc.UNIT_MEASURE == 'USD_PPP_PS')][['Reference area', 'TIME_PERIOD', 'OBS_VALUE']]
inc.columns = ['name', 'year', 'y']; inc['k'] = inc.name.map(k2)
# deflator: annual average US CPI
c = pd.read_csv(D + 'US_Monthly_CPI.csv'); c['year'] = pd.to_datetime(c.DateTime).dt.year
c = c.drop_duplicates('DateTime', keep='last'); defl = c.groupby('year').Value.mean(); defl = defl / defl[2015]
inc['ry'] = inc.y / inc.year.map(defl)

def cr1(X, e, g, b):
    n, kx = X.shape; G = len(np.unique(g))
    XtXi = np.linalg.pinv(X.T @ X); meat = np.zeros((kx, kx))
    for gg in np.unique(g):
        s = X[g == gg].T @ e[g == gg]; meat += np.outer(s, s)
    V = XtXi @ meat @ XtXi * (G / (G - 1)) * ((n - 1) / (n - np.linalg.matrix_rank(X)))
    se = np.sqrt(V[1, 1]); t = b[1] / se
    return se, 2 * stats.t.sf(abs(t), G - 1), G

def lsdv(df, x, yv, two_way):
    df = df.reset_index(drop=True)
    parts = [np.ones(len(df)), df[x].values]
    X = np.column_stack(parts + [pd.get_dummies(df.k, drop_first=True, dtype=float).values] +
                        ([pd.get_dummies(df.year, drop_first=True, dtype=float).values] if two_way else []))
    yy = df[yv].values; b = np.linalg.lstsq(X, yy, rcond=None)[0]; e = yy - X @ b
    se, p, G = cr1(X, e, df.k.values, b); return b[1], se, p, len(df), G

def fd(df, x, yv):
    df = df.sort_values(['k', 'year']).copy()
    df['dy'] = df.groupby('k')[yv].diff(); df['dx'] = df.groupby('k')[x].diff(); df['gap'] = df.groupby('k').year.diff()
    d = df[(df.gap == 1)].dropna(subset=['dy', 'dx']).reset_index(drop=True)
    X = np.column_stack([np.ones(len(d)), d.dx.values]); b = np.linalg.lstsq(X, d.dy.values, rcond=None)[0]
    se, p, G = cr1(X, d.dy.values - X @ b, d.k.values, b); return b[1], se, p, len(d), G

def panel(other, col):
    m = o.merge(other[['k', 'year', col]], on=['k', 'year'])
    m = m[(m.year >= 1995) & (m.year <= 2024) & ~m.year.isin([2020, 2021]) & (m.value > 0)]
    cnt = m.groupby('k').year.count(); m = m[m.k.isin(cnt[cnt >= 10].index)].copy()
    m['ly'] = np.log(m.value); return m

U = panel(u, 'ur'); I = panel(inc, 'ry'); I['lx'] = np.log(I.ry)
print('UNEMP countries', U.k.nunique(), 'n', len(U), '| INCOME countries', I.k.nunique(), 'n', len(I))
for lab, df, x in [('UNEMP', U, 'ur'), ('INCOME', I, 'lx')]:
    print(lab, 'FE total  %.3f (%.3f) p=%.4f n=%d G=%d' % lsdv(df, x, 'ly', False))
    print(lab, 'TWFE total %.3f (%.3f) p=%.4f n=%d G=%d' % lsdv(df, x, 'ly', True))
    print(lab, 'FD total  %.3f (%.3f) p=%.4f n=%d G=%d' % fd(df, x, 'ly'))

# ---- Table 9: monthly arrival growth with source-market cycle, NW on zero-filled calendar grid
def te(fn):
    s = pd.read_csv(D + fn); s.index = pd.to_datetime(s.DateTime).dt.to_period('M'); return s[~s.index.duplicated(keep='last')].Value
def yoy(s): return (s / s.shift(12, freq='M').reindex(s.index) - 1) * 100
cli = pd.read_csv(D + 'OECD_Composite_Leading_Indicators.csv'); cli.index = pd.to_datetime(cli.observation_date).dt.to_period('M')
eer = pd.read_csv(D + 'BIS_Real_Broad_Effective_Exchange_Rates.csv'); eer.index = pd.to_datetime(eer.observation_date).dt.to_period('M')
ic = pd.read_csv(D + 'India_Monthly_CPI.csv', encoding='latin1')
row = ic[ic.apply(lambda r: 'All Items' in r.values and 'Monthly' in r.values and any('2010=100' in str(v) and 'Index' in str(v) for v in r.values), axis=1)].iloc[0]
in_cpi = pd.Series({pd.Period(h[:4] + '-' + h[6:], 'M'): float(v) for h, v in row.items() if '-M' in str(h) and pd.notna(v)})
ina = te('India_Monthly_Inbound_Tourists.csv'); ina[pd.Period('2023-12', 'M')] = 1101914.0
def nw(y, X, idx, L=12):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    full = pd.period_range(idx.min(), idx.max(), freq='M')
    S = pd.DataFrame(X * e[:, None], index=idx).reindex(full).fillna(0).values
    om = S.T @ S
    for l in range(1, L + 1):
        G = S[l:].T @ S[:-l]; om += (1 - l / (L + 1)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X); V = XtXi @ om @ XtXi; se = np.sqrt(np.diag(V))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, se, 2 * stats.norm.sf(np.abs(b / se)), r2
for lab, arr, cpi, ec, cc in [('US', te('US_Monthly_Inbound_Tourists.csv'), te('US_Monthly_CPI.csv'), 'RBUSBIS', 'G7LOLITOAASTSAM'),
                              ('AR', te('Argentina_Monthly_Inbound_Tourists.csv'), te('Argentina_Monthly_CPI.csv'), 'RBARBIS', 'BRALOLITOAASTSAM'),
                              ('IN', ina, in_cpi, 'RBINBIS', 'G7LOLITOAASTSAM')]:
    pi = yoy(cpi)
    df = pd.DataFrame({'g': yoy(arr), 'pi': pi, 'pil': pi.shift(12, freq='M').reindex(pi.index), 'rr': yoy(eer[ec]), 'cl': cli[cc] - 100}).dropna()
    df = df[~((df.index >= pd.Period('2020-03', 'M')) & (df.index <= pd.Period('2023-12', 'M')))]
    X = np.column_stack([np.ones(len(df)), df.pi, df.rr, df.cl])
    b, se, p, r2 = nw(df.g.values, X, df.index)
    print(f'{lab} n={len(df)} infl={b[1]:.3f}({se[1]:.3f},p={p[1]:.3f}) reer={b[2]:.3f}({se[2]:.3f},p={p[2]:.3f}) cycle={b[3]:.3f}({se[3]:.3f},p={p[3]:.4f}) R2={r2:.2f}')

if len(sys.argv) > 2:
    import ast
    src = open(sys.argv[2]).read(); iso = ast.literal_eval(src[src.index('ISO=') + 4:src.index('}', src.index('ISO=')) + 1])
    pub = {k2(n) for n in iso}; mine = set(U.k.unique()) | set(I.k.unique())
    print('in published list, not in mine:', sorted(pub - mine)); print('in mine, not published:', sorted(mine - pub))
