"""Joint unemployment-and-income panel and confidence intervals for the income elasticities
(Section 4.8 of the paper). Countries with both series (29) enter one model with country fixed
effects, two-way fixed effects, or first differences; CR1 standard errors clustered by country,
p values from t(G - 1). Also reports 95% intervals and tests of elasticity = 1 for Table 8.
Usage: python joint_unemployment_income.py <data_dir>"""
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

def panel(other, col):
    m = o.merge(other[['k', 'year', col]], on=['k', 'year'])
    m = m[(m.year >= 1995) & (m.year <= 2024) & ~m.year.isin([2020, 2021]) & (m.value > 0)]
    cnt = m.groupby('k').year.count(); m = m[m.k.isin(cnt[cnt >= 10].index)].copy()
    m['ly'] = np.log(m.value); return m

U = panel(u, 'ur'); I = panel(inc, 'ry'); I['lx'] = np.log(I.ry)
print('unemployment panel:', U.k.nunique(), 'countries,', len(U), 'obs; income panel:', I.k.nunique(), 'countries,', len(I), 'obs')
J = U.merge(I[['k','year','lx']], on=['k','year'])
print('joint countries', J.k.nunique(), 'n', len(J))
def lsdv2(df, xs, yv, two_way):
    df=df.reset_index(drop=True)
    X=np.column_stack([np.ones(len(df))]+[df[x].values for x in xs]+[pd.get_dummies(df.k,drop_first=True,dtype=float).values]+([pd.get_dummies(df.year,drop_first=True,dtype=float).values] if two_way else []))
    y=df[yv].values; b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b
    n=len(df); G=df.k.nunique(); XtXi=np.linalg.pinv(X.T@X); meat=np.zeros((X.shape[1],)*2)
    for g in df.k.unique():
        s=X[(df.k==g).values].T@e[(df.k==g).values]; meat+=np.outer(s,s)
    V=XtXi@meat@XtXi*(G/(G-1))*((n-1)/(n-np.linalg.matrix_rank(X)))
    out=[]
    for j,x in enumerate(xs,1):
        se=np.sqrt(V[j,j]); out.append((x,b[j],se,2*stats.t.sf(abs(b[j]/se),G-1)))
    return out,n,G
def fd2(df,xs,yv):
    df=df.sort_values(['k','year']).copy(); df['gap']=df.groupby('k').year.diff()
    for c in xs+[yv]: df['d'+c]=df.groupby('k')[c].diff()
    d=df[df.gap==1].dropna(subset=['d'+c for c in xs+[yv]]).copy()
    d['one']=1.0
    return lsdv2_nofe(d,['d'+c for c in xs],'d'+yv)
def lsdv2_nofe(df,xs,yv):
    df=df.reset_index(drop=True); X=np.column_stack([np.ones(len(df))]+[df[x].values for x in xs]); y=df[yv].values
    b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b; n=len(df); G=df.k.nunique(); XtXi=np.linalg.inv(X.T@X); meat=np.zeros((X.shape[1],)*2)
    for g in df.k.unique():
        m=(df.k==g).values; s=X[m].T@e[m]; meat+=np.outer(s,s)
    V=XtXi@meat@XtXi*(G/(G-1))*((n-1)/(n-X.shape[1]))
    return [(x,b[j],np.sqrt(V[j,j]),2*stats.t.sf(abs(b[j]/np.sqrt(V[j,j])),G-1)) for j,x in enumerate(xs,1)],n,G
for lab,res in [('FE joint',lsdv2(J,['ur','lx'],'ly',False)),('TWFE joint',lsdv2(J,['ur','lx'],'ly',True)),('FD joint',fd2(J,['ur','lx'],'ly')),
                ('FE unemp only, joint sample',lsdv2(J,['ur'],'ly',False)),('FD unemp only, joint sample',fd2(J,['ur'],'ly')),
                ('FE income only, joint sample',lsdv2(J,['lx'],'ly',False)),('FD income only, joint sample',fd2(J,['lx'],'ly'))]:
    r,n,G=res; print(lab,'n',n,'G',G,' '.join(f'{x}={b:.3f}({s:.3f},p={p:.3f})' for x,b,s,p in r))
# CIs and tests vs 1 for income elasticities (Panel A and B)
for lab,b,se,G in [('A FE total',2.434,0.324,7),('A FD total',0.997,0.163,7),('B FE total',1.079,0.423,30),('B FE perres',1.013,0.382,30),('B FD total',0.740,0.148,30),('B FD perres',0.763,0.146,30)]:
    c=stats.t.ppf(.975,G-1); t1=(b-1)/se; print(lab,f'95% CI [{b-c*se:.2f}, {b+c*se:.2f}]  test b=1: t={t1:.2f} p={2*stats.t.sf(abs(t1),G-1):.3f}  one-sided p(b>1)={stats.t.sf(t1,G-1):.3f}')
