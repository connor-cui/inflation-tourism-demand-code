"""Robustness checks reported in Section 5.8.
Usage: python robustness.py <csv_data_dir>
Re-uses the data preparation in run_analysis.py (same folder)."""
import sys, os, tempfile, numpy as np, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__))
SRC_DIR=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'..','data')
sys.argv=['run_analysis.py',SRC_DIR,tempfile.mkdtemp()]
src=open(os.path.join(HERE,'run_analysis.py')).read().split('# ---------------------------------------------------------------- figures')[0]
src='\n'.join(l for l in src.split('\n') if not l.startswith('print('))
exec(src)
rng=np.random.default_rng(42)
# (1) Table 3 with alternative window: exclude only Mar2020-Dec2022 (keep 2023)
print('ALT WINDOW (keep 2023)')
for cname, arr, cpi in [("United States", us_arr, us_cpi), ("Argentina", ar_arr, ar_cpi), ("India", in_arr, in_cpi)]:
    ga=yoy(arr); pi=yoy(cpi)
    df=pd.concat({"ga":ga,"pi":pi,"pi_l12":pi.shift(12,freq="M").reindex(pi.index)},axis=1)
    df=drop_covid(df).dropna()
    for x in ['pi','pi_l12']:
        o=ols(df.ga,np.column_stack([np.ones(len(df)),df[x]]),hac_lags=12,t_index=df.index)
        print(cname,x,len(df),round(o['b'][1],3),round(o['se'][1],3),round(o['p'][1],3))
# (2) panels: leave-one-out and wild cluster bootstrap (Webb weights) for two-way FE
def prep(df,xvar,C,logx):
    df=df[df.country.isin(C)&~df.year.isin([2020,2021])].dropna().copy()
    df['ly']=np.log(df.trips_k); df['x']=np.log(df[xvar]) if logx else df[xvar]; return df
def design(df,two):
    cs=sorted(df.country.unique()); ys=sorted(df.year.unique())
    X=[np.ones(len(df)),df.x.values]+[(df.country==c).astype(float).values for c in cs[1:]]
    if two: X+=[(df.year==y).astype(float).values for y in ys[1:]]
    return np.column_stack(X)
def wild(df,two,B=9999):
    X=design(df,two); y=df.ly.values; g=df.country.values; G=np.unique(g)
    # restricted model (beta=0)
    Xr=np.delete(X,1,axis=1); br=np.linalg.lstsq(Xr,y,rcond=None)[0]; fr=Xr@br; er=y-fr
    t0=ols(y,X,cluster=g)['t'][1]
    w6=np.array([-np.sqrt(1.5),-1,-np.sqrt(.5),np.sqrt(.5),1,np.sqrt(1.5)])
    cnt=0
    for b in range(B):
        w=dict(zip(G,rng.choice(w6,len(G))))
        ys=fr+er*np.array([w[c] for c in g])
        tb=ols(ys,X,cluster=g)['t'][1]
        cnt+= abs(tb)>=abs(t0)
    return t0,(cnt+1)/(B+1)
for name,df,xv,C,lg in [('UNEMP',out.merge(un,on=['country','year']),'u',U_C,False),('INCOME',out.merge(inc,on=['country','year']),'inc_real',I_C,True)]:
    d=prep(df,xv,C,lg)
    for two in [False,True]:
        o=ols(d.ly,design(d,two),cluster=d.country.values)
        t0,pw=wild(d,two,B=4999)
        loo=[]
        for c in C:
            dd=d[d.country!=c]; loo.append((c,round(ols(dd.ly,design(dd,two),cluster=dd.country.values)['b'][1],3)))
        print(name,'two' if two else 'one', 'b',round(o['b'][1],3),'p_t(G-1)',round(o['p'][1],3),'wildp',round(pw,3),'LOO',loo)
