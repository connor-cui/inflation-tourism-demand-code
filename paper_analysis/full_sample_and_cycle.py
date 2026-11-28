"""Table 8 Panel B (all countries with data) and Table 9 (source-market business cycle).

Usage: python3 full_sample_and_cycle.py <csv_dir>

Standalone: parses the CSV files directly. Panel B pools every country with
outbound-trip data and at least 10 non-pandemic years of IMF unemployment or OECD
household disposable income, after harmonizing country names. Population: World Bank
SP.POP.TOTL (World_Bank_Population_Full.csv). Business cycle: OECD composite leading
indicators via FRED (OECD_Composite_Leading_Indicators.csv): G7 for the United States
and India, Brazil for Argentina. Newey-West (12 lags) for monthly models; CR1 clustered
by country with t(G-1) p values for panels.
"""
# Fully independent re-computation: csv module parsing, scipy.linregress, within-transformation FE,
# calendar-grid Newey-West. Shares no code with run_analysis.py.
import csv, math, numpy as np
from scipy import stats
import sys, os
D=os.path.join(sys.argv[1] if len(sys.argv)>1 else '.', '')
def te(fn):
    s={}
    for r in csv.DictReader(open(D+fn,encoding='latin1')):
        y,m=int(r['DateTime'][:4]),int(r['DateTime'][5:7]); s[(y,m)]=float(r['Value'])
    return s
us_cpi=te('US_Monthly_CPI.csv'); us_arr=te('US_Monthly_Inbound_Tourists.csv')
ar_cpi=te('Argentina_Monthly_CPI.csv'); ar_arr=te('Argentina_Monthly_Inbound_Tourists.csv')
in_arr=te('India_Monthly_Inbound_Tourists.csv'); in_arr[(2023,12)]=1019140.0
rows=list(csv.reader(open(D+'India_Monthly_CPI.csv',encoding='latin1'))); hdr=rows[0]
in_cpi={}
for r in rows[1:]:
    if 'All Items' in r and 'Standard reference period (2010=100), Index' in r and 'Monthly' in r:
        for h,v in zip(hdr,r):
            if '-M' in h and v: in_cpi[(int(h[:4]),int(h[6:]))]=float(v)
eer={}
for r in csv.DictReader(open(D+'BIS_Real_Broad_Effective_Exchange_Rates.csv')):
    y,m=int(r['observation_date'][:4]),int(r['observation_date'][5:7]); eer[(y,m)]=(float(r['RBUSBIS']),float(r['RBARBIS']),float(r['RBINBIS']))
def yoy(s): return {k:(v/s[(k[0]-1,k[1])]-1)*100 for k,v in s.items() if (k[0]-1,k[1]) in s and s[(k[0]-1,k[1])]!=0}
def back(k,n): y,m=k; t=y*12+m-1-n; return (t//12,t%12+1)
def excl(k):  # Mar 2020 - Dec 2023 excluded
    return (2020,3)<=k<=(2023,12)
def nw(y,X,keys,L=12):
    y=np.array(y);X=np.array(X);n,k=X.shape
    b=np.linalg.solve(X.T@X,X.T@y); e=y-X@b; u=X*e[:,None]
    ordn=np.array([kk[0]*12+kk[1] for kk in keys]); idx={o:i for i,o in enumerate(ordn)}
    S=u.T@u
    for l in range(1,L+1):
        w=1-l/(L+1); G=np.zeros((k,k))
        for i,o in enumerate(ordn):
            j=idx.get(o-l)
            if j is not None: G+=np.outer(u[i],u[j])
        S+=w*(G+G.T)
    A=np.linalg.inv(X.T@X); V=A@S@A; se=np.sqrt(np.diag(V)); p=2*stats.t.sf(abs(b/se),n-k)
    r2=1-(e@e)/((y-y.mean())@(y-y.mean()))
    return b,se,p,r2,n
# ---------------- panels
out={}
for r in csv.DictReader(open(D+'Yearly_Outbound_Tourists.csv',encoding='latin1')):
    if r['value']: out[(r['reporter_area_label'].strip(),int(r['year']))]=float(r['value'])
un={}
rr_=list(csv.reader(open(D+'Yearly_Unemployment_Rates.csv',encoding='latin1'))); yrs=rr_[0][1:]
for r in rr_[1:]:
    for yv,v in zip(yrs,r[1:]):
        try: un[(r[0].strip(),int(yv))]=float(v)
        except: pass
inc={}
for r in csv.DictReader(open(D+'Yearly_Disposable_Income.csv',encoding='latin1')):
    if r['OBS_VALUE']: inc[(r['Reference area'].strip(),int(r['TIME_PERIOD']))]=float(r['OBS_VALUE'])
ann={}
for (y,m),v in us_cpi.items(): ann.setdefault(y,[]).append(v)
ann={y:np.mean(v) for y,v in ann.items()}
incr={k:v*ann[2015]/ann[k[1]] for k,v in inc.items() if k[1] in ann}
def within(v,groups):
    v=np.array(v,float); out_=v.copy()
    for g in set(groups):
        m=np.array([gg==g for gg in groups]); out_[m]-=v[m].mean()
    return out_
def twoway(v,c,t,it=500):
    r=np.array(v,float)
    for _ in range(it): r=within(r,c); r=within(r,t)
    return r
def panel(xd,C,logx,label):
    print(f"=== {label}")
    rows=[(c,y) for (c,y) in out if c in C and y not in (2020,2021) and (c,y) in xd]
    rows.sort()
    for c in C:
        rc=[r for r in rows if r[0]==c]; x=np.array([xd[r] for r in rc]); T=np.array([out[r] for r in rc]); yr=np.array([r[1] for r in rc])
        lv=stats.linregress(x,T); lx=np.log(x) if logx else x; lg=stats.linregress(lx,np.log(T))
        Xt=np.column_stack([np.ones(len(x)),lx,yr-2010]); bt,res,_,_=np.linalg.lstsq(Xt,np.log(T),rcond=None)
        e=np.log(T)-Xt@bt; set_=np.sqrt(np.diag(np.linalg.inv(Xt.T@Xt))*(e@e)/(len(x)-3)); pt=2*stats.t.sf(abs(bt[1]/set_[1]),len(x)-3)
        cons=[i for i in range(1,len(yr)) if yr[i]-yr[i-1]==1]
        fd=stats.linregress(np.diff(lx)[[i-1 for i in cons]],np.diff(np.log(T))[[i-1 for i in cons]])
        print(f"  {c:12s} {yr.min()}-{yr.max()} n={len(x)} level={lv.slope:9.3f}(p={lv.pvalue:.3g}) R2={lv.rvalue**2:.2f} log={lg.slope:.3f}(p={lg.pvalue:.3g}) trend={bt[1]:.3f}(p={pt:.3g}) FD={fd.slope:.3f}(p={fd.pvalue:.3g})")
    cs=[r[0] for r in rows]; ts=[r[1] for r in rows]
    x=np.array([np.log(xd[r]) if logx else xd[r] for r in rows]); y=np.log([out[r] for r in rows]); n=len(y); G=len(C)
    for lab,(xw,yw,k) in {'one-way':(within(x,cs),within(y,cs),1+G),'two-way':(twoway(x,cs,ts),twoway(y,cs,ts),1+G+len(set(ts))-1)}.items():
        b=(xw@yw)/(xw@xw); e=yw-b*xw
        meat=sum(((xw[[cc==g for cc in cs]]*e[[cc==g for cc in cs]]).sum())**2 for g in set(cs))
        V=meat/(xw@xw)**2*(G/(G-1))*((n-1)/(n-k)); se=math.sqrt(V); p=2*stats.t.sf(abs(b/se),G-1)
        print(f"  pooled {lab}: b={b:.3f} SE={se:.3f} p={p:.3f} n={n}")
UA={'Bolivia':'Bolivia (Plurinational State of)',"China, People's Republic of":'China','Czech Republic':'Czechia','Iran':'Iran (Islamic Republic of)','Kyrgyz Republic':'Kyrgyzstan','Moldova':'Republic of Moldova','Netherlands':'Netherlands (Kingdom of the)','Slovak Republic':'Slovakia','Syria':'Syrian Arab Republic','São Tomé and Príncipe':'Sao Tome and Principe','Türkiye, Republic of':'Türkiye','United Kingdom':'United Kingdom of Great Britain and Northern Ireland','United States':'United States of America','Venezuela':'Venezuela (Bolivarian Republic of)'}
IA={'China (Peopleâ\x80\x99s Republic of)':'China','Netherlands':'Netherlands (Kingdom of the)','Slovak Republic':'Slovakia','TÃ¼rkiye':'Türkiye','United Kingdom':'United Kingdom of Great Britain and Northern Ireland','United States':'United States of America'}
unH={(UA.get(c,c),y):v for (c,y),v in un.items()}
incH={(IA.get(c,c),y):v for (c,y),v in incr.items()}
def eligible(xd,minobs=10):
    cs=sorted(set(c for c,y in out))
    r=[]
    for c in cs:
        ys=[y for (cc,y) in out if cc==c and (cc,y) in xd and y not in (2020,2021) and out[(cc,y)]>0]
        if len(ys)>=minobs: r.append(c)
    return r

import csv, numpy as np, math
from scipy import stats
ISO={"Algeria":"DZA","Argentina":"ARG","Armenia":"ARM","Austria":"AUT","Azerbaijan":"AZE","Belarus":"BLR","Belgium":"BEL","Bolivia (Plurinational State of)":"BOL","Brazil":"BRA","Bulgaria":"BGR","Canada":"CAN","Chile":"CHL","China":"CHN","Colombia":"COL","Costa Rica":"CRI","Croatia":"HRV","Czechia":"CZE","Denmark":"DNK","Dominican Republic":"DOM","Ecuador":"ECU","Egypt":"EGY","El Salvador":"SLV","Estonia":"EST","Fiji":"FJI","Finland":"FIN","France":"FRA","Georgia":"GEO","Germany":"DEU","Greece":"GRC","Honduras":"HND","Hungary":"HUN","Iceland":"ISL","Israel":"ISR","Italy":"ITA","Jordan":"JOR","Kazakhstan":"KAZ","Kyrgyzstan":"KGZ","Latvia":"LVA","Lithuania":"LTU","Luxembourg":"LUX","Malta":"MLT","Mauritius":"MUS","Mexico":"MEX","Morocco":"MAR","Netherlands (Kingdom of the)":"NLD","New Zealand":"NZL","Nicaragua":"NIC","Norway":"NOR","Panama":"PAN","Paraguay":"PRY","Peru":"PER","Philippines":"PHL","Poland":"POL","Portugal":"PRT","Puerto Rico":"PRI","Republic of Moldova":"MDA","Saudi Arabia":"SAU","Seychelles":"SYC","Singapore":"SGP","Slovenia":"SVN","Spain":"ESP","Sri Lanka":"LKA","Sweden":"SWE","Switzerland":"CHE","Syrian Arab Republic":"SYR","Thailand":"THA","Tunisia":"TUN","Türkiye":"TUR","Ukraine":"UKR","United States of America":"USA","Uruguay":"URY","Venezuela (Bolivarian Republic of)":"VEN"}
pop={}
for r in csv.DictReader(open(D+'World_Bank_Population_Full.csv')): pop[(r['iso3'],int(r['year']))]=float(r['population'])
def est(xd,C,logx,percap,fd_trim=None):
    rows=sorted((c,y) for (c,y) in out if c in C and y not in (2020,2021) and (c,y) in xd and out[(c,y)]>0 and (not percap or (ISO[c],y) in pop))
    yv=lambda r: math.log(out[r]/pop[(ISO[r[0]],r[1])]) if percap else math.log(out[r])
    xv=lambda r: math.log(xd[r]) if logx else xd[r]
    cs=[r[0] for r in rows]; ts=[r[1] for r in rows]; x=np.array([xv(r) for r in rows]); y=np.array([yv(r) for r in rows]); n=len(y); G=len(set(cs))
    res={}
    def cr(xw,yw,k):
        b=(xw@yw)/(xw@xw); e=yw-b*xw
        meat=sum(((xw[[cc==g for cc in cs]]*e[[cc==g for cc in cs]]).sum())**2 for g in set(cs))
        se=math.sqrt(meat/(xw@xw)**2*(G/(G-1))*((n-1)/(n-k))); return b,se,2*stats.t.sf(abs(b/se),G-1),n,G
    res['FE']=cr(within(x,cs),within(y,cs),1+G)
    res['TWFE']=cr(twoway(x,cs,ts,200),twoway(y,cs,ts,200),G+len(set(ts)))
    dx=[];dy=[];g=[]
    for c in sorted(set(cs)):
        rc=[r for r in rows if r[0]==c]
        for a,b_ in zip(rc,rc[1:]):
            if b_[1]-a[1]==1:
                ddy=yv(b_)-yv(a)
                if fd_trim and abs(ddy)>fd_trim: continue
                dx.append(xv(b_)-xv(a)); dy.append(ddy); g.append(c)
    dx=np.array(dx);dy=np.array(dy);m=len(dy);Gf=len(set(g))
    X=np.column_stack([np.ones(m),dx]); bb=np.linalg.lstsq(X,dy,rcond=None)[0]; e=dy-X@bb; A=np.linalg.inv(X.T@X)
    meat=sum(np.outer(X[[gg==k for gg in g]].T@e[[gg==k for gg in g]],X[[gg==k for gg in g]].T@e[[gg==k for gg in g]]) for k in set(g))
    V=A@meat@A*(Gf/(Gf-1))*((m-1)/(m-2)); se=math.sqrt(V[1,1]); res['FD']=(bb[1],se,2*stats.t.sf(abs(bb[1]/se),Gf-1),m,Gf)
    return res
U=eligible(unH); I=eligible(incH)
fmt=lambda t: f"{t[0]:.3f} ({t[1]:.3f}) p={t[2]:.3g} n={t[3]} G={t[4]}"
for nm,xd,C,logx in [('UNEMP',unH,U,False),('INCOME',incH,I,True)]:
    for pc in (False,True):
        r=est(xd,C,logx,pc); print(nm,'percap' if pc else 'total', {k:fmt(v) for k,v in r.items()})
    r=est(xd,C,logx,True,fd_trim=0.5); print(nm,'percap FD trim|dy|>0.5',fmt(r['FD']))

print('=== Table 9 (monthly models with source-market cycle)')
import csv, numpy as np
cli={}
for r in csv.DictReader(open(D+'OECD_Composite_Leading_Indicators.csv')):
    k=(int(r['observation_date'][:4]),int(r['observation_date'][5:7])); cli[k]=(float(r['G7LOLITOAASTSAM']),float(r['BRALOLITOAASTSAM']))
for name,arr,cpi,ei,ci in [('US',us_arr,us_cpi,0,0),('AR',ar_arr,ar_cpi,1,1),('AR-G7',ar_arr,ar_cpi,1,0),('IN',in_arr,in_cpi,2,0)]:
    ga=yoy(arr); pi=yoy(cpi); rr=yoy({k:v[ei] for k,v in eer.items()})
    keys=sorted(k for k in ga if k in pi and back(k,12) in pi and not excl(k) and k in rr and back(k,12) in rr and k in cli)
    c=[cli[k][ci]-100 for k in keys]
    for lab,X in [('infl+reer',[[pi[k] for k in keys],[rr[k] for k in keys]]),('infl+reer+cli',[[pi[k] for k in keys],[rr[k] for k in keys],c]),('infl+cli',[[pi[k] for k in keys],c])]:
        b,se,p,r2,n=nw([ga[k] for k in keys],np.column_stack([np.ones(len(keys))]+X),keys)
        print(f"{name:6s} {lab:14s} n={n} "+' '.join(f"b{j}={b[j]:.3f}({se[j]:.3f},p={p[j]:.5f})" for j in range(1,len(b)))+f" R2={r2:.2f}")
