"""Prepare Intel Lab data: 5-min bins per mote (temperature, voltage)."""
import pandas as pd, numpy as np, sys, json
src, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, sep=r'\s+', header=None, names=['date','time','epoch','mote','temp','hum','light','volt'],
                 compression='gzip', on_bad_lines='skip')
df = df.dropna(subset=['mote','temp','volt'])
df['ts'] = pd.to_datetime(df['date']+' '+df['time'], errors='coerce', format='mixed')
df = df.dropna(subset=['ts']); df = df[(df.mote>=1)&(df.mote<=54)]
df['mote'] = df.mote.astype(int)
df = df[(df.ts>='2004-02-28')&(df.ts<'2004-04-06')]
df['bin'] = df.ts.dt.floor('5min')
g = df.groupby(['bin','mote']).agg(temp=('temp','median'), volt=('volt','median'), n=('temp','size')).reset_index()
idx = pd.date_range(g.bin.min(), g.bin.max(), freq='5min')
X = g.pivot(index='bin', columns='mote', values='temp').reindex(idx)
V = g.pivot(index='bin', columns='mote', values='volt').reindex(idx)
keep = [m for m in X.columns if X[m].notna().mean() > 0.3]
X, V = X[keep], V[keep]
X.to_pickle(out+'_X.pkl'); V.to_pickle(out+'_V.pkl')
print('bins', len(idx), 'motes kept', len(keep), 'dropped', sorted(set(range(1,55))-set(keep)))
print('coverage', X.notna().mean().mean().round(3))
