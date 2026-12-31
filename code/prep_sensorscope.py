"""Prepare SensorScope Grand St Bernard: 10-min ambient temperature (all stations) and solar radiation (stations with pyranometer)."""
import zipfile, io, pandas as pd, numpy as np, sys
z = zipfile.ZipFile(sys.argv[1]); out = sys.argv[2]
T, S = {}, {}
for n in sorted(z.namelist()):
    if n.endswith('def.txt'): continue
    sid = int(n.split('-')[-1].split('.')[0])
    d = pd.read_csv(io.BytesIO(z.read(n)), sep=r'\s+', header=None)
    t = pd.to_datetime(d[7], unit='s').dt.floor('10min')
    temp = pd.Series(d[8].values, index=t).groupby(level=0).median()
    T[sid] = temp
    if d[10].notna().mean() > 0.5:
        S[sid] = pd.Series(d[10].values, index=t).groupby(level=0).median()
idx = pd.date_range('2007-09-25 12:00', '2007-10-24 00:00', freq='10min')
TX = pd.DataFrame(T).reindex(idx); SX = pd.DataFrame(S).reindex(idx)
TX = TX[[c for c in TX.columns if TX[c].notna().mean() > 0.8]]
print('temp stations', list(TX.columns), 'coverage', TX.notna().mean().round(2).to_dict())
print('solar stations', list(SX.columns), 'coverage', SX.notna().mean().round(2).to_dict())
print('temp range', np.nanmin(TX.values), np.nanmax(TX.values))
print('solar max', SX.max().round(0).to_dict())
TX.to_pickle(out+'_T.pkl'); SX.to_pickle(out+'_S.pkl')
