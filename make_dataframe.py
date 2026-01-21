'''
Author: Yilin Sun
Date: 2024-07-03 16:33:55
LastEditTime: 2024-11-06 11:26:21
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_dataframe.py
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import neo
from pathlib import Path

home = Path.home()
#home = Path(r'R:\home')
data_dir = Path(Path(home, 'firefly_link/468_patch_clamp'))
#data_dir = Path('/rds/general/user/ys5320/ephemeral')

files = Path(data_dir).glob("./**/*.smr")
smr_names = [str(f) for f in files]
dates = []
slips = []
cells = []
trial_string = []
df = pd.DataFrame()
df['SMR_file'] = smr_names

for data in df.itertuples():
    s = data.SMR_file

    par = Path(s).parts

    dates.append(int(par[par.index("468_patch_clamp") + 1][-8:]))
    
    slips.append(s[s.find("slip") + len("slip") : s.find("slip") + len("slip") + 1])

    cells.append(s[s.find("cell") + len("cell") : s.find("cell") + len("cell") + 1])
   
    trial_string.append("_".join(Path(s).parts[Path(s).parts.index("468_patch_clamp") : -1]))
df["date"] = dates
df["slip"] = slips
df["cell"] = cells
df["trial_string"] = trial_string
#df = df[df['date']>20241101]

expt = []
for data in df.itertuples():
    s=data.SMR_file
    if '4ap' in s.lower():
        expt.append('4ap_5mM_washout')
    elif 'control' in s.lower():
        expt.append('control')
    elif 'ibtx' in s.lower():
        expt.append('ibtx')
    elif 'apamin' in s.lower():
        expt.append('apamin')
    elif 'NS1643_20uM' in s:
        expt.append('NS1643_20uM')
    elif 'NS1643_50uM' in s:
        expt.append('NS1643_50uM')
    elif 'DMSO' in s:
        expt.append('DMSO')
    elif 'A01_50uM' in s:
        expt.append('A01_50uM')
    elif 'tram34_1uM' in s:
        expt.append('TRAM-34_1uM')
    else:
        expt.append('none')
df['expt'] = expt
df = df.sort_values(by = ['date','slip','cell'])
df.to_csv(Path(data_dir,'dataframes','temp.csv'))
'''
df = pd.read_csv(Path(data_dir, 'patch_468','patch_468.csv'), index_col=0)
df = df.sort_values(by = ['date','slip','cell'])
df['stage'] = ''
for idx, row in df.iterrows():
    if 'washout' in row.SMR_file:
        df.stage[idx] = 'washout'       
    if row.expt == 'ibtx':
        df.expt[idx] = 'IbTx_100nM'
    elif row.expt == 'apamin':
        df.expt[idx] = 'Apamin_100nM'
df.index = np.arange(df.shape[0])

df.to_csv(Path(data_dir,'patch_468','patch_468.csv'))
'''
