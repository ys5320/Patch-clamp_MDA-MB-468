'''
Author: your name
Date: 2024-06-30 23:11:47
LastEditTime: 2024-07-01 17:53:43
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_231\make_figures\plot_2dhist.py
'''
import sys
import os
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from pathlib import Path

home = Path.home()
data_dir = Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data')

#x = np.load(Path(data_dir, 'concatenated_times_Vcc_cc_windowed_50s_pre.npy' ))
x = np.load(Path(data_dir, 'concatenated_Vcc_cc_windowed_50s_pre.npy' ))
y = np.load(Path(data_dir, 'concatenated_running_std_50s_pre.npy'))

figsave = Path(home, 'firefly_link/231_patch_clamp/results_profiles','figure')
plt.rcParams.update({'font.size': 16})
fig, axs = plt.subplots(
    #figsize = (16,8)
    )


h = axs.hist2d(
    x = x, y = y, 
    bins = [60,40],
    norm = 'log'
)
plt.colorbar(h[3])
#axs.set_xlabel("Time (s)")
#axs.set_ylabel("Velocity (mV/s)")
#axs.set_ylabel("Resting Potential (mV)")
axs.set_ylabel("Standard Deviation")
axs.set_xlabel("Resting Potential (mV)")

fig.tight_layout()

fig.savefig(Path(figsave, f'std_V_hist2d.png'), 
            bbox_inches="tight",
            dpi=300,
            transparent=True,
            format='png')
fig.savefig(Path(figsave, f'std_V_hist2d.eps'), 
            bbox_inches="tight",
            dpi=300,
            transparent=True,
            format='eps')

