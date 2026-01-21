'''
Author: your name
Date: 2024-07-01 14:06:29
LastEditTime: 2024-07-01 14:09:01
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_231\make_figures\plot_V_rev.py
'''
import sys
import os
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from pathlib import Path
from statannotations.Annotator import Annotator
from vsd_cancer.functions import stats_functions as statsf


home = Path.home()
data_dir_10A = Path(home, 'firefly_link/10A_patch_clamp/results_profiles')
data_dir_231 = Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data')
fig_save = Path(home, 'firefly_link/231_patch_clamp/results_profiles', 'figure')
data_231 = np.load(Path(data_dir_231, 'concatenated_pre_V_rev_in_mV.npy'))
data_10A = np.load(Path(data_dir_10A, 'concatenated_hypo_V_rev_in_mV.npy.npy'))


# Create a DataFrame
plot_df = pd.DataFrame({
    'value': np.concatenate([data_231, data_10A]),
    'group': ['MDA-MB-231'] * len(data_231) + ['MCF-10A'] * len(data_10A)
})
plt.rcParams.update({'font.size': 16})
fig, ax = plt.subplots()
   
ax = sns.swarmplot(x='group', y='value',data=plot_df) 
ax.spines.right.set_visible(False)
ax.spines.top.set_visible(False)
ax.set_xticks([0,1])
ax.set_xticklabels(['MDA-MB-231','MCF-10A'], rotation=45)
ax.set_xlabel("")
ax.set_ylabel("Reversal Potential (mV)")

pairs = [('MDA-MB-231', 'MCF-10A'),  
            ]   
pvalues = [statsf.bootstrap_test(data_231,data_10A)[0],
]

formatted_pvalues = [f"p={p:.2e}" for p in pvalues]

annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
#annotator.set_custom_annotations(formatted_pvalues)
#annotator.set_pvalues(pvalues)
annotator.configure(text_format="simple")
annotator.set_pvalues(pvalues).annotate()
#annotator.annotate()

#pf.set_thickaxes(ax, 3)
#pf.set_all_fontsize(ax, 16)
fig.savefig(
    Path(fig_save, f"V_rev_231_data_10A.png"),
    bbox_inches="tight",
    dpi=300,
    transparent=True,
)
fig.savefig(
    Path(fig_save, f"V_rev_231_data_10A.eps"),
    bbox_inches="tight",
    dpi=300,
    transparent=True,
)