'''
Author: Yilin Sun
Date: 2024-07-01 23:05:05
LastEditTime: 2024-07-08 16:04:42
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_231\make_figures\plot_std.py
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
data_dir_468 = Path(home, 'firefly_link/468_patch_clamp/results_profiles/concat_data')
data_dir_231 = Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data')
fig_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure')
data_231 = np.load(Path(data_dir_231, 'concatenated_running_std_50s_pre.npy'))
data_468 = np.load(Path(data_dir_468, 'concatenated_running_std_50s_4-AP_5mM_pre.npy'))


# Create a DataFrame
plot_df = pd.DataFrame({
    'value': np.concatenate([data_231, data_468]),
    'group': ['MDA-MB-231'] * len(data_231) + ['MDA-MB-468'] * len(data_468)
})
plt.rcParams.update({'font.size': 16})
fig, ax = plt.subplots()
   
ax = sns.swarmplot(x='group', y='value',data=plot_df) 
ax.spines.right.set_visible(False)
ax.spines.top.set_visible(False)
ax.set_xticks([0,1])
ax.set_xticklabels(['MDA-MB-231','MDA-MB-468'], rotation=45)
ax.set_xlabel("")
ax.set_ylabel("Standard Deviation")

pairs = [('MDA-MB-231', 'MDA-MB-468'),  
            ]   
pvalues = [statsf.bootstrap_test(data_231,data_468)[0],
]
print(pvalues)

annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
#annotator.set_custom_annotations(formatted_pvalues)
#annotator.set_pvalues(pvalues)
annotator.configure(test='Mann-Whitney',text_format="simple", show_test_name = False)
#annotator.set_pvalues(pvalues).annotate()
annotator.apply_and_annotate()

#pf.set_thickaxes(ax, 3)
#pf.set_all_fontsize(ax, 16)
fig.savefig(
    Path(fig_save, f"std_cell_line_swarmplot.png"),
    bbox_inches="tight",
    dpi=300,
    transparent=True,
)
fig.savefig(
    Path(fig_save, f"std_cell_line_swarmplot.eps"),
    bbox_inches="tight",
    dpi=300,
    transparent=True,
)