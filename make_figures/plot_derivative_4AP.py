'''
Author: Yilin Sun
Date: 2024-07-08 13:45:54
LastEditTime: 2024-10-29 12:44:02
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_figures\plot_derivative_4AP.py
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
toxin = 'A01'
unit = '50 uM'
data_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/A01_50uM')
fig_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure',f'A01_50uM')
data_pre = np.load(Path(data_dir, 'concatenated_derivative_pre_1s.npy'))
data_post = np.load(Path(data_dir, 'concatenated_derivative_post_1s.npy'))
data_washout = np.load(Path(data_dir, 'concatenated_derivative_washout_1s.npy'))

#data_pre = np.load(Path(data_dir, 'concatenated_derivative_smoothed_{toxin}_5mM_pre.npy'))
#data_post = np.load(Path(data_dir, 'concatenated_derivative_smoothed_{toxin}_5mM_post.npy'))
#data_washout = np.load(Path(data_dir, 'concatenated_derivative_smoothed_{toxin}_5mM_washout.npy'))


# Create a DataFrame
plot_df = pd.DataFrame({
    'value': np.concatenate([data_pre, data_post, data_washout]),
    'group': [f'Pre {toxin}'] * len(data_pre) + [f'With {unit} {toxin}'] * len(data_post) + [f'Washout'] * len(data_washout)
})
plt.rcParams.update({'font.size': 16})
fig, ax = plt.subplots()
   
ax = sns.stripplot(x='group', y='value',data=plot_df) 
ax.spines.right.set_visible(False)
ax.spines.top.set_visible(False)
ax.set_xticks([0,1,2])
ax.set_xticklabels([f'Pre {toxin}',f'With {unit} {toxin}',f'{unit} {toxin} Washout'], rotation=45)
ax.set_xlabel("")
ax.set_ylabel(r"Rate of $V_{m}$ change (mV/s)")

pairs = [(f'Pre {toxin}', f'With {unit} {toxin}'),  
         (f'Pre {toxin}', f'Washout'), 
         (f'Washout', f'With {unit} {toxin}'), 
            ]  
 
#pvalues = [statsf.bootstrap_test(data_pre,data_post)[0],statsf.bootstrap_test(data_pre,data_washout)[0],statsf.bootstrap_test(data_washout,data_post)[0],]
#print(pvalues)

annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
#annotator.set_custom_annotations(formatted_pvalues)
#annotator.set_pvalues(pvalues)
annotator.configure(test='Mann-Whitney',text_format="simple", show_test_name = False)
#annotator.set_pvalues(pvalues).annotate()
annotator.apply_and_annotate()

#pf.set_thickaxes(ax, 3)
#pf.set_all_fontsize(ax, 16)
fig.savefig(
    Path(fig_save, f"derivative_{toxin}_strip.png"),
    bbox_inches="tight",
    dpi=300,
    transparent=True,
)
fig.savefig(
    Path(fig_save, f"derivative_{toxin}_strip.eps"),
    bbox_inches="tight",
    dpi=300,
    transparent=True,
)