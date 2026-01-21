'''
Author: Yilin Sun
Date: 2024-07-01 13:37:30
LastEditTime: 2024-11-15 19:08:44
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
data_dir_10A = Path(home, 'firefly_link/10A_patch_clamp/results_profiles/concat_data_50s')
data_dir_231 = Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data')
data_dir_468 = Path(home, 'firefly_link/468_patch_clamp/results_profiles/concat_data/4-AP_5mM')

fig_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure','4-AP_5mM')

filename = 'g_spec_in_S_F'

data_468_pre_depo = np.load(Path(data_dir_468, f'concatenated_{filename}_pre_depo.npy'))
data_468_pre_hypo = np.load(Path(data_dir_468, f'concatenated_{filename}_pre_hypo.npy'))
data_468_post_depo = np.load(Path(data_dir_468, f'concatenated_{filename}_post_depo.npy'))
data_468_post_hypo = np.load(Path(data_dir_468, f'concatenated_{filename}_post_hypo.npy'))
data_468_washout_depo = np.load(Path(data_dir_468, f'concatenated_{filename}_washout_depo.npy'))
data_468_washout_hypo = np.load(Path(data_dir_468, f'concatenated_{filename}_washout_hypo.npy'))

data_468_pre = np.concatenate([data_468_pre_depo, data_468_pre_hypo])
data_468_post = np.concatenate([data_468_post_depo, data_468_post_hypo])
data_468_washout = np.concatenate([data_468_washout_depo, data_468_washout_hypo])

only_468 = True
if only_468:
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([data_468_pre, data_468_post, data_468_washout]),
        'group': ['Pre 4-AP depo'] * len(data_468_pre_depo) + ['Pre 4-AP hypo'] * len(data_468_pre_hypo) + ['With 5 mM 4-AP'] * len(data_468_post) + ['Washout'] * len(data_468_washout)
    })
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df, size = 8) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,2,3])
    ax.set_xticklabels(['Pre 4-AP Depo', 'Pre 4-AP Hypo','With 5 mM 4-AP','Washout 4-AP'], rotation=45)
    ax.set_xlabel("")
    ax.set_ylabel("Specific G (S/F)")

    pairs = [('Pre 4-AP depo', 'Pre 4-AP hypo'), 
             ('Pre 4-AP depo', 'With 5 mM 4-AP'),  
             ('Pre 4-AP hypo', 'With 5 mM 4-AP'), 
              ('Pre 4-AP depo', 'Washout'),  
              ('Pre 4-AP hypo', 'Washout'),  
              ('Washout', 'With 5 mM 4-AP'),  ]   
    
    pvalues = [statsf.bootstrap_test_2sided(data_468_pre_depo,data_468_pre_hypo)[0],
            statsf.bootstrap_test_2sided(data_468_pre_depo,data_468_post)[0],
            statsf.bootstrap_test_2sided(data_468_pre_hypo,data_468_post)[0],
            statsf.bootstrap_test_2sided(data_468_pre_depo,data_468_washout)[0],
            statsf.bootstrap_test_2sided(data_468_pre_hypo,data_468_washout)[0],
            statsf.bootstrap_test_2sided(data_468_washout,data_468_post)[0],
    ]

    # Apply Bonferroni correction
    pvalues_corrected = [p * len(pvalues) for p in pvalues]
    formatted_pvalues = [f"p={p:.2e}" for p in pvalues_corrected]
    print(formatted_pvalues)
    
    # Calculate means
    mean_pre_depo = np.mean(data_468_pre_depo)
    mean_pre_hypo = np.mean(data_468_pre_hypo)
    mean_post = np.mean(data_468_post)
    mean_washout = np.mean(data_468_washout)

    # Save stats
    stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
    stats_save.mkdir(parents=True, exist_ok=True)

    stats_file = Path(stats_save, '4AP_5mM_specific_g.txt')
    with open(stats_file, 'w') as f:
        f.write("Specific G with 4-AP 5mM Treatment\n")
        f.write("="*60 + "\n\n")
        f.write(f"Pre 4-AP Depolarized:\n")
        f.write(f"  Mean: {mean_pre_depo:.4f} S/F\n")
        f.write(f"  N: {len(data_468_pre_depo)}\n\n")
        f.write(f"Pre 4-AP Hyperpolarized:\n")
        f.write(f"  Mean: {mean_pre_hypo:.4f} S/F\n")
        f.write(f"  N: {len(data_468_pre_hypo)}\n\n")
        f.write(f"With 5 mM 4-AP:\n")
        f.write(f"  Mean: {mean_post:.4f} S/F\n")
        f.write(f"  N: {len(data_468_post)}\n\n")
        f.write(f"Washout:\n")
        f.write(f"  Mean: {mean_washout:.4f} S/F\n")
        f.write(f"  N: {len(data_468_washout)}\n\n")
        f.write(f"Statistical tests (2-sided bootstrap, Bonferroni corrected):\n")
        f.write(f"  Pre Depo vs Pre Hypo: p = {pvalues_corrected[0]:.2e}\n")
        f.write(f"  Pre Depo vs With 4-AP: p = {pvalues_corrected[1]:.2e}\n")
        f.write(f"  Pre Hypo vs With 4-AP: p = {pvalues_corrected[2]:.2e}\n")
        f.write(f"  Pre Depo vs Washout: p = {pvalues_corrected[3]:.2e}\n")
        f.write(f"  Pre Hypo vs Washout: p = {pvalues_corrected[4]:.2e}\n")
        f.write(f"  Washout vs With 4-AP: p = {pvalues_corrected[5]:.2e}\n")

    print(f"Stats saved to {stats_file}")
    
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
    #annotator.configure(text_format="simple")
    #annotator.set_pvalues(pvalues_corrected).annotate()
    annotator.configure(test='Mann-Whitney',comparisons_correction="Bonferroni",text_format="simple", show_test_name = False)
    annotator.apply_and_annotate()

    #pf.set_thickaxes(ax, 3)
    #pf.set_all_fontsize(ax, 16)
    fig.savefig(
        Path(fig_save, f"{filename}_468_4-AP.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"{filename}_468_4-AP.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )