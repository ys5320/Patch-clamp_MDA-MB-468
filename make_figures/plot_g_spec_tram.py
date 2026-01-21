'''
Author: Yilin
Date: 2024-11-12 15:58:15
LastEditTime: 2024-11-13 13:54:18
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_figures\plot_g_spec_tram.py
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
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


home = Path.home()
toxin = 'TRAM-34_1uM'
data_dir_toxin = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/{toxin}')

fig_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure',f'{toxin}')

filename = 'g_spec_in_S_F'

data_toxin_pre_depo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_pre_depo.npy'))
data_toxin_pre_hypo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_pre_hypo.npy'))
data_toxin_post_depo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_post_depo.npy'))
#data_toxin_post_hypo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_post_hypo.npy'))
data_toxin_washout_depo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_washout_depo.npy'))
data_toxin_washout_hypo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_washout_hypo.npy'))

#data_toxin_pre_hypo = data_toxin_pre_hypo[data_toxin_pre_hypo<5e12]

data_toxin_pre = np.concatenate([data_toxin_pre_depo, data_toxin_pre_hypo])
#data_toxin_post = np.concatenate([data_toxin_post_depo, data_toxin_post_hypo])
data_toxin_washout = np.concatenate([data_toxin_washout_depo, data_toxin_washout_hypo])



all_states = False
if all_states:
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([data_toxin_pre_depo, data_toxin_pre_hypo, data_toxin_post_depo, data_toxin_washout]),
        'group': ['Pre TRAM-34 depo'] * len(data_toxin_pre_depo) + ['Pre TRAM-34 hypo'] * len(data_toxin_pre_hypo) + ['With 1 uM TRAM-34'] * len(data_toxin_post_depo) 
                 + ['Washout TRAM-34'] * len(data_toxin_washout)
    })
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df,size = 8) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,2,3])
    ax.set_xticklabels(['Pre TRAM-34 Depo', 'Pre TRAM-34 Hypo', 'With 1 μM TRAM-34', 'Washout TRAM-34'], rotation=90)
    ax.set_xlabel("")
    ax.set_ylabel("Specific G (S/F)")
    #ax.set_yscale('log')

    pairs = [('Pre TRAM-34 depo', 'Pre TRAM-34 hypo'), 
             #('Pre TRAM-34 depo', 'With 1 uM TRAM-34'),  
             ('Pre TRAM-34 hypo', 'With 1 uM TRAM-34'), 
             ('Pre TRAM-34 hypo', 'Washout TRAM-34')
                ]   
    
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
    annotator.configure(test='Mann-Whitney',comparisons_correction="Bonferroni",text_format="simple", show_test_name = False)
    annotator.apply_and_annotate()

    fig.savefig(
        Path(fig_save, f"{filename}_TRAM-34_nowashout.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"{filename}_TRAM-34_nowashout.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    
    # Calculate p-values for stats saving
    comparisons = [
        (data_toxin_pre_depo, data_toxin_pre_hypo),
        (data_toxin_pre_hypo, data_toxin_post_depo),
        (data_toxin_pre_hypo, data_toxin_washout)
    ]
    
    pvalues = []
    for data1, data2 in comparisons:
        _, p_value = mannwhitneyu(data1, data2, alternative='two-sided')
        pvalues.append(p_value)
    
    # Apply Bonferroni correction
    _, pvalues_corrected, _, _ = multipletests(pvalues, method='bonferroni')
    
    # Save stats
    mean_pre_depo = np.mean(data_toxin_pre_depo)
    mean_pre_hypo = np.mean(data_toxin_pre_hypo)
    mean_post = np.mean(data_toxin_post_depo)
    mean_washout = np.mean(data_toxin_washout)
    
    stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
    stats_save.mkdir(parents=True, exist_ok=True)
    
    stats_file = Path(stats_save, f'{filename}_TRAM-34_all_states_stats.txt')
    with open(stats_file, 'w') as f:
        f.write(f"Specific G: TRAM-34 1μM Treatment (With Washout)\n")
        f.write("="*60 + "\n\n")
        f.write(f"Pre TRAM-34 Depolarized:\n")
        f.write(f"  Mean: {mean_pre_depo:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_pre_depo)}\n\n")
        f.write(f"Pre TRAM-34 Hyperpolarized:\n")
        f.write(f"  Mean: {mean_pre_hypo:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_pre_hypo)}\n\n")
        f.write(f"With 1 μM TRAM-34:\n")
        f.write(f"  Mean: {mean_post:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_post_depo)}\n\n")
        f.write(f"Washout TRAM-34:\n")
        f.write(f"  Mean: {mean_washout:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_washout)}\n\n")
        f.write(f"Statistical tests (Mann-Whitney, Bonferroni corrected):\n")
        f.write(f"  Pre Depo vs Pre Hypo: p = {pvalues_corrected[0]:.2e}\n")
        f.write(f"  Pre Hypo vs With TRAM-34: p = {pvalues_corrected[1]:.2e}\n")
        f.write(f"  Pre Hypo vs Washout: p = {pvalues_corrected[2]:.2e}\n")
    
    print(f"Stats saved to {stats_file}")
    
else:
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([data_toxin_pre_depo, data_toxin_pre_hypo, data_toxin_post_depo]),
        'group': ['Pre TRAM-34 depo'] * len(data_toxin_pre_depo) + ['Pre TRAM-34 hypo'] * len(data_toxin_pre_hypo) + ['With 1 uM TRAM-34'] * len(data_toxin_post_depo) 
                 
    })
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df,size = 8) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,2,])
    ax.set_xticklabels(['Pre TRAM-34 Depo', 'Pre TRAM-34 Hypo', 'With 1 μM TRAM-34'], rotation=45)
    ax.set_xlabel("")
    ax.set_ylabel("Specific G (S/F)")
    #ax.set_yscale('log')

    pairs = [('Pre TRAM-34 depo', 'Pre TRAM-34 hypo'), 
             #('Pre TRAM-34 depo', 'With 1 uM TRAM-34'),  
             ('Pre TRAM-34 hypo', 'With 1 uM TRAM-34'), 
             #('Pre TRAM-34 hypo', 'Washout TRAM-34')
                ]   
    
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
    annotator.configure(test='Mann-Whitney',text_format="simple", show_test_name = False)
    annotator.apply_and_annotate()

    fig.savefig(
        Path(fig_save, f"{filename}_TRAM-34_nowashout.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"{filename}_TRAM-34_nowashout.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    
    # Calculate p-values for stats saving
    comparisons = [
        (data_toxin_pre_depo, data_toxin_pre_hypo),
        (data_toxin_pre_hypo, data_toxin_post_depo)
    ]
    
    pvalues = []
    for data1, data2 in comparisons:
        _, p_value = mannwhitneyu(data1, data2, alternative='two-sided')
        pvalues.append(p_value)
    
    # Save stats
    mean_pre_depo = np.mean(data_toxin_pre_depo)
    mean_pre_hypo = np.mean(data_toxin_pre_hypo)
    mean_post = np.mean(data_toxin_post_depo)
    
    stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
    stats_save.mkdir(parents=True, exist_ok=True)
    
    stats_file = Path(stats_save, f'{filename}_TRAM-34_stats.txt')
    with open(stats_file, 'w') as f:
        f.write(f"Specific G: TRAM-34 1μM Treatment\n")
        f.write("="*60 + "\n\n")
        f.write(f"Pre TRAM-34 Depolarized:\n")
        f.write(f"  Mean: {mean_pre_depo:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_pre_depo)}\n\n")
        f.write(f"Pre TRAM-34 Hyperpolarized:\n")
        f.write(f"  Mean: {mean_pre_hypo:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_pre_hypo)}\n\n")
        f.write(f"With 1 μM TRAM-34:\n")
        f.write(f"  Mean: {mean_post:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_post_depo)}\n\n")
        f.write(f"Statistical tests (Mann-Whitney):\n")
        f.write(f"  Pre Depo vs Pre Hypo: p = {pvalues[0]:.2e}\n")
        f.write(f"  Pre Hypo vs With TRAM-34: p = {pvalues[1]:.2e}\n")
    
    print(f"Stats saved to {stats_file}")