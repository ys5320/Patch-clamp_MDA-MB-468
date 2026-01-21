'''
Author: Yilin
Date: 2024-10-28 16:06:00
LastEditTime: 2024-11-06 17:27:27
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_toxin\make_figures\plot_g_spec_A01.py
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
toxin = 'A01_50uM'
data_dir_toxin = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/{toxin}')

fig_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure',f'{toxin}')

filename = 'g_spec_in_S_F'

data_toxin_pre_depo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_pre_depo.npy'))
data_toxin_pre_hypo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_pre_hypo.npy'))
data_toxin_post_depo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_post_depo.npy'))
data_toxin_post_hypo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_post_hypo.npy'))
data_toxin_washout_depo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_washout_depo.npy'))
data_toxin_washout_hypo = np.load(Path(data_dir_toxin, f'concatenated_{filename}_{toxin}_washout_hypo.npy'))

#data_toxin_pre_hypo = data_toxin_pre_hypo[data_toxin_pre_hypo<5e12]

data_toxin_pre = np.concatenate([data_toxin_pre_depo, data_toxin_pre_hypo])
data_toxin_post = np.concatenate([data_toxin_post_depo, data_toxin_post_hypo])
data_toxin_washout = np.concatenate([data_toxin_washout_depo, data_toxin_washout_hypo])



all_states = False
if all_states:
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([data_toxin_pre_depo, data_toxin_pre_hypo, data_toxin_post]),
        'group': ['Pre A01 depo'] * len(data_toxin_pre_depo) + ['Pre A01 hypo'] * len(data_toxin_pre_hypo) + ['With 50 uM A01'] * len(data_toxin_post) 
    })
    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,2])
    ax.set_xticklabels(['Pre A01 Depo', 'Pre A01 Hypo', 'With 50 μM A01'], rotation=45)
    ax.set_xlabel("")
    ax.set_ylabel("Specific G (S/F)")
    #ax.set_yscale('log')

    pairs = [('Pre A01 depo', 'Pre A01 hypo'), 
             ('Pre A01 depo', 'With 50 uM A01'),  
             ('Pre A01 hypo', 'With 50 uM A01'), 
                ]   
    
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
    annotator.configure(test='Mann-Whitney', comparisons_correction="Bonferroni", text_format="simple", show_test_name=False)
    annotator.apply_and_annotate()

    fig.savefig(
        Path(fig_save, f"{filename}_A01_log.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"{filename}_A01_log.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    
    # Calculate p-values for stats saving
    comparisons = [
        (data_toxin_pre_depo, data_toxin_pre_hypo),
        (data_toxin_pre_depo, data_toxin_post),
        (data_toxin_pre_hypo, data_toxin_post)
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
    mean_post = np.mean(data_toxin_post)
    
    stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
    stats_save.mkdir(parents=True, exist_ok=True)
    
    stats_file = Path(stats_save, f'{filename}_A01_all_states_stats.txt')
    with open(stats_file, 'w') as f:
        f.write(f"Specific G: A01 50μM Treatment (All States)\n")
        f.write("="*60 + "\n\n")
        f.write(f"Pre A01 Depolarized:\n")
        f.write(f"  Mean: {mean_pre_depo:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_pre_depo)}\n\n")
        f.write(f"Pre A01 Hyperpolarized:\n")
        f.write(f"  Mean: {mean_pre_hypo:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_pre_hypo)}\n\n")
        f.write(f"With 50 μM A01:\n")
        f.write(f"  Mean: {mean_post:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_post)}\n\n")
        f.write(f"Statistical tests (Mann-Whitney, Bonferroni corrected):\n")
        f.write(f"  Pre Depo vs Pre Hypo: p = {pvalues_corrected[0]:.2e}\n")
        f.write(f"  Pre Depo vs With A01: p = {pvalues_corrected[1]:.2e}\n")
        f.write(f"  Pre Hypo vs With A01: p = {pvalues_corrected[2]:.2e}\n")
    
    print(f"Stats saved to {stats_file}")
    
else:
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([data_toxin_pre_hypo, data_toxin_post]),
        'group': ['Pre A01 hypo'] * len(data_toxin_pre_hypo) + ['With 50 uM A01'] * len(data_toxin_post) 
    })
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df,size = 10) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,])
    ax.set_xticklabels(['Pre A01', 'With 50 μM A01'], rotation=45)
    ax.set_xlabel("")
    ax.set_ylabel("Specific G (S/F)")
    ax.set_yscale('log')

    pairs = [ 
             ('Pre A01 hypo', 'With 50 uM A01'), 
                ]   
    
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,size = 10)
    annotator.configure(test='Mann-Whitney', text_format="simple", show_test_name=False)
    annotator.apply_and_annotate()

    fig.savefig(
        Path(fig_save, f"{filename}_A01_log.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"{filename}_A01_log.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    
    # Calculate p-value for stats saving
    _, p_value = mannwhitneyu(data_toxin_pre_hypo, data_toxin_post, alternative='two-sided')
    
    # Save stats
    mean_pre_hypo = np.mean(data_toxin_pre_hypo)
    mean_post = np.mean(data_toxin_post)
    
    stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
    stats_save.mkdir(parents=True, exist_ok=True)
    
    stats_file = Path(stats_save, f'{filename}_A01_stats.txt')
    with open(stats_file, 'w') as f:
        f.write(f"Specific G: A01 50μM Treatment\n")
        f.write("="*60 + "\n\n")
        f.write(f"Pre A01:\n")
        f.write(f"  Mean: {mean_pre_hypo:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_pre_hypo)}\n\n")
        f.write(f"With 50 μM A01:\n")
        f.write(f"  Mean: {mean_post:.4f} S/F\n")
        f.write(f"  N: {len(data_toxin_post)}\n\n")
        f.write(f"Statistical test (Mann-Whitney):\n")
        f.write(f"  p-value: {p_value:.2e}\n")
    
    print(f"Stats saved to {stats_file}")