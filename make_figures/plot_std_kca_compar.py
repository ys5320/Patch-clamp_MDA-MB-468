'''
Author: Yilin
Date: 2024-11-22 14:22:59
LastEditTime: 2024-11-24 16:22:26
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_figures\plot_swarm_compar.py
'''

import sys
import os
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from pathlib import Path
from scipy.stats import gaussian_kde
import matplotlib.gridspec as gridspec
from statannotations.Annotator import Annotator
from vsd_cancer.functions import stats_functions as statsf
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

if __name__ == '__main__':
    home = Path.home()
    df = pd.read_csv(Path(home,'firefly_link/468_patch_clamp/patch_468', 'patch_468.csv' ))
    df = df[df.use == 'y']
    #toxins = df.expt.unique()
    toxins = ['IbTx_100nM','Apamin_100nM','TRAM-34_1uM']
    fig_save = Path(home, f'firefly_link/468_patch_clamp/results_profiles/figure/TRAM-34_1uM')
    pre = []
    post = []
    data = []
    for toxin in toxins:
        data_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/{toxin}')
        ppre = np.load(Path(data_dir, f'concatenated_std_10min_{toxin}_pre.npy'))
        ppost = np.load(Path(data_dir, f'concatenated_std_10min_{toxin}_post.npy'))
        #pre.append(ppre)
        #post.append(ppost)
        data.append(ppre)
        data.append(ppost)
    
    labels = ['Pre IbTx', 'With 100 nM IbTx', 'Pre Apamin', 'With 100 nM Apamin', 'Pre TRAM-34', 'With 1 μM TRAM-34']
    plot_df = pd.DataFrame({
            'value': np.concatenate(data),
            'group': np.concatenate([[label] * len(d) for label, d in zip(labels, data)])
        })
    
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df,size = 8) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,2,3,4,5])
    ax.set_xticklabels(labels, rotation=45)
    ax.set_xlabel("")
    ax.set_ylabel(r'$\sigma_{V}$')
    #ax.set_yscale('log')

    pairs = [(f'Pre IbTx', f'With 100 nM IbTx'),  
                (f'Pre Apamin', f'With 100 nM Apamin'),
                (f'Pre TRAM-34', f'With 1 μM TRAM-34'),
                ]   
    
    # Use Mann-Whitney with built-in Bonferroni correction
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
    annotator.configure(test='Mann-Whitney', comparisons_correction="Bonferroni", text_format="simple", show_test_name=False)
    annotator.apply_and_annotate()

    fig.savefig(
        Path(fig_save, f"std_comparison_kca.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"std_comparison_kca.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    
    # Calculate p-values for stats saving
    comparisons = [
        ('IbTx', data[0], data[1]),
        ('Apamin', data[2], data[3]),
        ('TRAM-34', data[4], data[5])
    ]

    # Perform Mann-Whitney U test for each pair and collect p-values
    p_values = []
    for name, data1, data2 in comparisons:
        _, p_value = mannwhitneyu(data1, data2, alternative='two-sided')
        p_values.append(p_value)

    # Apply Bonferroni correction
    _, corrected_p_values, _, _ = multipletests(p_values, method='bonferroni')

    # Display results
    for i, (name, _, _) in enumerate(comparisons):
        print(f"{name}: Original p-value = {p_values[i]:.5f}, Bonferroni-corrected p-value = {corrected_p_values[i]:.5f}")
    
    # Save stats
    stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
    stats_save.mkdir(parents=True, exist_ok=True)
    
    stats_file = Path(stats_save, 'std_comparison_kca_stats.txt')
    with open(stats_file, 'w') as f:
        f.write("Voltage Standard Deviation: KCa Channel Blockers Comparison\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"IbTx (100 nM):\n")
        f.write(f"  Pre IbTx - Mean: {np.mean(data[0]):.4f} mV, N: {len(data[0])}\n")
        f.write(f"  With IbTx - Mean: {np.mean(data[1]):.4f} mV, N: {len(data[1])}\n\n")
        
        f.write(f"Apamin (100 nM):\n")
        f.write(f"  Pre Apamin - Mean: {np.mean(data[2]):.4f} mV, N: {len(data[2])}\n")
        f.write(f"  With Apamin - Mean: {np.mean(data[3]):.4f} mV, N: {len(data[3])}\n\n")
        
        f.write(f"TRAM-34 (1 μM):\n")
        f.write(f"  Pre TRAM-34 - Mean: {np.mean(data[4]):.4f} mV, N: {len(data[4])}\n")
        f.write(f"  With TRAM-34 - Mean: {np.mean(data[5]):.4f} mV, N: {len(data[5])}\n\n")
        
        f.write(f"Statistical tests (Mann-Whitney, Bonferroni corrected):\n")
        f.write(f"  IbTx (Pre vs With): p = {corrected_p_values[0]:.2e}\n")
        f.write(f"  Apamin (Pre vs With): p = {corrected_p_values[1]:.2e}\n")
        f.write(f"  TRAM-34 (Pre vs With): p = {corrected_p_values[2]:.2e}\n")
    
    print(f"Stats saved to {stats_file}")