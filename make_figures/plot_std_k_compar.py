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
    toxins = ['TEA_1mM','TEA_10mM','4-AP_40uM','4-AP_5mM']
    fig_save = Path(home, f'firefly_link/468_patch_clamp/results_profiles/figure/4-AP_5mM')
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
    
    data.append(np.load(Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/4-AP_5mM', f'concatenated_std_10min_{toxin}_washout.npy')))
    
    labels = ['Pre 1 mM TEA', 'With 1 mM TEA', 'Pre 10 mM TEA', 'With 10 mM TEA', 
              'Pre 40 μM 4-AP', 'With 40 μM 4-AP', 'Pre 5 mM 4-AP', 'With 5 mM 4-AP','Washout 5 mM 4-AP']
    plot_df = pd.DataFrame({
            'value': np.concatenate(data),
            'group': np.concatenate([[label] * len(d) for label, d in zip(labels, data)])
        })
    
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df,size = 10) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,2,3,4,5,6,7,8])
    ax.set_xticklabels(labels, rotation=45)
    ax.set_xlabel("")
    ax.set_ylabel(r'$\sigma_{V}$')
    #ax.set_yscale('log')

    pairs = [(f'Pre 1 mM TEA', 'With 1 mM TEA'),  
                (f'Pre 10 mM TEA', 'With 10 mM TEA'),
                (f'Pre 40 μM 4-AP', 'With 40 μM 4-AP'),
                ('Pre 5 mM 4-AP','With 5 mM 4-AP'),
                ('Washout 5 mM 4-AP','With 5 mM 4-AP'),
                ('Washout 5 mM 4-AP','Pre 5 mM 4-AP')
                ]   
    pvalues = [statsf.bootstrap_test(data[0],data[1])[0],
                statsf.bootstrap_test(data[2],data[3])[0],
                statsf.bootstrap_test(data[4],data[5])[0],
                statsf.bootstrap_test(data[6],data[7])[0],
                statsf.bootstrap_test(data[8],data[7])[0],
                statsf.bootstrap_test(data[8],data[6])[0],
    ]

    formatted_pvalues = [f"p={p:.2e}" for p in pvalues]
    print(formatted_pvalues)
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
    #annotator.set_custom_annotations(formatted_pvalues)
    #annotator.set_pvalues(pvalues)
    annotator.configure(text_format="simple")
    annotator.set_pvalues(pvalues).annotate()
    #annotator.annotate()

    #pf.set_thickaxes(ax, 3)
    #pf.set_all_fontsize(ax, 16)
    fig.savefig(
        Path(fig_save, f"std_comparison_k.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"std_comparison_k.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    comparisons = [
        ('1mM TEA', data[0],data[1]),
        ('10mM TEA', data[2],data[3]),
        ('40uM 4-AP', data[4],data[5]),
        ('5mM 4-AP', data[6],data[7])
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