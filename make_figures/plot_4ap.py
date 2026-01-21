'''
Author: Yilin Sun
Date: 2024-07-05 13:15:46
LastEditTime: 2024-07-16 17:34:14
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_figures\plot_4ap.py
'''
import sys
import os
import glob
import os.path
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from pathlib import Path
from vsd_cancer.functions import stats_functions as statsf
from statannotations.Annotator import Annotator
import scipy.stats as stats
from scipy.stats import mannwhitneyu


home = Path.home()
save_dir = Path(home, 'firefly_link/468_patch_clamp/results_profiles/concat_data')

def plot_4ap(filename,figname,ylabel):
    pre = np.load(Path(save_dir, f'concatenated_{filename}_4-AP_5mM_pre.npy'))
    post = np.load(Path(save_dir, f'concatenated_{filename}_4-AP_5mM_post.npy'))
    washout = np.load(Path(save_dir, f'concatenated_{filename}_4-AP_5mM_washout.npy'))
    
    '''
    density = True
    fig, axarr = plt.subplots(nrows=3)
    c = 0.05
    bins = 50
    axarr[0].hist(
        pre ,
        bins=bins,
        log=False,
        density=density,
        label="Pre 4-AP",
        color=(c, c, c),
    )
    axarr[1].hist(
        post ,
        bins=bins,
        log=False,
        density=density,
        label="With 5 mM 4-AP",
        color=(c, c, c),
    )
    axarr[2].hist(
        washout ,
        bins=bins,
        log=False,
        density=density,
        label="Washout",
        color=(c, c, c),
    )
    axarr[2].set_xlim([-90,0])
    #axarr[0].sharey(axarr[2])
    #axarr[1].sharey(axarr[2])
    axarr[1].sharex(axarr[2])
    axarr[0].sharex(axarr[2])

    axarr[2].set_xlabel('Membrane Potential (mV)',fontsize = 16)
    axarr[1].set_ylabel('Frequency (%)', fontsize = 16)

    fig.savefig(Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure', 'Vcc_hist_filtered_4AP.png'), 
                bbox_inches = 'tight',
                dpi = 300,
                transparent = True)
    fig.savefig(Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure', 'Vcc_hist_filtered_4AP.eps'), 
                bbox_inches = 'tight',
                dpi = 300,
                transparent = True)
    
    #p_pre_post = statsf.bootstrap_test(pre,post)[0]
    #p_pre_wash = statsf.bootstrap_test(washout,pre)[0]
    #p_wash_post = statsf.bootstrap_test(washout,post)[0]

    #print(p_pre_post, p_wash_post, p_pre_wash)
    #print(statsf.bootstrap_test(pre,washout)[0], statsf.bootstrap_test(washout,pre)[0])
    '''
    
    #swarmplot
    fig_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure')
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([pre, post, washout]),
        'group': ['Pre 4-AP'] * len(pre) + ['With 5 mM 4-AP'] * len(post) + ['Washout'] * len(washout)
    })
    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,2])
    ax.set_xticklabels(['Pre 4-AP','With 5 mM 4-AP','Washout'], rotation=45)
    ax.set_xlabel("")
    ax.set_ylabel(f"{ylabel}")

    pairs = [('Pre 4-AP', 'With 5 mM 4-AP'),  
            ('Washout', 'With 5 mM 4-AP'),
            ('Pre 4-AP', 'Washout')
                ]
    
    #pvalues = [statsf.bootstrap_test(pre,post)[0],
    #        statsf.bootstrap_test(washout,post)[0],
    #        statsf.bootstrap_test_2sided(washout,pre)[0]]
    #print(statsf.bootstrap_test(pre,washout)[0])
    #print(pvalues)
    
    #formatted_pvalues = [f"p={p:.2e}" for p in pvalues]

    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
    #annotator.set_custom_annotations(formatted_pvalues)
    #annotator.sebootstrap_mean_diffs(pvalues)
    annotator.configure(test='Mann-Whitney',comparisons_correction="Bonferroni",text_format="simple",show_test_name = False)
    #annotator.sebootstrap_mean_diffs(pvalues).annotate()
    annotator.apply_and_annotate()

    #pf.set_thickaxes(ax, 3)
    #pf.set_all_fontsize(ax, 16)
    fig.savefig(
        Path(fig_save, f"{figname}_4-AP.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"{figname}_4-AP.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    

plot_4ap(filename = 'running_std_50s', figname = 'std_50s_swarmplot',ylabel = 'Standard Deviation')
#plot_4ap(filename = 'running_var_50s', figname = 'var_50s_swarmplot',ylabel = 'Variance')
#plot_4ap(filename = 'Vcc_cc_filtered', figname = 'Vcc_cc_filtered_swarmplot',ylabel = 'Membrane Potential (mV)')