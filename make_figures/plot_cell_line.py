'''
Author: Yilin Sun
Date: 2024-07-02 17:03:58
LastEditTime: 2024-07-11 15:07:33
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_231\make_figures\plot_cell_line.py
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


def plot_density_hist(pre, post, washout, figname):

    density = True
    fig, axarr = plt.subplots(nrows=3)
    c = 0.05
    bins = 50
    axarr[0].hist(
        pre ,
        bins=bins,
        log = False,
        density=density,
        label="MCF-10A",
        color=(c, c, c),
    )
    axarr[1].hist(
        post ,
        bins=bins,
        log = False,
        density=density,
        label="MDA-MB-468",
        color=(c, c, c),
    )
    axarr[2].hist(
        washout ,
        bins=bins,
        log = False,
        density=density,
        label="MDA-MB-231",
        color=(c, c, c),
    )
    #axarr[0].sharey(axarr[1])
    #axarr[2].sharey(axarr[1])
    axarr[0].sharex(axarr[1])
    axarr[2].sharex(axarr[1])

    axarr[2].set_xlabel('Membrane Potential (mV)', fontsize =16)
    axarr[1].set_ylabel('Frequency (%)', fontsize = 16)

    fig.savefig(Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure', f'{figname}.png'), 
                bbox_inches = 'tight',
                dpi = 300,
                transparent = True)
    fig.savefig(Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure', f'{figname}.eps'), 
                bbox_inches = 'tight',
                dpi = 300,
                transparent = True)
    
    stats = False
    if stats:
        p_pre_post = statsf.bootstrap_test(post, pre)[0]
        p_pre_wash = statsf.bootstrap_test(washout, pre)[0]
        p_wash_post = statsf.bootstrap_test(washout, post)[0]

        print('10A-468, 10A-231, 468-231',p_pre_post, p_wash_post, p_pre_wash)
    
    p_pre_post = mannwhitneyu(post, pre)[1]
    p_pre_wash = mannwhitneyu(washout, pre)[1]
    p_wash_post = mannwhitneyu(washout, post)[1]
    print('10A-468, 10A-231, 468-231',p_pre_post, p_wash_post, p_pre_wash)
    
    print(f'finished {figname}')
    
def plot_swarmplot(pre, post, washout, figname,ylabel):
    fig_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure')
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([pre, post, washout]),
        'group': ['MCF-10A'] * len(pre) + ['MDA-MB-468'] * len(post) + ['MDA-MB-231'] * len(washout)
    })
    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,2])
    ax.set_xticklabels(['MCF-10A','MDA-MB-468','MDA-MB-231'], rotation=45)
    ax.set_xlabel("")
    ax.set_ylabel(f"{ylabel}")

    pairs = [('MCF-10A', 'MDA-MB-468'),  
            ('MDA-MB-231', 'MDA-MB-468'),
            ('MCF-10A', 'MDA-MB-231')
                ]  
    ''' 
    pvalues = [statsf.bootstrap_test(post,pre)[0],
            statsf.bootstrap_test(washout,post)[0],
            statsf.bootstrap_test(washout,pre)[0]]
    #print(statsf.bootstrap_test(pre,washout)[0])
    print(pvalues)
    #formatted_pvalues = [f"p={p:.2e}" for p in pvalues]
    '''
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
    #annotator.set_custom_annotations(formatted_pvalues)
    #annotator.set_pvalues(pvalues)
    annotator.configure(test='Mann-Whitney',comparisons_correction="Bonferroni",text_format="simple",show_test_name = False)
    #annotator.set_pvalues(pvalues).annotate()
    annotator.apply_and_annotate()

    #pf.set_thickaxes(ax, 3)
    #pf.set_all_fontsize(ax, 16)
    fig.savefig(
        Path(fig_save, f"{figname}.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"{figname}.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    print(f'finished {figname}')

def plot_stripplot(pre, post, washout, figname,ylabel):
    fig_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure')
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([pre, post, washout]),
        'group': ['MCF-10A'] * len(pre) + ['MDA-MB-468'] * len(post) + ['MDA-MB-231'] * len(washout)
    })
    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    
    ax = sns.stripplot(x='group', y='value',data=plot_df) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,2])
    ax.set_xticklabels(['MCF-10A','MDA-MB-468','MDA-MB-231'], rotation=45)
    ax.set_xlabel("")
    ax.set_ylabel(f"{ylabel}")

    pairs = [('MCF-10A', 'MDA-MB-468'),  
            ('MDA-MB-231', 'MDA-MB-468'),
            ('MCF-10A', 'MDA-MB-231')
                ]   
    ''' 
    pvalues = [statsf.bootstrap_test(post,pre)[0],
            statsf.bootstrap_test(washout,post)[0],
            statsf.bootstrap_test(washout,pre)[0]]
    #print(statsf.bootstrap_test(pre,washout)[0])
    print(pvalues)
    #formatted_pvalues = [f"p={p:.2e}" for p in pvalues]
    '''
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,)
    #annotator.set_custom_annotations(formatted_pvalues)
    #annotator.set_pvalues(pvalues)
    annotator.configure(test='Mann-Whitney',comparisons_correction="Bonferroni",text_format="simple", show_test_name = False)
    #annotator.set_pvalues(pvalues).annotate()
    annotator.apply_and_annotate()

    #pf.set_thickaxes(ax, 3)
    #pf.set_all_fontsize(ax, 16)
    fig.savefig(
        Path(fig_save, f"{figname}.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"{figname}.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    print(f'finished {figname}')



if __name__ == '__main__':
    home = Path.home()
    data_dir_231 = Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data_50s')
    data_dir_468 = Path(home, 'firefly_link/468_patch_clamp/results_profiles/concat_data_50s')
    data_dir_10A = Path(home, 'firefly_link/10A_patch_clamp/results_profiles/concat_data_50s')
    
    data_231 = np.load(Path(data_dir_231, 'concatenated_Vcc_cc_windowed_1s_50s_first.npy'))
    data_468 = np.load(Path(data_dir_468, 'concatenated_Vcc_cc_windowed_1s_50s_first.npy'))
    data_10A = np.load(Path(data_dir_10A, 'concatenated_Vcc_cc_windowed_1s_50s_first.npy'))

    plot_density_hist(data_10A, data_468, data_231, figname = 'Vcc_filtered_hist_50s')
    #plot_swarmplot(data_10A, data_468, data_231, figname = 'Vcc_filtered_swarmplot_50s')
    #plot_stripplot(data_10A, data_468, data_231, figname = 'Vcc_filtered_stripplot_50s')
    '''
    data_231 = np.load(Path(data_dir_231, 'concatenated_running_std_10s_50s_first.npy'))
    data_468 = np.load(Path(data_dir_468, 'concatenated_running_std_10s_10s_first.npy'))
    data_10A = np.load(Path(data_dir_10A, 'concatenated_running_std_10s_50s_first.npy'))
    
    #plot_density_hist(data_10A, data_468, data_231, figname = 'Vcc_filtered_hist_50s')
    plot_swarmplot(data_10A, data_468, data_231, figname = 'running_std_50s_first_swarmplot_10s',ylabel = 'Standard Deviation')
    plot_stripplot(data_10A, data_468, data_231, figname = 'running_std_50s_first_stripplot_10s', ylabel = 'Standard Deviation')
    '''
    #data_231 = np.load(Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data', 'concatenated_Vcc_cc_filtered_pre.npy'))
    #data_468 = np.load(Path(home, 'firefly_link/468_patch_clamp/results_profiles/concat_data', 'concatenated_Vcc_cc_filtered_4-AP_5mM_pre.npy'))
    
    