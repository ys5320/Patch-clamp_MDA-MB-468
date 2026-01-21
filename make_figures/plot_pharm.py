'''
Author: Yilin Sun
Date: 2024-07-02 12:59:50
LastEditTime: 2024-11-15 20:03:00
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_231\make_figures\plot_pharm.py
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
import importlib
importlib.reload(statsf)
print(f"Loading statsf from: {statsf.__file__}")
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

def plot_density_hist(toxin, filename, figname, washout=False):
    washout_file_path = Path(data_dir, f'{filename}_{toxin}_washout.npy')
    
    if washout == True:
        data_post = np.load(Path(data_dir, f'{filename}_{toxin}_post.npy'), allow_pickle=True)
        data_pre = np.load(Path(data_dir, f'{filename}_{toxin}_pre.npy'), allow_pickle=True)
        data_washout = np.load(Path(data_dir, f'{filename}_{toxin}_washout.npy'), allow_pickle=True)
        print(data_post.shape, data_pre.shape)
        print(data_post.min(), data_pre.min(), data_washout.min())
        print(data_post.max(), data_pre.max(), data_washout.max())
        plt.rcParams.update({'font.size': 20})
        
        density = True
        fig, axarr = plt.subplots(nrows=3)
        c = 0.05
        bins = 60
        axarr[0].hist(
            data_pre,
            bins=bins,
            log=False,
            density=density,
            label=f'Pre {toxin}',
            color=(c, c, c),
        )
        axarr[1].hist(
            data_post,
            bins=bins,
            log=False,
            density=density,
            label=f'With {toxin}',
            color=(c, c, c),
        )
        axarr[2].hist(
            data_washout,
            bins=bins,
            log=False,
            density=density,
            label=f'Washout {toxin}',
            color=(c, c, c),
        )
        
        axarr[0].sharex(axarr[1])
        axarr[2].sharex(axarr[1])
        axarr[2].set_xlabel("Membrane Potential (mV)")
        axarr[1].set_ylabel("Density")
        
        fig.tight_layout()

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
        
        # Use 2-sided bootstrap instead of Mann-Whitney
        pvalues = [
            statsf.bootstrap_test_2sided(data_pre, data_post)[0],
            statsf.bootstrap_test_2sided(data_pre, data_washout)[0],
            statsf.bootstrap_test_2sided(data_washout, data_post)[0],
        ]
        
        # Apply Bonferroni correction
        pvalues_corrected = [p * len(pvalues) for p in pvalues]
        
        print(f"Corrected p-values: {pvalues_corrected}")
        
        # Save stats
        mean_pre = np.mean(data_pre)
        mean_post = np.mean(data_post)
        mean_washout = np.mean(data_washout)
        
        stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
        stats_save.mkdir(parents=True, exist_ok=True)
        
        stats_file = Path(stats_save, f'{figname}_stats.txt')
        with open(stats_file, 'w') as f:
            f.write(f"Membrane Potential Distribution: {toxin} Treatment\n")
            f.write("="*60 + "\n\n")
            f.write(f"Pre {toxin}:\n")
            f.write(f"  Mean: {mean_pre:.4f} mV\n")
            f.write(f"  N: {len(data_pre)}\n\n")
            f.write(f"With {toxin}:\n")
            f.write(f"  Mean: {mean_post:.4f} mV\n")
            f.write(f"  N: {len(data_post)}\n\n")
            f.write(f"Washout:\n")
            f.write(f"  Mean: {mean_washout:.4f} mV\n")
            f.write(f"  N: {len(data_washout)}\n\n")
            f.write(f"Statistical tests (2-sided bootstrap, Bonferroni corrected):\n")
            f.write(f"  Pre vs Post: p = {pvalues_corrected[0]:.2e}\n")
            f.write(f"  Pre vs Washout: p = {pvalues_corrected[1]:.2e}\n")
            f.write(f"  Washout vs Post: p = {pvalues_corrected[2]:.2e}\n")
        
        print(f"Stats saved to {stats_file}")

    else:
        data_post = np.load(Path(data_dir, f'{filename}_{toxin}_post.npy'), allow_pickle=True)
        data_pre = np.load(Path(data_dir, f'{filename}_{toxin}_pre.npy'), allow_pickle=True)
        print(data_post.shape, data_pre.shape)
        print(data_post.mean(), data_pre.mean())
        print(np.median(data_post), np.median(data_pre))
        plt.rcParams.update({'font.size': 20})
        
        density = True
        fig, axarr = plt.subplots(nrows=2)
        c = 0.05
        bins = 60
        axarr[0].hist(
            data_pre,
            bins=bins,
            log=False,
            density=density,
            label=f'Pre {toxin}',
            color=(c, c, c),
        )
        axarr[1].hist(
            data_post,
            bins=bins,
            log=False,
            density=density,
            label=f'With {toxin}',
            color=(c, c, c),
        )
        
        axarr[1].set_xlim([-70, 0])
        axarr[0].sharex(axarr[1])
        
        axarr[1].set_xlabel("Membrane Potential (mV)")
        axarr[0].set_ylabel("Density")
        axarr[1].set_ylabel("Density")
        
        fig.tight_layout()

        fig.savefig(
            Path(fig_save, f"{figname}_nowashout.png"),
            bbox_inches="tight",
            dpi=300,
            transparent=True,
        )
        fig.savefig(
            Path(fig_save, f"{figname}_nowashout.eps"),
            bbox_inches="tight",
            dpi=300,
            transparent=True,
        )
        
        # Use 2-sided bootstrap
        p_value = statsf.bootstrap_test_2sided(data_pre, data_post)[0]
        print(f"Bootstrap test p-value: {p_value}")
        
        # Save stats
        mean_pre = np.mean(data_pre)
        mean_post = np.mean(data_post)
        
        stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
        stats_save.mkdir(parents=True, exist_ok=True)
        
        stats_file = Path(stats_save, f'{figname}_nowashout_stats.txt')
        with open(stats_file, 'w') as f:
            f.write(f"Membrane Potential Distribution: {toxin} Treatment\n")
            f.write("="*60 + "\n\n")
            f.write(f"Pre {toxin}:\n")
            f.write(f"  Mean: {mean_pre:.4f} mV\n")
            f.write(f"  N: {len(data_pre)}\n\n")
            f.write(f"With {toxin}:\n")
            f.write(f"  Mean: {mean_post:.4f} mV\n")
            f.write(f"  N: {len(data_post)}\n\n")
            f.write(f"Statistical test (2-sided bootstrap):\n")
            f.write(f"  p-value: {p_value:.2e}\n")
        
        print(f"Stats saved to {stats_file}")


def plot_swarmplot(toxin, filename, ylabel, figname, washout=False):
    if washout:
        data_pre = np.load(Path(data_dir, f'{filename}_{toxin}_pre.npy'))
        data_post = np.load(Path(data_dir, f'{filename}_{toxin}_post.npy'))
        data_washout = np.load(Path(data_dir, f'{filename}_{toxin}_washout.npy'))
        print(data_pre, data_post, data_washout)

        plot_df = pd.DataFrame({
            'value': np.concatenate([data_pre, data_post, data_washout]),
            'group': [f'pre {toxin}'] * len(data_pre) + [f'with {toxin}'] * len(data_post) + [f'{toxin} washout'] * len(data_washout)
        })
        plt.rcParams.update({'font.size': 20})
        fig, ax = plt.subplots()
        
        ax = sns.swarmplot(x='group', y='value', data=plot_df, size=8)
        ax.spines.right.set_visible(False)
        ax.spines.top.set_visible(False)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f'Pre {toxin}', f'With {toxin}', f'{toxin} Washout'], rotation=45)
        ax.set_xlabel("")
        ax.set_ylabel(f"{ylabel}")
        
        # Set log scale if toxin is A01_50uM
        if toxin == 'A01_50uM':
            ax.set_yscale('log')

        pairs = [(f'pre {toxin}', f'with {toxin}'),
                 (f'with {toxin}', f'{toxin} washout'),
                 (f'pre {toxin}', f'{toxin} washout')]

        annotator = Annotator(ax, pairs, x='group', y='value', data=plot_df)
        annotator.configure(test='Mann-Whitney', comparisons_correction="Bonferroni", text_format="simple", show_test_name=False)
        annotator.apply_and_annotate()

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
        
        # Get p-values for saving stats (always use raw data)
        from scipy.stats import mannwhitneyu
        from statsmodels.stats.multitest import multipletests
        
        comparisons = [
            (data_pre, data_post),
            (data_post, data_washout),
            (data_pre, data_washout)
        ]
        
        pvalues = []
        for data1, data2 in comparisons:
            _, p_value = mannwhitneyu(data1, data2, alternative='two-sided')
            pvalues.append(p_value)
        
        # Apply Bonferroni correction
        _, pvalues_corrected, _, _ = multipletests(pvalues, method='bonferroni')
        
        # Save stats
        mean_pre = np.mean(data_pre)
        mean_post = np.mean(data_post)
        mean_washout = np.mean(data_washout)
        
        stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
        stats_save.mkdir(parents=True, exist_ok=True)
        
        stats_file = Path(stats_save, f'{figname}_stats.txt')
        with open(stats_file, 'w') as f:
            f.write(f"{ylabel}: {toxin} Treatment\n")
            f.write("="*60 + "\n\n")
            f.write(f"Pre {toxin}:\n")
            f.write(f"  Mean: {mean_pre:.4f}\n")
            f.write(f"  N: {len(data_pre)}\n\n")
            f.write(f"With {toxin}:\n")
            f.write(f"  Mean: {mean_post:.4f}\n")
            f.write(f"  N: {len(data_post)}\n\n")
            f.write(f"Washout:\n")
            f.write(f"  Mean: {mean_washout:.4f}\n")
            f.write(f"  N: {len(data_washout)}\n\n")
            f.write(f"Statistical tests (Mann-Whitney, Bonferroni corrected):\n")
            f.write(f"  Pre vs Post: p = {pvalues_corrected[0]:.2e}\n")
            f.write(f"  Post vs Washout: p = {pvalues_corrected[1]:.2e}\n")
            f.write(f"  Pre vs Washout: p = {pvalues_corrected[2]:.2e}\n")
        
        print(f"Stats saved to {stats_file}")
        
    else:
        data_pre = np.load(Path(data_dir, f'{filename}_{toxin}_pre.npy'))
        data_post = np.load(Path(data_dir, f'{filename}_{toxin}_post.npy'))

        plot_df = pd.DataFrame({
            'value': np.concatenate([data_pre, data_post]),
            'group': [f'Pre {toxin}'] * len(data_pre) + [f'With {toxin}'] * len(data_post)
        })
        plt.rcParams.update({'font.size': 20})
        fig, ax = plt.subplots()
        
        ax = sns.swarmplot(x='group', y='value', data=plot_df, size=10)
        ax.spines.right.set_visible(False)
        ax.spines.top.set_visible(False)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f'Pre {toxin}', f'With {toxin}'], rotation=45)
        ax.set_xlabel("")
        ax.set_ylabel(f"{ylabel}")
        
        # Set log scale if toxin is A01_50uM
        if toxin == 'A01_50uM':
            ax.set_yscale('log')

        pairs = [(f'Pre {toxin}', f'With {toxin}')]

        annotator = Annotator(ax, pairs, x='group', y='value', data=plot_df)
        annotator.configure(test='Mann-Whitney', text_format="simple", show_test_name=False)
        annotator.apply_and_annotate()

        fig.savefig(
            Path(fig_save, f"{figname}_nowashout.png"),
            bbox_inches="tight",
            dpi=300,
            transparent=True,
        )
        fig.savefig(
            Path(fig_save, f"{figname}_nowashout.eps"),
            bbox_inches="tight",
            dpi=300,
            transparent=True,
        )
        
        # Get p-value for saving stats (always use raw data)
        from scipy.stats import mannwhitneyu
        _, p_value = mannwhitneyu(data_pre, data_post, alternative='two-sided')
        
        # Save stats
        mean_pre = np.mean(data_pre)
        mean_post = np.mean(data_post)
        
        stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
        stats_save.mkdir(parents=True, exist_ok=True)
        
        stats_file = Path(stats_save, f'{figname}_nowashout_stats.txt')
        with open(stats_file, 'w') as f:
            f.write(f"{ylabel}: {toxin} Treatment\n")
            f.write("="*60 + "\n\n")
            f.write(f"Pre {toxin}:\n")
            f.write(f"  Mean: {mean_pre:.4f}\n")
            f.write(f"  N: {len(data_pre)}\n\n")
            f.write(f"With {toxin}:\n")
            f.write(f"  Mean: {mean_post:.4f}\n")
            f.write(f"  N: {len(data_post)}\n\n")
            f.write(f"Statistical test (Mann-Whitney):\n")
            f.write(f"  p-value: {p_value:.2e}\n")
        
        print(f"Stats saved to {stats_file}")
        
def plot_2dhist(toxin, filename_x, filename_y, figname, xlabel, ylabel):
    washout_file_path = Path(data_dir,f'{filename_y}_{toxin}_washout.npy')
    if toxin == 'TTX_10uM' or toxin == '4AP_5mM':
        data_post_x = np.load(Path(data_dir,f'{filename_x}_{toxin}_post.npy'), allow_pickle = True)
        data_pre_x = np.load(Path(data_dir,f'{filename_x}_{toxin}_pre.npy'), allow_pickle = True)
        data_washout_x = np.load(Path(data_dir,f'{filename_x}_{toxin}_washout.npy'), allow_pickle = True)
        data_post_y = np.load(Path(data_dir,f'{filename_y}_{toxin}_post.npy'), allow_pickle = True)
        data_pre_y = np.load(Path(data_dir,f'{filename_y}_{toxin}_pre.npy'), allow_pickle = True)
        data_washout_y = np.load(Path(data_dir,f'{filename_y}_{toxin}_washout.npy'), allow_pickle = True)
        
        #print(data_post.min(), data_pre.min(), data_washout.min())
        plt.rcParams.update({'font.size': 16})
        gs = gridspec.GridSpec(1,3)
        gs.update(wspace=0.3, hspace=0.3)

        fig, axarr = plt.subplots(figsize = (15,5))

        ax0 = plt.subplot(gs[0])
        h = ax0.hist2d(
            x = data_pre_x, y = data_pre_y, 
            bins = [60,60],
            norm = 'log'
        )
        plt.colorbar(h[3])
        ax0.set_ylabel(f"{ylabel}")
        ax0.set_xlabel(f"{xlabel}")
        ax0.set_title(f'pre {toxin}')
        
        ax1 = plt.subplot(gs[1])
        h2 = ax1.hist2d(
            x = data_post_x, y = data_post_y, 
            bins = [60,60],
            norm = 'log')
        plt.colorbar(h2[3])
        ax1.set_ylabel(f"{ylabel}")
        ax1.set_xlabel(f"{xlabel}")
        ax1.set_title(f'with {toxin}')
        
        ax2 = plt.subplot(gs[2])
        h3 = ax2.hist2d(
            x = data_washout_x, y = data_washout_y, 
            bins = [60,60],
            norm = 'log'
        )
        plt.colorbar(h3[3])
        ax2.set_ylabel(f"{ylabel}")
        ax2.set_xlabel(f"{xlabel}")
        ax2.set_title(f'{toxin} washout')
        
        #fig.tight_layout()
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
    else:
        data_post_x = np.load(Path(data_dir,f'{filename_x}_{toxin}_post.npy'), allow_pickle = True)
        data_pre_x = np.load(Path(data_dir,f'{filename_x}_{toxin}_pre.npy'), allow_pickle = True)
        data_post_y = np.load(Path(data_dir,f'{filename_y}_{toxin}_post.npy'), allow_pickle = True)
        data_pre_y = np.load(Path(data_dir,f'{filename_y}_{toxin}_pre.npy'), allow_pickle = True)
        
        #print(data_post.min(), data_pre.min(), data_washout.min())
        plt.rcParams.update({'font.size': 16})
        gs = gridspec.GridSpec(1,2)
        gs.update(wspace=0.3, hspace=0.3)

        fig, axarr = plt.subplots(figsize = (10,5))

        ax0 = plt.subplot(gs[0])
        h = ax0.hist2d(
            x = data_pre_x, y = data_pre_y, 
            bins = [60,60],
            norm = 'log'
        )
        plt.colorbar(h[3])
        ax0.set_ylabel(f"{ylabel}")
        ax0.set_xlabel(f"{xlabel}")
        ax0.set_title(f'pre {toxin}')
        
        ax1 = plt.subplot(gs[1])
        h2 = ax1.hist2d(
            x = data_post_x, y = data_post_y, 
            bins = [60,60],
            norm = 'log')
        plt.colorbar(h2[3])
        ax1.set_ylabel(f"{ylabel}")
        ax1.set_xlabel(f"{xlabel}")
        ax1.set_title(f'with {toxin}')
        
        #fig.tight_layout()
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

def plot_swarmplot_npy(toxin, filename, ylabel, figname):
    if toxin == 'TTX_10uM' or toxin == '4AP_5mM':
        data_pre = np.load(Path(data_dir, f'concatenated_pre_{filename}_{toxin}.npy'))
        data_post = np.load(Path(data_dir, f'concatenated_post_{filename}_{toxin}.npy'))
        data_washout = np.load(Path(data_dir, f'concatenated_washout_{filename}_{toxin}.npy'))

        # Create a DataFrame
        plot_df = pd.DataFrame({
            'value': np.concatenate([data_pre, data_post, data_washout]),
            'group': [f'pre {toxin}'] * len(data_pre) + [f'with {toxin}'] * len(data_post) + [f'{toxin} washout'] * len(data_washout)
        })
        plt.rcParams.update({'font.size': 16})
        fig, ax = plt.subplots()
        
        ax = sns.swarmplot(x='group', y='value',data=plot_df) 
        ax.spines.right.set_visible(False)
        ax.spines.top.set_visible(False)
        ax.set_xticks([0,1,2])
        ax.set_xticklabels([f'pre {toxin}',f'with {toxin}', f'{toxin} washout'], rotation=45)
        ax.set_xlabel("")
        ax.set_ylabel(f"{ylabel}")

        pairs = [(f'pre {toxin}', f'with {toxin}'),  
                 (f'with {toxin}', f'{toxin} washout'), 
                 (f'pre {toxin}', f'{toxin} washout')
                    ]   
        pvalues = [statsf.bootstrap_test(data_pre,data_post)[0],
                   statsf.bootstrap_test(data_washout,data_post)[0],
                   statsf.bootstrap_test(data_pre,data_washout)[0],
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
    else:
        data_pre = np.load(Path(data_dir, f'concatenated_pre_{filename}_{toxin}.npy'))
        data_post = np.load(Path(data_dir, f'concatenated_post_{filename}_{toxin}.npy'))

        # Create a DataFrame
        plot_df = pd.DataFrame({
            'value': np.concatenate([data_pre, data_post]),
            'group': [f'pre {toxin}'] * len(data_pre) + [f'with {toxin}'] * len(data_post)
        })
        plt.rcParams.update({'font.size': 16})
        fig, ax = plt.subplots()
        
        ax = sns.swarmplot(x='group', y='value',data=plot_df) 
        ax.spines.right.set_visible(False)
        ax.spines.top.set_visible(False)
        ax.set_xticks([0,1])
        ax.set_xticklabels([f'pre {toxin}',f'with {toxin}'], rotation=45)
        ax.set_xlabel("")
        ax.set_ylabel(f"{ylabel}")

        pairs = [(f'pre {toxin}', f'with {toxin}'),  
                    ]   
        pvalues = [statsf.bootstrap_test(data_pre,data_post)[0],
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


if __name__ == '__main__':
    home = Path.home()
    #df = pd.read_csv(Path(home,'firefly_link/231_patch_clamp/patch_468', 'patch_468.csv' ))
    #df = df[df.use == 'y']
    #toxins = df.expt.unique()
    #toxins = ['A01_50uM']
    #toxins = ['4-AP_5mM']
    #toxins = ['TRAM-34_1uM']
    toxins = ['DMSO_0.1%']
    for toxin in toxins:
        data_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/{toxin}')
        fig_save = Path(home, f'firefly_link/468_patch_clamp/results_profiles/figure/{toxin}')

        plot_density_hist(toxin = toxin, filename = 'concatenated_Vcc_cc_windowed_1s', figname = f'Vcc_hist_{toxin}', washout = False)

        plot_swarmplot(toxin = toxin, filename = 'concatenated_std_10min', ylabel = r'$\sigma_{V}$', figname = f'std_{toxin}', washout = False)
    