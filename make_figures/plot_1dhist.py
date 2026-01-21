'''
Author: Yilin Sun
Date: 2024-06-30 23:11:06
LastEditTime: 2024-11-12 16:59:57
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_231\make_figures\plot_1dhist.py
'''
import sys
import os
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from pathlib import Path
from scipy.stats import gaussian_kde

def plot_density_hist():
    home = Path.home()
    data_dir = Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data')
    fig_save = Path(home, 'firefly_link/231_patch_clamp/results_profiles/figure')

    data_10A = np.load(Path(home, 'firefly_link/10A_patch_clamp/results_profiles/concat_data_50s','concatenated_Vcc_cc_filtered_50s_first.npy'), allow_pickle = True)
    data_231 = np.load(Path(data_dir,'concatenated_Vcc_cc_filtered_pre.npy'), allow_pickle = True)
    print(data_10A.shape, data_231.shape)
    print(data_10A.min(), data_231.min())
    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    # Plot the histogram for 'data_10A' on the data_231 y-axis
    counts1, bins1, patches1 = ax.hist(data_10A, density = True, bins=30, alpha=0.8, label='MCF-10A', color='#1f77b4')


    # Plot the histogram for 'data_231' on the right y-axis
    counts2, bins2, patches2 = ax.hist(data_231, density = True, bins=60, alpha=0.8, label='MDA-MB-231', color='#ff7f0e')


    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    #ax.set_xticks(range(len(lines)))
    #ax.set_xticklabels(names, rotation=90)
    ax.set_xlabel("Resting Potential (mV)")
    ax.set_ylabel("Density")
    #pf.set_thickaxes(ax, 3)
    #pf.set_all_fontsize(ax, 16)

    # Combine handles and labels from both axes
    handles, labels = ax.get_legend_handles_labels()

    # Create a single legend
    ax.legend(handles, labels, loc='upper center',frameon = False)

    fig.savefig(
        Path(fig_save, f"Vcc_hist_cell_line_density_hist.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"Vcc_hist_cell_line_density_hist.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )

def plot_density_curve():
    
    # Paths
    home = Path.home()
    data_dir = Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data')
    fig_save = Path(home, 'firefly_link/231_patch_clamp/results_profiles/figure')

    # Load data
    data_10A = np.load(Path(home, 'firefly_link/10A_patch_clamp/results_profiles', 'concat_data_50s', 'concatenated_Vcc_cc_filtered_50s_first.npy'), allow_pickle=True)
    data_231 = np.load(Path(data_dir, 'concatenated_Vcc_cc_filtered_pre.npy'), allow_pickle=True)
    print(data_10A.shape, data_231.shape)
    print(data_10A.min(), data_231.min())

    # Update font size
    plt.rcParams.update({'font.size': 16})

    # Create figure and axis
    fig, ax = plt.subplots()

    # Compute KDE for 'data_10A'
    kde_10A = gaussian_kde(data_10A)
    x_10A = np.linspace(min(data_10A), max(data_10A), 100)
    y_10A = kde_10A(x_10A)

    # Plot KDE for 'data_10A'
    ax.plot(x_10A, y_10A, label='MCF-10A', color='#1f77b4')

    # Compute KDE for 'data_231'
    kde_231 = gaussian_kde(data_231)
    x_231 = np.linspace(min(data_231), max(data_231), 100)
    y_231 = kde_231(x_231)

    # Plot KDE for 'data_231'
    ax.plot(x_231, y_231, label='MDA-MB-231', color='#ff7f0e')

    # Set labels
    ax.set_xlabel("V (mV)")
    ax.set_ylabel("Density")

    # Hide unnecessary spines
    ax.spines.top.set_visible(False)
    ax.spines.right.set_visible(False)

    # Combine handles and labels from both plots
    handles, labels = ax.get_legend_handles_labels()

    # Create a single legend
    ax.legend(handles, labels, loc='upper center', frameon=False)
    
    fig.savefig(
        Path(fig_save, f"Vcc_hist_cell_line_density_curve.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"Vcc_hist_cell_line_density_curve.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    

if __name__ == '__main__':
    #plot_density_curve()
    #plot_density_hist()