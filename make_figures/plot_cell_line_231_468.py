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
    data_dir_231 = Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data')
    data_dir_468 = Path(home, 'firefly_link/468_patch_clamp/results_profiles/concat_data')
    fig_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure/compare_231')
    
    concat_231 = True
    if concat_231:
        # Define the parent directory
        parent_dir = Path(home,'firefly_link/231_patch_clamp/results_profiles/concat_data')

        # Initialize an empty list to hold data
        data_list = []

        # Iterate over subfolders in the parent directory
        for subfolder in os.listdir(parent_dir):
            subfolder_path = os.path.join(parent_dir, subfolder)
            
            # Check if it's a directory
            if os.path.isdir(subfolder_path):
                # Construct the expected file name
                target_file = f'concatenated_Vcc_cc_windowed_1s_{subfolder}_pre.npy'
                file_path = os.path.join(subfolder_path, target_file)
                
                # Check if the file exists
                if os.path.isfile(file_path):
                    # Load the numpy file and append its contents to the list
                    data = np.load(file_path)
                    data_list.append(data)

        # Concatenate all the loaded arrays
        if data_list:
            concatenated_data = np.concatenate(data_list, axis=0)  # Adjust axis as needed
            print("Concatenation successful!")
        else:
            concatenated_data = None
            print("No valid files found for concatenation.")
        save_dir = Path(parent_dir,'standard')
        # Optionally save the concatenated data to a new file
        output_file = os.path.join(save_dir, 'concatenated_Vcc_cc_windowed_1s_standard.npy')
        if concatenated_data is not None:
            np.save(output_file, concatenated_data)
            print(f"Concatenated data saved to {output_file}")
        else:
            print("No data to save.")


    save_dir = Path(home, f'firefly_link/231_patch_clamp/results_profiles/concat_data/standard')
    save_dir_468 = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/standard')
    data_231 = np.load(Path(save_dir,'concatenated_Vcc_cc_windowed_1s_standard.npy'), allow_pickle = True)
    data_468 = np.load(Path(save_dir_468,'concatenated_Vcc_cc_windowed_1s_standard.npy'), allow_pickle = True)
    print(data_231.min(),data_231.max(),data_468.min(),data_468.max(),data_231.mean(),data_468.mean())
    figname = 'Vcc_hist_comparison'
    
    plt.rcParams.update({'font.size': 20})
    density = True
    fig, axarr = plt.subplots(nrows=2)
    c = 0.05
    bins = 60
    axarr[0].hist(
        data_231 ,
        bins=bins,
        log = False,
        density=density,
        label=f'MDA-MB-231',
        color=(c, c, c),
    )
    axarr[1].hist(
        data_468 ,
        bins=bins,
        log = False,
        density=density,
        label=f'MDA-MB-468',
        color=(c, c, c),
    )
    #axarr[0].sharey(axarr[1])
    #axarr[2].sharey(axarr[1])
    axarr[1].set_xlim([-100,10])
    axarr[0].sharex(axarr[1])
    #axarr[2].sharex(axarr[1])
    #ax.spines.right.set_visible(False)
    #ax.spines.top.set_visible(False)
    #ax.set_xticks(range(len(lines)))
    #ax.set_xticklabels(names, rotation=90)
    axarr[1].set_xlabel("V (mV)")
    axarr[1].set_ylabel("Density")
    #pf.set_thickaxes(ax, 3)
    #pf.set_all_fontsize(ax, 16)

    # Combine handles and labels from both axes
    #handles, labels = ax.get_legend_handles_labels()

    # Create a single legend
    #ax.legend(handles, labels, loc='upper right',frameon = False)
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
    
    # Use 2-sided bootstrap
    pvalues = [statsf.bootstrap_test_2sided(data_231, data_468)[0]]
    print(f"Bootstrap p-value: {pvalues[0]:.5f}")
    
    # Save stats
    mean_231 = np.mean(data_231)
    mean_468 = np.mean(data_468)
    
    stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
    stats_save.mkdir(parents=True, exist_ok=True)
    
    stats_file = Path(stats_save, 'Vcc_hist_comparison_stats.txt')
    with open(stats_file, 'w') as f:
        f.write("Membrane Potential Distribution: MDA-MB-231 vs MDA-MB-468\n")
        f.write("="*60 + "\n\n")
        f.write(f"MDA-MB-231:\n")
        f.write(f"  Mean: {mean_231:.4f} mV\n")
        f.write(f"  N: {len(data_231)}\n\n")
        f.write(f"MDA-MB-468:\n")
        f.write(f"  Mean: {mean_468:.4f} mV\n")
        f.write(f"  N: {len(data_468)}\n\n")
        f.write(f"Statistical test (2-sided bootstrap):\n")
        f.write(f"  p-value: {pvalues[0]:.2e}\n")
    
    print(f"Stats saved to {stats_file}")