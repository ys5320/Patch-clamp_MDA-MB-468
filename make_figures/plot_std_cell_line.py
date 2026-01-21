'''
Author: your name
Date: 2024-12-04 12:10:59
LastEditTime: 2024-12-04 12:11:00
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_figures\plot_std_cell_line.py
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
                target_file = f'concatenated_std_10min_{subfolder}_pre.npy'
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
        output_file = os.path.join(save_dir, 'concatenated_std_10min_standard.npy')
        if concatenated_data is not None:
            np.save(output_file, concatenated_data)
            print(f"Concatenated data saved to {output_file}")
        else:
            print("No data to save.")
            
    concat_468 = True
    if concat_468:
        # Define the parent directory
        parent_dir = Path(home,'firefly_link/468_patch_clamp/results_profiles/concat_data')

        # Initialize an empty list to hold data
        data_list = []

        # Iterate over subfolders in the parent directory
        for subfolder in os.listdir(parent_dir):
            subfolder_path = os.path.join(parent_dir, subfolder)
            
            # Check if it's a directory
            if os.path.isdir(subfolder_path):
                # Construct the expected file name
                target_file = f'concatenated_std_10min_{subfolder}_pre.npy'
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
        output_file = os.path.join(save_dir, 'concatenated_std_10min_standard.npy')
        if concatenated_data is not None:
            np.save(output_file, concatenated_data)
            print(f"Concatenated data saved to {output_file}")
        else:
            print("No data to save.")


    save_dir = Path(home, f'firefly_link/231_patch_clamp/results_profiles/concat_data/standard')
    save_dir_468 = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/standard')
    data_231 = np.load(Path(save_dir,'concatenated_std_10min_standard.npy'), allow_pickle = True)
    data_468 = np.load(Path(save_dir_468,'concatenated_std_10min_standard.npy'), allow_pickle = True)
    figname = 'std_compare'
    
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([data_231, data_468]),
        'group': ['MDA-MB-231'] * len(data_231) + ['MDA-MB-468'] * len(data_468) 
    })
    print(len(data_231), len(data_468))
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,])
    ax.set_xticklabels(['MDA-MB-231','MDA-MB-468'], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel(r'$\sigma_{V}$')

    pairs = [('MDA-MB-231', 'MDA-MB-468'),  
 
                ]   
    
    # Use Mann-Whitney
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,size = 10)
    annotator.configure(test='Mann-Whitney', text_format="simple", show_test_name=False)
    annotator.apply_and_annotate()

    # Calculate p-value for stats saving
    _, p_value = mannwhitneyu(data_231, data_468, alternative='two-sided')
    
    # Calculate means
    mean_231 = np.mean(data_231)
    mean_468 = np.mean(data_468)

    # Save stats
    stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
    stats_save.mkdir(parents=True, exist_ok=True)

    stats_file = Path(stats_save, 'compare_231_468_std.txt')
    with open(stats_file, 'w') as f:
        f.write("Voltage Standard Deviation Comparison: MDA-MB-231 vs MDA-MB-468\n")
        f.write("="*60 + "\n\n")
        f.write(f"MDA-MB-231:\n")
        f.write(f"  Mean σ_V: {mean_231:.4f} mV\n")
        f.write(f"  N: {len(data_231)}\n\n")
        f.write(f"MDA-MB-468:\n")
        f.write(f"  Mean σ_V: {mean_468:.4f} mV\n")
        f.write(f"  N: {len(data_468)}\n\n")
        f.write(f"Statistical test (Mann-Whitney):\n")
        f.write(f"  p-value: {p_value:.2e}\n")

    print(f"Stats saved to {stats_file}")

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