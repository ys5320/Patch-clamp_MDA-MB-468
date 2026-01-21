'''
Author: Yilin
Date: 2024-11-25 20:18:23
LastEditTime: 2024-11-25 20:35:33
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_figures\plot_density_standard.py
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
from scipy.stats import gaussian_kde

if __name__ == '__main__':
    home = Path.home()
    df = pd.read_csv(Path(home,'firefly_link/468_patch_clamp/patch_468', 'patch_468.csv' ))
    df = df[df.use == 'y']
    fig_save = Path(home,'firefly_link/468_patch_clamp/results_profiles/figure/standard')
    concat = False
    if concat:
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


    save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/standard')
    data = np.load(Path(save_dir,'concatenated_Vcc_cc_windowed_1s_standard.npy'), allow_pickle = True)
    # Update font size
    plt.rcParams.update({'font.size': 20})

    # Create figure and axis
    fig, ax = plt.subplots()

    # Compute KDE for 'data'
    kde_10A = gaussian_kde(data)
    x_10A = np.linspace(min(data), max(data), 100)
    y_10A = kde_10A(x_10A)

    # Plot KDE for 'data'
    ax.plot(x_10A, y_10A)

    # Set labels
    ax.set_xlabel("Membrane Potential (mV)")
    ax.set_ylabel("Density")

    # Hide unnecessary spines
    ax.spines.top.set_visible(False)
    ax.spines.right.set_visible(False)

    # Combine handles and labels from both plots
    handles, labels = ax.get_legend_handles_labels()

    # Create a single legend
    #ax.legend(handles, labels, loc='upper center', frameon=False)
    
    fig.savefig(
        Path(fig_save, f"Vcc_histdensity_curve.png"),
        bbox_inches="tight",
        #dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"Vcc_histdensity_curve.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    
    fig, ax = plt.subplots()
    # Plot the histogram for 'data_10A' on the data_231 y-axis
    counts1, bins1, patches1 = ax.hist(data, density = True, bins=60)


    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    #ax.set_xticks(range(len(lines)))
    #ax.set_xticklabels(names, rotation=90)
    ax.set_xlabel("Membrane Potential (mV)")
    ax.set_ylabel("Density")
    #ax.set_yscale('log')
    #pf.set_thickaxes(ax, 3)
    #pf.set_all_fontsize(ax, 16)

    # Combine handles and labels from both axes
    #handles, labels = ax.get_legend_handles_labels()

    # Create a single legend
    #ax.legend(handles, labels, loc='upper center',frameon = False)

    fig.savefig(
        Path(fig_save, f"Vcc_hist.png"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"Vcc_hist.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )