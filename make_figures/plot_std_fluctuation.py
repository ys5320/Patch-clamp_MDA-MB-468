import sys
import os
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from pathlib import Path
from statannotations.Annotator import Annotator
from vsd_cancer.functions import stats_functions as statsf

if __name__ == '__main__':
    home = Path.home()
    df = pd.read_csv(Path(home,'firefly_link/468_patch_clamp/patch_468', 'patch_468.csv' ))
    df = df[df.use == 'y']
    fig_save = Path(home,'firefly_link/468_patch_clamp/results_profiles/figure/standard')
    concat = False
    if concat:
        # Define the parent directory
        parent_dir = Path(home,'firefly_link/468_patch_clamp/results_profiles')

        # Initialize an empty list to hold data
        pre_depo = []
        pre_hypo = []
        # Iterate over subfolders in the parent directory
        for subfolder in os.listdir(parent_dir):
            subfolder_path = os.path.join(parent_dir, subfolder)
            
            # Check if it's a directory
            if os.path.isdir(subfolder_path):
                # Construct the expected file name
                pre_depo_file = f'std_upper.npy'
                pre_depo_file_path = os.path.join(subfolder_path, pre_depo_file)
                pre_hypo_file = f'std_lower.npy'
                pre_hypo_file_path = os.path.join(subfolder_path, pre_hypo_file)
                # Check if the file exists
                if os.path.isfile(pre_depo_file_path):
                    # Load the numpy file and append its contents to the list
                    data = np.load(pre_depo_file_path)
                    pre_depo.append(data)
                # Check if the file exists
                if os.path.isfile(pre_hypo_file_path):
                    # Load the numpy file and append its contents to the list
                    data = np.load(pre_hypo_file_path)
                    pre_hypo.append(data)

        # Concatenate all the loaded arrays
        if pre_depo:
            concat_pre_depo = np.concatenate(pre_depo, axis=0)  # Adjust axis as needed
            print("Concatenation successful!")
        else:
            concat_pre_depo = None
            print("No valid files found for concatenation.")
        # Concatenate all the loaded arrays
        if pre_hypo:
            concat_pre_hypo = np.concatenate(pre_hypo, axis=0)  # Adjust axis as needed
            print("Concatenation successful!")
        else:
            concat_pre_hypo = None
            print("No valid files found for concatenation.")

        # Optionally save the concatenated data to a new file
        save_dir = Path(parent_dir, 'concat_data','standard')
        output_pre_depo = os.path.join(save_dir, 'concatenated_std_depo.npy')
        if concat_pre_depo is not None:
            np.save(output_pre_depo, concat_pre_depo)
            print(f"Concatenated data saved to {output_pre_depo}")
        else:
            print("No data to save.")
        output_pre_hypo = os.path.join(save_dir, 'concatenated_std_hypo.npy')
        if concat_pre_hypo is not None:
            np.save(output_pre_hypo, concat_pre_hypo)
            print(f"Concatenated data saved to {output_pre_hypo}")
        else:
            print("No data to save.")


    save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/standard')
    pre_depo = np.load(Path(save_dir,f'concatenated_std_depo.npy'),allow_pickle = True)
    pre_hypo = np.load(Path(save_dir,f'concatenated_std_hypo.npy'),allow_pickle = True)
    pre_hypo = pre_hypo[pre_hypo<10]
    print(pre_depo.shape, pre_hypo.shape)
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([pre_depo, pre_hypo]),
        'group': ['Pre Depo'] * len(pre_depo) + ['Pre Hypo'] * len(pre_hypo) 
    })
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
    
    ax = sns.swarmplot(x='group', y='value',data=plot_df,size = 6) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,])
    ax.set_xticklabels(['Depolarized', 'Hyperpolarized'], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel(r'$\sigma_{V}$')
    #ax.set_yscale('log')

    pairs = [ 
             ('Pre Depo', 'Pre Hypo'), 
                ]   
    
    pvalues = [statsf.bootstrap_test_2sided(pre_depo,pre_hypo)[0],
    ]

    formatted_pvalues = [f"p={p:.2e}" for p in pvalues]
    
    # Calculate means
    mean_depo = np.mean(pre_depo)
    mean_hypo = np.mean(pre_hypo)

    # Save stats
    stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
    stats_save.mkdir(parents=True, exist_ok=True)

    stats_file = Path(stats_save, 'std_depo_hypo.txt')
    with open(stats_file, 'w') as f:
        f.write("Voltage Standard Deviation: Depolarized vs Hyperpolarized\n")
        f.write("="*60 + "\n\n")
        f.write(f"Depolarized:\n")
        f.write(f"  Mean σ_V: {mean_depo:.4f} mV\n")
        f.write(f"  N: {len(pre_depo)}\n\n")
        f.write(f"Hyperpolarized:\n")
        f.write(f"  Mean σ_V: {mean_hypo:.4f} mV\n")
        f.write(f"  N: {len(pre_hypo)}\n\n")
        f.write(f"Statistical test (2-sided bootstrap):\n")
        f.write(f"  p-value: {pvalues[0]:.2e}\n")

    print(f"Stats saved to {stats_file}")
    
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,size = 6)
    #annotator.set_custom_annotations(formatted_pvalues)
    annotator.configure(text_format="simple")
    #annotator.set_pvalues(pvalues)
    #annotator.configure(test='Mann-Whitney',text_format="simple", show_test_name = False)
    annotator.set_pvalues(pvalues).annotate()
    #annotator.apply_and_annotate()
    #annotator.annotate()

    #pf.set_thickaxes(ax, 3)
    #pf.set_all_fontsize(ax, 16)
    fig.savefig(
        Path(fig_save, f"std_standard.png"),
        bbox_inches="tight",
        #dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"std_standard.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )