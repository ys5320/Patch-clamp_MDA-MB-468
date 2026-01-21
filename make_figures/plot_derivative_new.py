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
    concat = True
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
                pre_depo_file = f'derivative_depo_gaussian_filtered_top_0.3.npy'
                pre_depo_file_path = os.path.join(subfolder_path, pre_depo_file)
                pre_hypo_file = f'derivative_hypo_gaussian_filtered_top_0.3.npy'
                pre_hypo_file_path = os.path.join(subfolder_path, pre_hypo_file)
                # Check if the file exists
                if os.path.isfile(pre_depo_file_path):
                    # Load the numpy file and append its contents to the list
                    data = np.load(pre_depo_file_path,allow_pickle=True)
                    if data.size>0:
                        flat_data = np.concatenate([np.array(item) for item in data])
                        pre_depo.append(flat_data)
                # Check if the file exists
                if os.path.isfile(pre_hypo_file_path):
                    # Load the numpy file and append its contents to the list
                    data = np.load(pre_hypo_file_path,allow_pickle=True)
                    if data.size>0:
                        flat_data = np.concatenate([np.array(item) for item in data])
                        pre_hypo.append(flat_data)

        # Concatenate all the loaded arrays
        
        concat_pre_depo = np.concatenate(pre_depo).flatten() if pre_depo else np.array([])
        concat_pre_hypo = np.concatenate(pre_hypo).flatten() if pre_hypo else np.array([])
        '''
        if pre_depo:
            concat_pre_depo = np.concatenate(pre_depo, axis=0).flatten()  # Adjust axis as needed
            print("Concatenation successful!")
        else:
            concat_pre_depo = None
            print("No valid files found for concatenation.")
        # Concatenate all the loaded arrays
        if pre_hypo:
            concat_pre_hypo = np.concatenate(pre_hypo, axis=0).flatten()  # Adjust axis as needed
            print("Concatenation successful!")
        else:
            concat_pre_hypo = None
            print("No valid files found for concatenation.")
        '''

        # Optionally save the concatenated data to a new file
        save_dir = Path(parent_dir,'concat_data','standard')
        output_pre_depo = os.path.join(save_dir, 'concatenated_derivative_depo_gaussian_filtered_top_0.3.npy')
        if concat_pre_depo is not None:
            np.save(output_pre_depo, concat_pre_depo)
            print(f"Concatenated data saved to {output_pre_depo}")
        else:
            print("No data to save.")
        output_pre_hypo = os.path.join(save_dir, 'concatenated_derivative_hypo_gaussian_filtered_top_0.3.npy')
        if concat_pre_hypo is not None:
            np.save(output_pre_hypo, concat_pre_hypo)
            print(f"Concatenated data saved to {output_pre_hypo}")
        else:
            print("No data to save.")


    save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/standard')
    pre_depo = np.load(Path(save_dir,f'concatenated_derivative_depo_gaussian_filtered_top_0.3.npy'),allow_pickle = True)
    pre_hypo = np.load(Path(save_dir,f'concatenated_derivative_hypo_gaussian_filtered_top_0.3.npy'),allow_pickle = True)
    print(f"pre_depo shape: {pre_depo.shape}, dtype: {pre_depo.dtype}")
    print(f"pre_hypo shape: {pre_hypo.shape}, dtype: {pre_hypo.dtype}")
    #print(pre_depo)
    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([pre_depo, pre_hypo]),
        'group': ['Pre Depo'] * len(pre_depo) + ['Pre Hypo'] * len(pre_hypo) 
    })
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
    
    ax = sns.stripplot(x='group', y='value',data=plot_df,size = 4) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,])
    ax.set_xticklabels(['Depolarizing', 'Hyperpolarizing'], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel(r'$\frac{dV(t)}{dt}$ (mV/s)')
    #ax.set_yscale('log')

    pairs = [ 
             ('Pre Depo', 'Pre Hypo'), 
                ]   
    
    pvalues = [statsf.bootstrap_test_2sided(pre_depo,pre_hypo)[0],
    ]

    formatted_pvalues = [f"p={p:.2e}" for p in pvalues]
    print(formatted_pvalues)
    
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
        Path(fig_save, f"derivative_filtered_standard_top0.3.png"),
        bbox_inches="tight",
        #dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"derivative_filtered_standard_top0.3.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )