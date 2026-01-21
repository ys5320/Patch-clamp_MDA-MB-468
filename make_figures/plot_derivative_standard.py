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
        parent_dir = Path(home,'firefly_link/468_patch_clamp/results_profiles/concat_data')

        # Initialize an empty list to hold data
        pre = []
        # Iterate over subfolders in the parent directory
        for subfolder in os.listdir(parent_dir):
            subfolder_path = os.path.join(parent_dir, subfolder)
            
            # Check if it's a directory
            if os.path.isdir(subfolder_path):
                # Construct the expected file name
                pre_file = f'concatenated_derivative_smoothed_{subfolder}_pre.npy'
                pre_file_path = os.path.join(subfolder_path, pre_file)

                # Check if the file exists
                if os.path.isfile(pre_file_path):
                    # Load the numpy file and append its contents to the list
                    data = np.load(pre_file_path)
                    pre.append(data)


        # Concatenate all the loaded arrays
        if pre:
            concat_pre = np.concatenate(pre, axis=0)  # Adjust axis as needed
            print("Concatenation successful!")
        else:
            concat_pre = None
            print("No valid files found for concatenation.")

        # Optionally save the concatenated data to a new file
        save_dir = Path(parent_dir,'standard')
        output_pre = os.path.join(save_dir, 'concatenated_derivative_smoothed_pre.npy')
        if concat_pre is not None:
            np.save(output_pre, concat_pre)
            print(f"Concatenated data saved to {output_pre}")
        else:
            print("No data to save.")

    save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/standard')
    pre = np.load(Path(save_dir,f'concatenated_derivative_smoothed_pre.npy'),allow_pickle = True)
    
    
    pre_depo = pre[pre>0]
    pre_hypo = abs(pre[pre<0])
    cutoff = 2
    pre_depo = pre_depo[pre_depo>cutoff]
    pre_hypo = pre_hypo[pre_hypo>cutoff]

    # Create a DataFrame
    plot_df = pd.DataFrame({
        'value': np.concatenate([pre_depo, pre_hypo]),
        'group': ['Pre Depo'] * len(pre_depo) + ['Pre Hypo'] * len(pre_hypo) 
    })
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
    
    ax = sns.stripplot(x='group', y='value',data=plot_df,size = 10) 
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xticks([0,1,])
    ax.set_xticklabels(['Depolarization', 'Hyperpolarization'], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel(r'Rate of $V_{m}$ Change (mV/s)')
    #ax.set_yscale('log')

    pairs = [ 
             ('Pre Depo', 'Pre Hypo'), 
                ]   
    
    pvalues = [statsf.bootstrap_test(pre_depo,pre_hypo)[0],
    ]

    formatted_pvalues = [f"p={p:.2e}" for p in pvalues]
    print(formatted_pvalues)
    annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,size = 6)
    #annotator.set_custom_annotations(formatted_pvalues)
    #annotator.configure(text_format="simple")
    #annotator.set_pvalues(pvalues)
    annotator.configure(test='Mann-Whitney',text_format="simple", show_test_name = False)
    #annotator.set_pvalues(pvalues).annotate()
    annotator.apply_and_annotate()
    #annotator.annotate()

    #pf.set_thickaxes(ax, 3)
    #pf.set_all_fontsize(ax, 16)
    fig.savefig(
        Path(fig_save, f"derivative_standard.png"),
        bbox_inches="tight",
        #dpi=300,
        transparent=True,
    )
    fig.savefig(
        Path(fig_save, f"derivative_standard.eps"),
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )