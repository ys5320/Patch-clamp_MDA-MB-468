'''
Author: Yilin
Date: 2024-12-04 12:11:26
LastEditTime: 2024-12-04 12:11:27
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_figures\plot_g_spec_cell_line.py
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
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


home = Path.home()
data_dir_468 = Path(home, 'firefly_link/468_patch_clamp/results_profiles/concat_data/standard')
data_dir_231 = Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data/standard')
fig_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure','compare_231')

concat = False
if concat:
    # Define the parent directory
    parent_dir = Path(home,'firefly_link/231_patch_clamp/results_profiles/concat_data')

    # Initialize an empty list to hold data
    pre = []
    # Iterate over subfolders in the parent directory
    for subfolder in os.listdir(parent_dir):
        subfolder_path = os.path.join(parent_dir, subfolder)
        
        # Check if it's a directory
        if os.path.isdir(subfolder_path):
            # Construct the expected file name
            pre_file = f'concatenated_g_spec_in_S_F_{subfolder}_pre.npy'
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
    output_pre = os.path.join(save_dir, 'concatenated_pre_g_spec_in_S_F.npy')
    if concat_pre is not None:
        np.save(output_pre, concat_pre)
        print(f"Concatenated data saved to {output_pre}")
    else:
        print("No data to save.")


data_231 = np.load(Path(data_dir_231, 'concatenated_pre_g_spec_in_S_F.npy'))
data_468_hypo = np.load(Path(data_dir_468,f'concatenated_g_pre_hypo.npy'),allow_pickle = True)
data_468_depo = np.load(Path(data_dir_468,f'concatenated_g_pre_depo.npy'),allow_pickle = True)


# Create a DataFrame
plot_df = pd.DataFrame({
    'value': np.concatenate([data_231, data_468_depo, data_468_hypo]),
    'group': ['MDA-MB-231'] * len(data_231) + ['MDA-MB-468 Depo'] * len(data_468_depo) + ['MDA-MB-468 Hypo'] * len(data_468_hypo) 
})
print(len(data_231), len(data_468_depo), len(data_468_hypo))
plt.rcParams.update({'font.size': 20})
fig, ax = plt.subplots()
   
ax = sns.swarmplot(x='group', y='value',data=plot_df) 
ax.spines.right.set_visible(False)
ax.spines.top.set_visible(False)
ax.set_xticks([0,1,2])
ax.set_xticklabels(['MDA-MB-231','MDA-MB-468 Depo','MDA-MB-468 Hypo',], rotation=45)
ax.set_xlabel("")
ax.set_ylabel("Specific G (S/F)")

pairs = [('MDA-MB-231', 'MDA-MB-468 Hypo'),  
         ('MDA-MB-231', 'MDA-MB-468 Depo'), 
         ('MDA-MB-468 Depo', 'MDA-MB-468 Hypo'), 
            ]   

# Use Mann-Whitney
annotator = Annotator(ax, pairs, x='group', y='value',data=plot_df,size = 10)
annotator.configure(test='Mann-Whitney', text_format="simple", show_test_name=False)
annotator.apply_and_annotate()

# Calculate p-values for stats saving
comparisons = [
    (data_231, data_468_hypo),
    (data_231, data_468_depo),
    (data_468_depo, data_468_hypo)
]

pvalues = []
for data1, data2 in comparisons:
    _, p_value = mannwhitneyu(data1, data2, alternative='two-sided')
    pvalues.append(p_value)

# Calculate means
mean_231 = np.mean(data_231)
mean_468_depo = np.mean(data_468_depo)
mean_468_hypo = np.mean(data_468_hypo)

# Save stats
stats_save = Path(home, 'firefly_link/468_patch_clamp/results_profiles', 'figure', 'stats')
stats_save.mkdir(parents=True, exist_ok=True)

stats_file = Path(stats_save, 'compare_231_468_specific_g.txt')
with open(stats_file, 'w') as f:
    f.write("Specific G Comparison: MDA-MB-231 vs MDA-MB-468\n")
    f.write("="*60 + "\n\n")
    f.write(f"MDA-MB-231:\n")
    f.write(f"  Mean: {mean_231:.4f} S/F\n")
    f.write(f"  N: {len(data_231)}\n\n")
    f.write(f"MDA-MB-468 Depolarizing:\n")
    f.write(f"  Mean: {mean_468_depo:.4f} S/F\n")
    f.write(f"  N: {len(data_468_depo)}\n\n")
    f.write(f"MDA-MB-468 Hyperpolarizing:\n")
    f.write(f"  Mean: {mean_468_hypo:.4f} S/F\n")
    f.write(f"  N: {len(data_468_hypo)}\n\n")
    f.write(f"Statistical tests (Mann-Whitney):\n")
    f.write(f"  231 vs 468 Hypo: p = {pvalues[0]:.2e}\n")
    f.write(f"  231 vs 468 Depo: p = {pvalues[1]:.2e}\n")
    f.write(f"  468 Depo vs 468 Hypo: p = {pvalues[2]:.2e}\n")

print(f"Stats saved to {stats_file}")

fig.savefig(
    Path(fig_save, f"g_spec_data_231_data_468.png"),
    bbox_inches="tight",
    dpi=300,
    transparent=True,
)
fig.savefig(
    Path(fig_save, f"g_spec_data_231_data_468.eps"),
    bbox_inches="tight",
    dpi=300,
    transparent=True,
)