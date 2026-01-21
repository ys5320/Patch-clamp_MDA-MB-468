'''
Script to compute max dV/dt per cell per phase_duration and plot swarmplot comparing
max depolarization vs max hyperpolarization (absolute values)
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from statannotations.Annotator import Annotator
from vsd_cancer.functions import stats_functions as statsf
import re

import matplotlib as mpl
mpl.rcParams['agg.path.chunksize'] = 10000

home = Path.home()
save_dir = Path(home, 'firefly_link/468_patch_clamp/results_profiles')
fig_save = Path(save_dir, 'figure', 'standard')
concat_save_dir = Path(save_dir, 'concat_data', 'standard')
concat_save_dir.mkdir(parents=True, exist_ok=True)

kernel_size = 15000

# Check if concatenated data already exists
depo_file = Path(concat_save_dir, f'concatenated_max_depo_gaussian_{kernel_size}.npy')
hypo_file = Path(concat_save_dir, f'concatenated_max_hypo_gaussian_{kernel_size}.npy')

if depo_file.exists() and hypo_file.exists():
    print("Loading pre-saved concatenated data...")
    all_max_depo = np.load(depo_file)
    all_max_hypo = np.load(hypo_file)
else:
    print("Processing data from scratch...")
    df = pd.read_csv(Path(home, 'firefly_link/468_patch_clamp/patch_468', 'patch_468.csv'))

    # Collect max dV/dt values per cell per phase_duration
    all_max_depo = []
    all_max_hypo = []

    for idx, row in df.iterrows():
        trial = row.trial_string
        data_dir = Path(save_dir, trial)
        expt = row.expt

        if pd.notna(row['phase_duration']):
            print(f"Processing: {trial}")
            
            V = np.load(Path(data_dir, f'Vcc_cc_filtered_{expt}_pre.npy'))
            t = np.load(Path(data_dir, f'times_Vcc_cc_filtered_{expt}_pre.npy'))
            
            stop_ranges = row['phase_duration']
            stop_ranges = re.findall(r'\[(\d+\.\d+),(\d+\.\d+)\]', stop_ranges)
            stop_ranges = [(float(start), float(end)) for start, end in stop_ranges]
            
            # Process each phase_duration window separately
            for start, end in stop_ranges:
                mask = (t >= start) & (t <= end)
                filtered_V = V[mask]
                
                if filtered_V.size > 0:
                    # Gaussian filter
                    x = gaussian_filter1d(filtered_V, sigma=kernel_size)
                    # Compute dV/dt
                    dvdt = np.ediff1d(x, to_begin=0) * 40000
                    dvdt = dvdt[1:]
                    
                    # Get max depolarization (max positive) and max hyperpolarization (min negative)
                    depol = dvdt[dvdt > 0]
                    hyperpol = dvdt[dvdt < 0]
                    
                    if depol.size > 0:
                        all_max_depo.append(np.max(depol))
                    if hyperpol.size > 0:
                        # Convert to absolute value for comparison
                        all_max_hypo.append(np.abs(np.min(hyperpol)))

    # Convert to numpy arrays and save
    all_max_depo = np.array(all_max_depo)
    all_max_hypo = np.array(all_max_hypo)
    
    print(f"Saving concatenated data to {concat_save_dir}...")
    np.save(depo_file, all_max_depo)
    np.save(hypo_file, all_max_hypo)

print(f"Total depolarization points: {len(all_max_depo)}")
print(f"Total hyperpolarization points: {len(all_max_hypo)}")

# Create dataframe for plotting
plot_df = pd.DataFrame({
    'value': np.concatenate([all_max_depo, all_max_hypo]),
    'group': ['Pre Depo'] * len(all_max_depo) + ['Pre Hypo'] * len(all_max_hypo)
})

# Plot
plt.rcParams.update({'font.size': 20})
fig, ax = plt.subplots()

ax = sns.swarmplot(x='group', y='value', data=plot_df, size=6)
ax.spines.right.set_visible(False)
ax.spines.top.set_visible(False)
ax.set_xticks([0, 1])
ax.set_xticklabels(['Depolarizing', 'Hyperpolarizing'], rotation=0)
ax.set_xlabel("")
ax.set_ylabel(r'$|\frac{dV(t)}{dt}|_{max}$ (mV/s)')

# Stats
pairs = [('Pre Depo', 'Pre Hypo')]
pvalues = [statsf.bootstrap_test_2sided(all_max_depo, all_max_hypo)[0]]

formatted_pvalues = [f"p={p:.2e}" for p in pvalues]
print(formatted_pvalues)

stats_save = Path(save_dir, 'figure', 'stats')
stats_save.mkdir(parents=True, exist_ok=True)

# Calculate means
mean_depo = np.mean(all_max_depo)
mean_hypo = np.mean(all_max_hypo)

# Save stats to text file
stats_file = Path(stats_save, f'stats_derivative_gaussian_{kernel_size}.txt')
with open(stats_file, 'w') as f:
    f.write(f"Max dV/dt Statistics (Gaussian kernel size: {kernel_size})\n")
    f.write("="*60 + "\n\n")
    f.write(f"Depolarizing:\n")
    f.write(f"  Mean: {mean_depo:.2f} mV/s\n")
    f.write(f"  N: {len(all_max_depo)}\n\n")
    f.write(f"Hyperpolarizing:\n")
    f.write(f"  Mean: {mean_hypo:.2f} mV/s\n")
    f.write(f"  N: {len(all_max_hypo)}\n\n")
    f.write(f"Statistical test:\n")
    f.write(f"  p-value: {pvalues[0]:.2e}\n")

print(f"Stats saved to {stats_file}")

annotator = Annotator(ax, pairs, x='group', y='value', data=plot_df, size=6)
annotator.configure(text_format="simple")
annotator.set_pvalues(pvalues).annotate()

fig.savefig(
    Path(fig_save, f"derivative_max_gaussian_{kernel_size}.png"),
    bbox_inches="tight",
    transparent=True,
)
fig.savefig(
    Path(fig_save, f"derivative_max_gaussian_{kernel_size}.eps"),
    bbox_inches="tight",
    dpi=300,
    transparent=True,
)
