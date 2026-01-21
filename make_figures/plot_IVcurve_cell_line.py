'''
Author: Yilin
Date: 2024-12-04 12:15:01
LastEditTime: 2024-12-04 16:18:10
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_figures\plot_IVcurve_cell_line.py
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

if __name__ == '__main__':
    home = Path.home()
    df = pd.read_csv(Path(home,'firefly_link/468_patch_clamp/patch_468', 'patch_468.csv' ))
    df = df[df.use == 'y']
    df_231 = pd.read_csv(Path(home,'firefly_link/231_patch_clamp/patch_231', 'patch_231.csv' ))
    df_231 = df_231[df_231.use == 'y']
    concat = False
    if concat:
        save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/standard')
        conditions = ['pre_depo', 'pre_hypo', ]
        
        for condition in conditions:
            print(condition)
            i = []
            v = []
            for idx, row in df.iterrows():
                data_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles',row.trial_string)
                file_path = os.path.join(data_dir,f'{condition}_ramp_i_vc.npy')
                if os.path.isfile(file_path):
                    i.append(np.load(file_path,allow_pickle=True))
                    v.append(np.load(Path(data_dir,f'{condition}_ramp_v_vc.npy'),allow_pickle=True))
            
            v = [arr for arr in v if arr.ndim == 2]   
            i = [arr for arr in i if arr.ndim == 2]   
            min_v = min(arr.shape[1] for arr in v)
            trimmed_v = [arr[:,:min_v] for arr in v]
            result_v = np.vstack(trimmed_v)
            
            min_i = min(arr.shape[1] for arr in i)
            trimmed_i = [arr[:,:min_i] for arr in i]
            result_i = np.vstack(trimmed_i)
            
            print(result_v.shape, result_i.shape)
            np.save(Path(save_dir,f'concatenated_{condition}_ramp_v_vc.npy'), result_v)
            np.save(Path(save_dir,f'concatenated_{condition}_ramp_i_vc.npy'), result_i)

    concat_231 = False
    if concat_231:
        save_dir = Path(home, f'firefly_link/231_patch_clamp/results_profiles/concat_data/standard')
        conditions = ['pre', 'post']
        
        for condition in conditions:
            print(condition)
            i = []
            v = []
            for idx, row in df_231.iterrows():
                data_dir = Path(home, f'firefly_link/231_patch_clamp/results_profiles',row.trial_string)
                file_path = os.path.join(data_dir,f'{condition}_ramp_i_vc.npy')
                if os.path.isfile(file_path):
                    i.append(np.load(file_path,allow_pickle=True))
                    v.append(np.load(Path(data_dir,f'{condition}_ramp_v_vc.npy'),allow_pickle=True))
            
            v = [arr for arr in v if arr.ndim == 2]   
            i = [arr for arr in i if arr.ndim == 2]   
            min_v = min(arr.shape[1] for arr in v)
            trimmed_v = [arr[:,:min_v] for arr in v]
            result_v = np.vstack(trimmed_v)
            
            min_i = min(arr.shape[1] for arr in i)
            trimmed_i = [arr[:,:min_i] for arr in i]
            result_i = np.vstack(trimmed_i)
            
            print(result_v.shape, result_i.shape)
            np.save(Path(save_dir,f'concatenated_{condition}_ramp_v_vc.npy'), result_v)
            np.save(Path(save_dir,f'concatenated_{condition}_ramp_i_vc.npy'), result_i)
    
    # Load data
    save_dir = Path(home, 'firefly_link/468_patch_clamp/results_profiles/concat_data/standard')
    pre_depo_v = np.load(Path(save_dir, 'concatenated_pre_depo_ramp_v_vc.npy'), allow_pickle=True)
    pre_depo_i = np.load(Path(save_dir, 'concatenated_pre_depo_ramp_i_vc.npy'), allow_pickle=True)
    pre_hypo_v = np.load(Path(save_dir, 'concatenated_pre_hypo_ramp_v_vc.npy'), allow_pickle=True)
    pre_hypo_i = np.load(Path(save_dir, 'concatenated_pre_hypo_ramp_i_vc.npy'), allow_pickle=True)

    save_dir_231 = Path(home, 'firefly_link/231_patch_clamp/results_profiles/concat_data/standard')
    pre_v = np.load(Path(save_dir_231, 'concatenated_pre_ramp_v_vc.npy'), allow_pickle=True)
    pre_i = np.load(Path(save_dir_231, 'concatenated_pre_ramp_i_vc.npy'), allow_pickle=True)

    # Threshold
    threshold = -120

    # Depolarization data
    pre_depo_x = pre_depo_v.mean(axis=0)
    pre_depo_y = pre_depo_i.mean(axis=0) / 1000
    pre_depo_y_std = pre_depo_i.std(axis=0) / 1000
    pre_depo_y_se = pre_depo_y_std / np.sqrt(pre_depo_i.shape[0])

    pre_depo_x_filtered = pre_depo_x[pre_depo_x > threshold]
    pre_depo_y_filtered = pre_depo_y[pre_depo_x > threshold]
    pre_depo_y_se_filtered = pre_depo_y_se[pre_depo_x > threshold]

    # Hyperpolarization data
    pre_hypo_x = pre_hypo_v.mean(axis=0)
    pre_hypo_y = pre_hypo_i.mean(axis=0) / 1000
    pre_hypo_y_std = pre_hypo_i.std(axis=0) / 1000
    pre_hypo_y_se = pre_hypo_y_std / np.sqrt(pre_hypo_i.shape[0])

    pre_hypo_x_filtered = pre_hypo_x[pre_hypo_x > threshold]
    pre_hypo_y_filtered = pre_hypo_y[pre_hypo_x > threshold]
    pre_hypo_y_se_filtered = pre_hypo_y_se[pre_hypo_x > threshold]

    # MDA-MB-231 data
    pre_x = pre_v.mean(axis=0)
    pre_y = pre_i.mean(axis=0) / 1000
    pre_y_std = pre_i.std(axis=0) / 1000
    pre_y_se = pre_y_std / np.sqrt(pre_i.shape[0])

    pre_x_filtered = pre_x[pre_x > threshold]
    pre_y_filtered = pre_y[pre_x > threshold]
    pre_y_se_filtered = pre_y_se[pre_x > threshold]

    # Plotting
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()

    # MDA-MB-231 plot with shadow
    ax.plot(pre_x_filtered, pre_y_filtered, label='MDA-MB-231', linewidth=4)
    ax.fill_between(pre_x_filtered,
                    pre_y_filtered - pre_y_se_filtered,
                    pre_y_filtered + pre_y_se_filtered,
                     alpha=0.5, )

    # Depolarization plot with shadow
    ax.plot(pre_depo_x_filtered, pre_depo_y_filtered, label='MDA-MB-468 Depolarization', linewidth=4)
    ax.fill_between(pre_depo_x_filtered,
                    pre_depo_y_filtered - pre_depo_y_se_filtered,
                    pre_depo_y_filtered + pre_depo_y_se_filtered,
                     alpha=0.5, )

    # Hyperpolarization plot with shadow
    ax.plot(pre_hypo_x_filtered, pre_hypo_y_filtered, label='MDA-MB-468 Hyperpolarization', linewidth=4)
    ax.fill_between(pre_hypo_x_filtered,
                    pre_hypo_y_filtered - pre_hypo_y_se_filtered,
                    pre_hypo_y_filtered + pre_hypo_y_se_filtered,
                     alpha=0.5, )

    # Customize plot
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xlabel("V (mV)")
    ax.set_ylabel("I (nA)")
    ax.set_xlim([-118.5, 50])
    ax.set_ylim([-2, 4])
    ax.legend(frameon=False)

    # Save and display the plot
    fig.tight_layout()
    fig.savefig(Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure/compare_231', 'IVcurve.png'),
                bbox_inches="tight", dpi=300, transparent=True)
    fig.savefig(Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure/compare_231', 'IVcurve.eps'),
                bbox_inches="tight", dpi=300, transparent=True)