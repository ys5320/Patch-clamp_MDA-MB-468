'''
Author: Yilin
Date: 2024-11-12 16:41:53
LastEditTime: 2024-11-21 11:39:29
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_figures\plot_IVcurve_tram.py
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
    toxins = ['TRAM-34_1uM']
    concat = False
    if concat:
        for toxin in toxins:
            dff = df[df.expt == toxin]
            fig_save = Path(home, f'firefly_link/468_patch_clamp/results_profiles/figure/{toxin}')
            save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/{toxin}')
            conditions = ['pre_depo', 'pre_hypo', 'post_depo',
                        'washout_depo',
                        #'washout_hypo'
                        ]
            
            for condition in conditions:
                print(condition)
                i = []
                v = []
                for idx, row in dff.iterrows():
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
        '''
        post_depo_v = np.load(Path(save_dir,f'concatenated_post_depo_ramp_v_vc.npy'),allow_pickle = True)    
        post_hypo_v = np.load(Path(save_dir,f'concatenated_post_hypo_ramp_v_vc.npy'),allow_pickle = True)
        post_v = np.vstack((post_depo_v, post_hypo_v))  
        np.save(Path(save_dir,f'concatenated_post_depo_ramp_v_vc.npy'), post_depo_v)
        
        post_depo_i = np.load(Path(save_dir,f'concatenated_post_depo_ramp_i_vc.npy'),allow_pickle = True)    
        post_hypo_i = np.load(Path(save_dir,f'concatenated_post_hypo_ramp_i_vc.npy'),allow_pickle = True)
        post_i = np.vstack((post_depo_i, post_hypo_i))  
        np.save(Path(save_dir,f'concatenated_post_depo_ramp_i_vc.npy'), post_depo_i)
        '''
        

    save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/TRAM-34_1uM')
    pre_depo_v = np.load(Path(save_dir,f'concatenated_pre_depo_ramp_v_vc.npy'),allow_pickle = True)
    pre_depo_i = np.load(Path(save_dir,f'concatenated_pre_depo_ramp_i_vc.npy'),allow_pickle = True)
    pre_hypo_v = np.load(Path(save_dir,f'concatenated_pre_hypo_ramp_v_vc.npy'),allow_pickle = True)
    pre_hypo_i = np.load(Path(save_dir,f'concatenated_pre_hypo_ramp_i_vc.npy'),allow_pickle = True)
    post_depo_v = np.load(Path(save_dir,f'concatenated_post_depo_ramp_v_vc.npy'),allow_pickle = True)
    post_depo_i = np.load(Path(save_dir,f'concatenated_post_depo_ramp_i_vc.npy'),allow_pickle = True)
    washout_v = np.load(Path(save_dir,f'concatenated_washout_depo_ramp_v_vc.npy'),allow_pickle = True)
    washout_i = np.load(Path(save_dir,f'concatenated_washout_depo_ramp_i_vc.npy'),allow_pickle = True)
    
    threshold = -120
    # Pre TRAM_34 Depolarization
    pre_depo_x = pre_depo_v.mean(axis=0)
    pre_depo_y = pre_depo_i.mean(axis=0) / 1000
    pre_depo_y_std = pre_depo_i.std(axis=0) / 1000
    pre_depo_y_se = pre_depo_y_std / np.sqrt(pre_depo_i.shape[0])

    pre_depo_x_filtered = pre_depo_x[pre_depo_x > threshold]
    pre_depo_y_filtered = pre_depo_y[pre_depo_x > threshold]
    pre_depo_y_se_filtered = pre_depo_y_se[pre_depo_x > threshold]

    # Pre TRAM_34 Hyperpolarization
    pre_hypo_x = pre_hypo_v.mean(axis=0)
    pre_hypo_y = pre_hypo_i.mean(axis=0) / 1000
    pre_hypo_y_std = pre_hypo_i.std(axis=0) / 1000
    pre_hypo_y_se = pre_hypo_y_std / np.sqrt(pre_hypo_i.shape[0])

    pre_hypo_x_filtered = pre_hypo_x[pre_hypo_x > threshold]
    pre_hypo_y_filtered = pre_hypo_y[pre_hypo_x > threshold]
    pre_hypo_y_se_filtered = pre_hypo_y_se[pre_hypo_x > threshold]

    # With 1 μM TRAM-34
    post_x = post_depo_v.mean(axis=0)
    post_y = post_depo_i.mean(axis=0) / 1000
    post_y_std = post_depo_i.std(axis=0) / 1000
    post_y_se = post_y_std / np.sqrt(post_depo_i.shape[0])

    post_x_filtered = post_x[post_x > threshold]
    post_y_filtered = post_y[post_x > threshold]
    post_y_se_filtered = post_y_se[post_x > threshold]

    # Washout TRAM-34
    washout_x = washout_v.mean(axis=0)
    washout_y = washout_i.mean(axis=0) / 1000
    washout_y_std = washout_i.std(axis=0) / 1000
    washout_y_se = washout_y_std / np.sqrt(washout_i.shape[0])

    washout_x_filtered = washout_x[washout_x > threshold]
    washout_y_filtered = washout_y[washout_x > threshold]
    washout_y_se_filtered = washout_y_se[washout_x > threshold]

    # Plotting
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()

    # Pre TRAM_34 Depolarization
    ax.plot(pre_depo_x_filtered, pre_depo_y_filtered, label='Pre TRAM-34 Depo', linewidth=4)
    ax.fill_between(pre_depo_x_filtered,
                    pre_depo_y_filtered - pre_depo_y_se_filtered,
                    pre_depo_y_filtered + pre_depo_y_se_filtered,
                    alpha=0.5)

    # Pre TRAM_34 Hyperpolarization
    ax.plot(pre_hypo_x_filtered, pre_hypo_y_filtered, label='Pre TRAM-34 Hypo', linewidth=4)
    ax.fill_between(pre_hypo_x_filtered,
                    pre_hypo_y_filtered - pre_hypo_y_se_filtered,
                    pre_hypo_y_filtered + pre_hypo_y_se_filtered,
                    alpha=0.5)

    # With 1 μM TRAM-34
    ax.plot(post_x_filtered, post_y_filtered, label='With 1 μM TRAM-34', linewidth=4)
    ax.fill_between(post_x_filtered,
                    post_y_filtered - post_y_se_filtered,
                    post_y_filtered + post_y_se_filtered,
                    alpha=0.5)

    # Uncomment the section below if washout is to be plotted
    # ax.plot(washout_x_filtered, washout_y_filtered, label='Washout TRAM-34', linewidth=4)
    # ax.fill_between(washout_x_filtered,
    #                 washout_y_filtered - washout_y_se_filtered,
    #                 washout_y_filtered + washout_y_se_filtered,
    #                 alpha=0.5)

    # Customize plot
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xlabel("V (mV)")
    ax.set_ylabel("I (nA)")
    ax.set_xlim([-118.5, 50])
    ax.set_ylim([-2, 3])
    ax.legend(frameon=False)

    # Save and display the plot
    fig.tight_layout()
    fig.savefig(Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure/TRAM-34_1uM', 'IVcurve_nowashout.png'),
                bbox_inches="tight", dpi=300, transparent=True)
    fig.savefig(Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure/TRAM-34_1uM', 'IVcurve_nowashout.eps'),
                bbox_inches="tight", dpi=300, transparent=True)