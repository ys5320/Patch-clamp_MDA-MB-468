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
    toxins = ['Ca-free']
    concat = False
    if concat:
        for toxin in toxins:
            dff = df[df.expt == toxin]
            fig_save = Path(home, f'firefly_link/468_patch_clamp/results_profiles/figure/{toxin}')
            save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/{toxin}')
            conditions = ['pre_depo', 'pre_hypo', 'post_depo', 'post_hypo',
                        #'washout_depo',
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
                        #print(condition, dff.trial_string[idx])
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
        

    save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/Ca-free')
    pre_depo_v = np.load(Path(save_dir,f'concatenated_pre_depo_ramp_v_vc.npy'),allow_pickle = True)
    pre_depo_i = np.load(Path(save_dir,f'concatenated_pre_depo_ramp_i_vc.npy'),allow_pickle = True)
    pre_hypo_v = np.load(Path(save_dir,f'concatenated_pre_hypo_ramp_v_vc.npy'),allow_pickle = True)
    pre_hypo_i = np.load(Path(save_dir,f'concatenated_pre_hypo_ramp_i_vc.npy'),allow_pickle = True)
    post_depo_v = np.load(Path(save_dir,f'concatenated_post_depo_ramp_v_vc.npy'),allow_pickle = True)
    post_depo_i = np.load(Path(save_dir,f'concatenated_post_depo_ramp_i_vc.npy'),allow_pickle = True)
    post_hypo_v = np.load(Path(save_dir,f'concatenated_post_hypo_ramp_v_vc.npy'),allow_pickle = True)
    post_hypo_i = np.load(Path(save_dir,f'concatenated_post_hypo_ramp_i_vc.npy'),allow_pickle = True)
    washout_depo_v = np.load(Path(save_dir,f'concatenated_washout_depo_ramp_v_vc.npy'),allow_pickle = True)
    washout_depo_i = np.load(Path(save_dir,f'concatenated_washout_depo_ramp_i_vc.npy'),allow_pickle = True)
    washout_hypo_v = np.load(Path(save_dir,f'concatenated_washout_hypo_ramp_v_vc.npy'),allow_pickle = True)
    washout_hypo_i = np.load(Path(save_dir,f'concatenated_washout_hypo_ramp_i_vc.npy'),allow_pickle = True)
    
    threshold = -120
    # Pre Ca-free Depolarization
    pre_depo_x = pre_depo_v.mean(axis=0)
    pre_depo_y = pre_depo_i.mean(axis=0) / 1000
    pre_depo_y_std = pre_depo_i.std(axis=0) / 1000
    pre_depo_y_se = pre_depo_y_std / np.sqrt(pre_depo_i.shape[0])

    pre_depo_x_filtered = pre_depo_x[pre_depo_x > threshold]
    pre_depo_y_filtered = pre_depo_y[pre_depo_x > threshold]
    pre_depo_y_se_filtered = pre_depo_y_se[pre_depo_x > threshold]

    # Pre Ca-free Hyperpolarization
    pre_hypo_x = pre_hypo_v.mean(axis=0)
    pre_hypo_y = pre_hypo_i.mean(axis=0) / 1000
    pre_hypo_y_std = pre_hypo_i.std(axis=0) / 1000
    pre_hypo_y_se = pre_hypo_y_std / np.sqrt(pre_hypo_i.shape[0])

    pre_hypo_x_filtered = pre_hypo_x[pre_hypo_x > threshold]
    pre_hypo_y_filtered = pre_hypo_y[pre_hypo_x > threshold]
    pre_hypo_y_se_filtered = pre_hypo_y_se[pre_hypo_x > threshold]
    
    
    # With Ca-free depo
    post_depo_x = post_depo_v.mean(axis=0)
    post_depo_y = post_depo_i.mean(axis=0) / 1000
    post_depo_y_std = post_depo_i.std(axis=0) / 1000
    post_depo_y_se = post_depo_y_std / np.sqrt(post_depo_i.shape[0])

    post_depo_x_filtered = post_depo_x[post_depo_x > threshold]
    post_depo_y_filtered = post_depo_y[post_depo_x > threshold]
    post_depo_y_se_filtered = post_depo_y_se[post_depo_x > threshold]
    
    # With Ca-free hypo
    post_hypo_x = post_hypo_v.mean(axis=0)
    post_hypo_y = post_hypo_i.mean(axis=0) / 1000
    post_hypo_y_std = post_hypo_i.std(axis=0) / 1000
    post_hypo_y_se = post_hypo_y_std / np.sqrt(post_hypo_i.shape[0])

    post_hypo_x_filtered = post_hypo_x[post_hypo_x > threshold]
    post_hypo_y_filtered = post_hypo_y[post_hypo_x > threshold]
    post_hypo_y_se_filtered = post_hypo_y_se[post_hypo_x > threshold]

    # Washout Depolarization
    washout_depo_x = washout_depo_v.mean(axis=0)
    washout_depo_y = washout_depo_i.mean(axis=0) / 1000
    washout_depo_y_std = washout_depo_i.std(axis=0) / 1000
    washout_depo_y_se = washout_depo_y_std / np.sqrt(washout_depo_i.shape[0])

    washout_depo_x_filtered = washout_depo_x[washout_depo_x > threshold]
    washout_depo_y_filtered = washout_depo_y[washout_depo_x > threshold]
    washout_depo_y_se_filtered = washout_depo_y_se[washout_depo_x > threshold]

    # Washout Hyperpolarization
    washout_hypo_x = washout_hypo_v.mean(axis=0)
    washout_hypo_y = washout_hypo_i.mean(axis=0) / 1000
    washout_hypo_y_std = washout_hypo_i.std(axis=0) / 1000
    washout_hypo_y_se = washout_hypo_y_std / np.sqrt(washout_hypo_i.shape[0])

    washout_hypo_x_filtered = washout_hypo_x[washout_hypo_x > threshold]
    washout_hypo_y_filtered = washout_hypo_y[washout_hypo_x > threshold]
    washout_hypo_y_se_filtered = washout_hypo_y_se[washout_hypo_x > threshold]

    # Plotting
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()

    # Pre Ca-free Depolarization
    ax.plot(pre_depo_x_filtered, pre_depo_y_filtered, label='Pre Ca-free Depo', linewidth=4)
    ax.fill_between(pre_depo_x_filtered,
                    pre_depo_y_filtered - pre_depo_y_se_filtered,
                    pre_depo_y_filtered + pre_depo_y_se_filtered,
                    alpha = 0.5)

    # Pre Ca-free Hyperpolarization
    ax.plot(pre_hypo_x_filtered, pre_hypo_y_filtered, label='Pre Ca-free Hypo', linewidth=4)
    ax.fill_between(pre_hypo_x_filtered,
                    pre_hypo_y_filtered - pre_hypo_y_se_filtered,
                    pre_hypo_y_filtered + pre_hypo_y_se_filtered,
                     alpha = 0.5)

    # With Ca-free Hyperpolarization
    ax.plot(post_depo_x_filtered, post_depo_y_filtered, label='With Ca-free Depo', linewidth=4)
    ax.fill_between(post_depo_x_filtered,
                    post_depo_y_filtered - post_depo_y_se_filtered,
                    post_depo_y_filtered + post_depo_y_se_filtered,
                     alpha = 0.5)

    # With Ca-free Hyperpolarization
    ax.plot(post_hypo_x_filtered, post_hypo_y_filtered, label='With Ca-free Hypo', linewidth=4)
    ax.fill_between(post_hypo_x_filtered,
                    post_hypo_y_filtered - post_hypo_y_se_filtered,
                    post_hypo_y_filtered + post_hypo_y_se_filtered,
                     alpha = 0.5)
    '''
    # Washout Depolarization
    ax.plot(washout_depo_x_filtered, washout_depo_y_filtered, label='Washout Ca-free Depo', linewidth=4)
    ax.fill_between(washout_depo_x_filtered,
                    washout_depo_y_filtered - washout_depo_y_se_filtered,
                    washout_depo_y_filtered + washout_depo_y_se_filtered,
                    alpha = 0.5)

    # Washout Hyperpolarization
    ax.plot(washout_hypo_x_filtered, washout_hypo_y_filtered, label='Washout Ca-free Hypo', linewidth=4)
    ax.fill_between(washout_hypo_x_filtered,
                    washout_hypo_y_filtered - washout_hypo_y_se_filtered,
                    washout_hypo_y_filtered + washout_hypo_y_se_filtered,
                     alpha = 0.5)
    '''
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
    fig.savefig(Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure/Ca-free', 'IVcurve_nowashout.png'),
                bbox_inches="tight", dpi=300, transparent=True)
    fig.savefig(Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure/Ca-free', 'IVcurve_nowashout.eps'),
                bbox_inches="tight", dpi=300, transparent=True)