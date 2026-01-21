'''
Author: Yilin
Date: 2024-10-30 11:52:48
LastEditTime: 2024-11-06 17:29:19
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\make_figures\plot_IVcurve.py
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
    toxins = ['A01_50uM']
    concat = False
    if concat:
        for toxin in toxins:
            dff = df[df.expt == toxin]
            fig_save = Path(home, f'firefly_link/468_patch_clamp/results_profiles/figure/{toxin}')
            save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/{toxin}')
            conditions = ['pre_depo', 'pre_hypo', 'post_depo','post_hypo',
                        #'washout_depo','washout_hypo'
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
        
        post_depo_v = np.load(Path(save_dir,f'concatenated_post_depo_ramp_v_vc.npy'),allow_pickle = True)    
        post_hypo_v = np.load(Path(save_dir,f'concatenated_post_hypo_ramp_v_vc.npy'),allow_pickle = True)
        post_v = np.vstack((post_depo_v, post_hypo_v))  
        np.save(Path(save_dir,f'concatenated_post_ramp_v_vc.npy'), post_v)
        
        post_depo_i = np.load(Path(save_dir,f'concatenated_post_depo_ramp_i_vc.npy'),allow_pickle = True)    
        post_hypo_i = np.load(Path(save_dir,f'concatenated_post_hypo_ramp_i_vc.npy'),allow_pickle = True)
        post_i = np.vstack((post_depo_i, post_hypo_i))  
        np.save(Path(save_dir,f'concatenated_post_ramp_i_vc.npy'), post_i)

    save_dir = Path(home, f'firefly_link/468_patch_clamp/results_profiles/concat_data/A01_50uM')
    pre_depo_v = np.load(Path(save_dir,f'concatenated_pre_depo_ramp_v_vc.npy'),allow_pickle = True)
    pre_depo_i = np.load(Path(save_dir,f'concatenated_pre_depo_ramp_i_vc.npy'),allow_pickle = True)
    pre_hypo_v = np.load(Path(save_dir,f'concatenated_pre_hypo_ramp_v_vc.npy'),allow_pickle = True)
    pre_hypo_i = np.load(Path(save_dir,f'concatenated_pre_hypo_ramp_i_vc.npy'),allow_pickle = True)
    post_v = np.load(Path(save_dir,f'concatenated_post_ramp_v_vc.npy'),allow_pickle = True)
    post_i = np.load(Path(save_dir,f'concatenated_post_ramp_i_vc.npy'),allow_pickle = True)
    
    threshold = -120
    pre_depo_x = pre_depo_v.mean(axis = 0)
    pre_depo_y = pre_depo_i.mean(axis = 0)/1000
    pre_depo_x_filtered = pre_depo_x[pre_depo_x>threshold]
    pre_depo_y_filtered = pre_depo_y[pre_depo_x>threshold]
    
    pre_hypo_x = pre_hypo_v.mean(axis = 0)
    pre_hypo_y = pre_hypo_i.mean(axis = 0)/1000
    pre_hypo_x_filtered = pre_hypo_x[pre_hypo_x>threshold]
    pre_hypo_y_filtered = pre_hypo_y[pre_hypo_x>threshold]
    
    post_x = post_v.mean(axis = 0)
    post_y = post_i.mean(axis = 0)/1000
    post_x_filtered = post_x[post_x>threshold]
    post_y_filtered = post_y[post_x>threshold]
    
    plt.rcParams.update({'font.size': 20})
    fig, ax = plt.subplots()
        
    #ax.plot(pre_depo_x, pre_depo_y,label = 'Pre A01 Depo',linewidth=2)
    ax.plot(pre_hypo_x, pre_hypo_y,label = 'Pre A01',linewidth=4)
    ax.plot(post_x, post_y,label = 'With 50 μM A01',linewidth=4)
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)
    ax.set_xlabel("V (mV)")
    ax.set_ylabel("I (nA)")
    ax.set_xlim([-118.5,50])
    ax.set_ylim([-2,4])
    ax.legend(frameon = False)
    
    fig.tight_layout()
    fig.savefig(Path(home, f'firefly_link/468_patch_clamp/results_profiles/figure/A01_50uM','IVcurve.png'),
                bbox_inches="tight",
            dpi=300,
            transparent=True,)
    fig.savefig(Path(home, f'firefly_link/468_patch_clamp/results_profiles/figure/A01_50uM','IVcurve.eps'),
                bbox_inches="tight",
            dpi=300,
            transparent=True,)
            
                