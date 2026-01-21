'''
Author: your name
Date: 2024-06-30 22:14:19
LastEditTime: 2024-11-25 19:21:32
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\test.py
'''
import sys
import os
import glob
import os.path
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from pathlib import Path
from vsd_cancer.functions import stats_functions as statsf
import neo
import re
import matplotlib as mpl
from scipy.ndimage import gaussian_filter1d
from scipy.ndimage import uniform_filter1d
from functions import average_each_time_bin

mpl.rcParams['agg.path.chunksize'] = 10000

home = Path.home()
save_dir = Path(home, 'firefly_link/468_patch_clamp/results_profiles')
fig_save = Path(save_dir, 'figure', 'phase_figure','new')

df = pd.read_csv(Path(home,'firefly_link/468_patch_clamp/patch_468', 'phase_plot_468.csv' ))


def plot_scalebar(ax,x_pos,y_pos,x_len,y_len,thickness = 3,color = 'b'):
    ax.plot([x_pos,x_pos],[y_pos,y_pos+y_len],linewidth = thickness,color = color)
    ax.plot([x_pos,x_pos+x_len],[y_pos,y_pos],linewidth = thickness,color = color)

bin = False
if bin:
    for idx, row in df.iterrows():
        trial = row.trial_string
        data_dir = Path(save_dir, trial)
        expt = row.expt

        if pd.notna(row['phase_duration']):
            print(trial)
            V = np.load(Path(data_dir, f'Vcc_cc_filtered_{expt}_pre.npy'))
            t = np.load(Path(data_dir, f'times_Vcc_cc_filtered_{expt}_pre.npy'))
            
            mask = np.zeros(len(t), dtype=bool)
            
            stop_ranges = row['phase_time']
            stop_ranges = re.findall(r'\[(\d+\.\d+),(\d+\.\d+)\]', stop_ranges)
            stop_ranges = [(float(start), float(end)) for start, end in stop_ranges]
            # Loop through each stop range and update the mask
            for start, end in stop_ranges:
                mask |= ((t >= start) & (t <= end))
                
            # Apply the mask to filter out the time points and V_cc values
            filtered_t = t[mask]
            filtered_V = V[mask]
            
            
            if filtered_V.size > 0:
            
                plot_ts = True
                if plot_ts:
                    fig,ax = plt.subplots()
                    ax.plot(filtered_t, filtered_V)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['bottom'].set_visible(False)
                    ax.spines['left'].set_visible(False)
                    plt.xticks([])
                    plt.yticks([])
                    plot_scalebar(ax = ax, x_pos = filtered_t.min() - 1, y_pos = filtered_V.min() - 2, x_len = 5, y_len = 10)
                    fig.savefig(Path(fig_save, f'fluctuation_{trial}.png'))
                    fig.savefig(Path(fig_save, f'fluctuation_{trial}.eps'), format = 'eps', dpi = 300)
                
                running_window = 1
                x = uniform_filter1d(filtered_V, size = int(running_window*40000))
                y = np.ediff1d(x, to_begin = 0)
                y = y*40000
                
                fig,ax = plt.subplots()
                ax.plot(filtered_t, x)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['bottom'].set_visible(False)
                ax.spines['left'].set_visible(False)
                plt.xticks([])
                plt.yticks([])
                plot_scalebar(ax = ax, x_pos = filtered_t.min() - 1, y_pos = filtered_V.min() - 2, x_len = 5, y_len = 10)
                fig.savefig(Path(fig_save, 'uniform_filter', f'uniform_filtered_fluctuation_{trial}_{running_window}.png'))
                fig.savefig(Path(fig_save, 'uniform_filter', f'uniform_filtered_fluctuation_{trial}_{running_window}.eps'), format = 'eps', dpi = 300)
                
                plt.rcParams.update({'font.size': 18})
                fig, ax = plt.subplots()
                ax.plot(x, y, color = 'black')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.xlabel('Membrane Potential (mV)')
                plt.ylabel(r'$\frac{dV(t)}{dt}$ (mV/s)')
                fig.tight_layout()
                fig.savefig(Path(fig_save, 'uniform_filter', f'phase_plot_{trial}_uniform_{running_window}.png'))
                fig.savefig(Path(fig_save, 'uniform_filter', f'phase_plot_{trial}_uniform_{running_window}.eps'), format = 'eps', dpi = 300)
                
else:
    for idx, row in df.iterrows():
        trial = row.trial_string
        data_dir = Path(save_dir, trial)
        expt = row.expt

        if pd.notna(row['phase_duration']):
            print(trial)
            V = np.load(Path(data_dir, f'Vcc_cc_filtered_{expt}_pre.npy'))
            t = np.load(Path(data_dir, f'times_Vcc_cc_filtered_{expt}_pre.npy'))
            
            mask = np.zeros(len(t), dtype=bool)
            
            stop_ranges = row['phase_duration']
            stop_ranges = re.findall(r'\[(\d+\.\d+),(\d+\.\d+)\]', stop_ranges)
            stop_ranges = [(float(start), float(end)) for start, end in stop_ranges]
            # Loop through each stop range and update the mask
            for start, end in stop_ranges:
                mask |= ((t >= start) & (t <= end))
                
            # Apply the mask to filter out the time points and V_cc values
            filtered_t = t[mask]
            filtered_V = V[mask]
            
            
            if filtered_V.size > 0:
            
                plot_ts = True
                if plot_ts:
                    fig,ax = plt.subplots()
                    ax.plot(filtered_t, filtered_V)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['bottom'].set_visible(False)
                    ax.spines['left'].set_visible(False)
                    plt.xticks([])
                    plt.yticks([])
                    plot_scalebar(ax = ax, x_pos = filtered_t.min() - 1, y_pos = filtered_V.min() - 2, x_len = 5, y_len = 10)
                    fig.savefig(Path(fig_save, 'gaussian_filter', f'fluctuation_{trial}.png'))
                    fig.savefig(Path(fig_save, 'gaussian_filter', f'fluctuation_{trial}.eps'), format = 'eps', dpi = 300)
                
                kernel_size = 15000
                x = filtered_V
                x = gaussian_filter1d(x, sigma= kernel_size)
                y = np.ediff1d(x, to_begin = 0)
                y = y*40000
                
                fig,ax = plt.subplots()
                #ax.plot(binned_t, x)
                ax.plot(filtered_t, x)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['bottom'].set_visible(False)
                ax.spines['left'].set_visible(False)
                plt.xticks([])
                plt.yticks([])
                plot_scalebar(ax = ax, x_pos = filtered_t.min() - 1, y_pos = filtered_V.min() - 2, x_len = 5, y_len = 10)
                fig.savefig(Path(fig_save, 'gaussian_filter', f'gaussian_filtered_fluctuation_{trial}_{kernel_size}.png'))
                fig.savefig(Path(fig_save, 'gaussian_filter', f'gaussian_filtered_fluctuation_{trial}_{kernel_size}.eps'), format = 'eps', dpi = 300)
                
                plt.rcParams.update({'font.size': 18})
                fig, ax = plt.subplots()
                ax.plot(x, y, color = 'black')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.xlabel('Membrane Potential (mV)')
                plt.ylabel(r'$\frac{dV(t)}{dt}$ (mV/s)')
                fig.tight_layout()
                fig.savefig(Path(fig_save, 'gaussian_filter', f'phase_plot_{trial}_gaussian_{kernel_size}.png'))
                fig.savefig(Path(fig_save, 'gaussian_filter', f'phase_plot_{trial}_gaussian_{kernel_size}.eps'), format = 'eps', dpi = 300)
                   
        