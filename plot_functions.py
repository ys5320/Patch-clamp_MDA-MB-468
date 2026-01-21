'''
Author: your name
Date: 2024-07-11 16:06:20
LastEditTime: 2024-11-24 17:54:28
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\plot_functions.py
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
import math
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt

def plot_scalebar(ax,x_pos,y_pos,x_len,y_len,thickness = 3,color = 'b'):
    ax.plot([x_pos,x_pos],[y_pos,y_pos+y_len],linewidth = thickness,color = color)
    ax.plot([x_pos,x_pos+x_len],[y_pos,y_pos],linewidth = thickness,color = color)

def filter_cc_plot(data, times, V):
    
    start = data[f'plot_cc_start']
    end = data[f'plot_cc_end']
    time = times[(times>start)&(times<end)]
    V_cc = V[(times>=start)&(times<end)]


    mask = np.ones(len(time), dtype=bool)

    if pd.notna(data[f'plot_cc_drop']):
        # Extract stop ranges
        stop_ranges = data[f'plot_cc_drop']
        stop_ranges = re.findall(r'\[([0-9]*\.?[0-9]+),([0-9]*\.?[0-9]+)\]', stop_ranges)
        stop_ranges = [(float(start), float(end)) for start, end in stop_ranges]

        # Loop through each stop range and update the mask
        for start, end in stop_ranges:
            mask &= ~((time >= start) & (time <= end))

    # Apply the mask to filter out the time points and V_cc values
    filtered_times = time[mask]
    filtered_V_cc = V_cc[mask]
    
    return filtered_times, filtered_V_cc

def filter_cc_plot_nan(data, times, V):
    
    start = int(data[f'plot_cc_start'])
    end = int(data[f'plot_cc_end'])
    time = times[(times>start)&(times<end)]
    V_cc = V[(times>=start)&(times<end)]

    if pd.notna(data['plot_cc_drop']):
        # Extract stop ranges
        stop_ranges = data['plot_cc_drop']
        stop_ranges = re.findall(r'\[([0-9]*\.?[0-9]+),([0-9]*\.?[0-9]+)\]', stop_ranges)
        stop_ranges = [(float(start), float(end)) for start, end in stop_ranges]
        # Loop through each stop range and set values to NaN
        for start, end in stop_ranges:
            print(start, end)
            indices = (time >= start) & (time <= end)
            time[indices] = np.nan
            V_cc[indices] = np.nan
    
    return time, V_cc

def filter_cc_plot_pre(data, times, V):
    
    start = int(data[f'cc_pre_start'])
    end = int(data[f'cc_post_end'])
    time = times[(times>start)&(times<end)]
    V_cc = V[(times>=start)&(times<end)]

    if pd.notna(data['cc_pre_drop']):
        # Extract stop ranges
        stop_ranges = data['cc_pre_drop']
        stop_ranges = re.findall(r'\[([0-9]*\.?[0-9]+),([0-9]*\.?[0-9]+)\]', stop_ranges)
        stop_ranges = [(float(start), float(end)) for start, end in stop_ranges]
        # Loop through each stop range and set values to NaN
        for start, end in stop_ranges:
            print('pre start and end:',start, end)
            indices = (time >= start) & (time <= end)
            time[indices] = np.nan
            V_cc[indices] = np.nan
    
    return time, V_cc

def plot_cc_data(df_file,save_dir,toxin, HPC_num = None):
# This function serperates V_cc data, filering out the ones in vc mode.
    
    df = pd.read_csv(df_file)
    df = df[df.use == 'y']
    df = df[df.expt == toxin]
    #print(df)
    df.index = np.arange(df.shape[0])
    
    for idx, data in df.iterrows():
        if HPC_num is not None:  # allows running in parallel on HPC
            if idx != HPC_num:
                print(HPC_num, idx)
                continue
        print(data.trial_string)
        
        if pd.notna(data[f'plot_cc_start']):

            reader = neo.io.Spike2IO(filename=data.SMR_file,try_signal_grouping=False)
            
            # read the block
            bl = reader.read(lazy=False)[0]
            asig_t = bl.segments[0].analogsignals[0]
            # Extract sample times
            #times = asig_t.times.rescale('s').magnitude
            # Determine channel name, without leading b' 
            asig = asig_t
            ch = asig.name
            V_cc = {}
    
            # Extract sampling frequency
            fs = float(asig.sampling_rate)
            # Assign sampling times, sampling frequency and data to correct dictionary
            for asig in bl.segments[0].analogsignals:
                ch = asig.name
                times = asig.times.rescale('s').magnitude
                if ch == 'V_cc':

                    V_cc['times'] = times
                    V_cc['signal'] = np.array(asig)
                    print('the frequency of V_cc is', fs)

            V = np.squeeze(V_cc['signal'])
            
            if len(times) != len(V):
                print(f'raw times and V are not in same length, length of times is {len(times)}, length of V is {len(V)}')
                min_num = min(len(times), len(V))
                times = times[:min_num]
                V = V[:min_num]
            
            filtered_times, filtered_V_cc = filter_cc_plot_nan(data = data, times = times, V = V)
            filtered_times = np.array(filtered_times, dtype=float)
            filtered_V_cc = np.array(filtered_V_cc, dtype=float)
            
            #np.save(Path(save_dir, f'V_ts_{data.trial_string}.npy'), filtered_V_cc)
            #np.save(Path(save_dir, f't_ts_{data.trial_string}.npy'), filtered_times)
            print(filtered_V_cc.shape[0], filtered_times.shape[0])
            
            #y_up = int(math.ceil(filtered_V_cc.nanmax()))
            #y_bottom = int(math.floor(filtered_V_cc.nanmin()))
            
            y_up = int(math.ceil(np.nanmax(filtered_V_cc)))
            y_bottom = int(math.floor(np.nanmin(filtered_V_cc)))

            fig, axs = plt.subplots(figsize = (20,2))
            x = filtered_times - filtered_times[0]
            axs.plot(x, filtered_V_cc)
            axs.set_ylim(y_bottom, y_up)
            axs.set_xlim(0,3300)
            plot_scalebar(axs, 0 ,y_bottom, 300, y_up - y_bottom, thickness = 4, color = 'black')
            if data.infuse_toxin:
                axs.vlines(x= float(data.infuse_toxin - filtered_times[0]), ymin=y_bottom, ymax=y_up, linewidth=2, color='black', ls = 'dashed')
            if data.infuse_washout:
                axs.vlines(x= float(data.infuse_washout) - filtered_times[0], ymin=y_bottom, ymax=y_up, linewidth=2, color='black', ls = 'dashed')
            if data.infuse_toxin_again:
                axs.vlines(x= float(data.infuse_toxin_again) - filtered_times[0], ymin=y_bottom, ymax=y_up, linewidth=2, color='black', ls = 'dashed')
            #axs.axis('off')
            #axs[1].plot(times[(times>=t_min)&(times<t_max)], I_cc['signal'][(times>=t_min)&(times<t_max)])

            #axs[1].set_ylabel('I(pA)')
            #axs[1].set_xlabel('Time(s)')
            #axs.axis('off')
            axs.spines['top'].set_visible(False)
            axs.spines['right'].set_visible(False)
            axs.spines['bottom'].set_visible(False)
            axs.spines['left'].set_visible(False)
            #axs.get_xaxis().set_ticks([])
            plt.yticks([y_bottom, y_up], fontsize = 26)
            axs.yaxis.set_tick_params(width=4)
            plt.xticks([])
            #plt.ylabel('V (mV)', fontsize = 16)

            fig.tight_layout()
            fig.savefig(Path(save_dir,f'ts_{data.trial_string}_cc_recording.png'), format='png', dpi = 300)
            fig.savefig(Path(save_dir,f'ts_{data.trial_string}_cc_recording.eps'), format='eps', dpi = 300)

def plot_cc_pre(df_file,save_dir,HPC_num = None):
    #this function plots all pre condition timeseries as standard
    df = pd.read_csv(df_file)
    df = df[df.use == 'y']
    df.index = np.arange(df.shape[0])
    
    for idx, data in df.iterrows():
        if HPC_num is not None:  # allows running in parallel on HPC
            if idx != HPC_num:
                print(HPC_num, idx)
                continue
        print(data.trial_string)
        
        if pd.notna(data[f'cc_pre_start']):

            reader = neo.io.Spike2IO(filename=data.SMR_file,try_signal_grouping=False)
            
            # read the block
            bl = reader.read(lazy=False)[0]
            asig_t = bl.segments[0].analogsignals[0]
            # Extract sample times
            #times = asig_t.times.rescale('s').magnitude
            # Determine channel name, without leading b' 
            asig = asig_t
            ch = asig.name
            V_cc = {}
    
            # Extract sampling frequency
            fs = float(asig.sampling_rate)
            # Assign sampling times, sampling frequency and data to correct dictionary
            for asig in bl.segments[0].analogsignals:
                ch = asig.name
                times = asig.times.rescale('s').magnitude
                if ch == 'V_cc':

                    V_cc['times'] = times
                    V_cc['signal'] = np.array(asig)
                    print('the frequency of V_cc is', fs)

            V = np.squeeze(V_cc['signal'])
            
            if len(times) != len(V):
                print(f'raw times and V are not in same length, length of times is {len(times)}, length of V is {len(V)}')
                min_num = min(len(times), len(V))
                times = times[:min_num]
                V = V[:min_num]
            
            filtered_times, filtered_V_cc = filter_cc_plot_pre(data = data, times = times, V = V)
            filtered_times = np.array(filtered_times, dtype=float)
            filtered_V_cc = np.array(filtered_V_cc, dtype=float)

            print(filtered_V_cc.shape[0], filtered_times.shape[0])
            print(filtered_V_cc.min(), filtered_V_cc.max())
            
            y_up = int(math.ceil(np.nanmax(filtered_V_cc)))
            y_bottom = int(math.floor(np.nanmin(filtered_V_cc)))

            fig, axs = plt.subplots(figsize = (20,2))
            x = filtered_times - filtered_times[0]
            print(x.max())
            axs.plot(x, filtered_V_cc)
            axs.set_ylim(y_bottom, y_up)
            axs.set_xlim(0,1500)
            plot_scalebar(axs, 0 ,y_bottom, 60, y_up - y_bottom, thickness = 4, color = 'black')
            if data.infuse_toxin:
                axs.vlines(x= float(data.infuse_toxin - filtered_times[0]), ymin=y_bottom, ymax=y_up, linewidth=2, color='black', ls = 'dashed')
            if data.infuse_washout:
                axs.vlines(x= float(data.infuse_washout) - filtered_times[0], ymin=y_bottom, ymax=y_up, linewidth=2, color='black', ls = 'dashed')
            if data.infuse_toxin_again:
                axs.vlines(x= float(data.infuse_toxin_again) - filtered_times[0], ymin=y_bottom, ymax=y_up, linewidth=2, color='black', ls = 'dashed')

            axs.spines['top'].set_visible(False)
            axs.spines['right'].set_visible(False)
            axs.spines['bottom'].set_visible(False)
            axs.spines['left'].set_visible(False)
            plt.yticks([y_bottom, y_up], fontsize = 26)
            axs.yaxis.set_tick_params(width=4)
            plt.xticks([])

            fig.tight_layout()
            fig.savefig(Path(save_dir,f'ts_{data.trial_string}_cc_recording.png'), format='png', dpi = 300)
            fig.savefig(Path(save_dir,f'ts_{data.trial_string}_cc_recording.eps'), format='eps', dpi = 300)

def plot_fluctuations(df_file, save_dir, fig_dir, HPC_num = None):
    
    df = pd.read_csv(df_file)
    df = df[df.use == 'y']
    df = df[~df['phase_duration'].isna()]
    #df = df[df.expt == toxin]
    #print(df)
    df.index = np.arange(df.shape[0])
    
    for idx, data in df.iterrows():
        if HPC_num is not None:  # allows running in parallel on HPC
            if idx != HPC_num:
                print(HPC_num, idx)
                continue
        print(data.trial_string)
        data_dir = Path(save_dir,f'{data.trial_string}')
            
        expt = data.expt
        
        trial = data.trial_string
        data_dir = Path(save_dir, trial)
        expt = data.expt

        if pd.notna(data['phase_duration']):
            print(trial)
            V = np.load(Path(data_dir, f'Vcc_cc_filtered_{expt}_pre.npy'))
            t = np.load(Path(data_dir, f'times_Vcc_cc_filtered_{expt}_pre.npy'))
            
            #mask = np.zeros(len(t), dtype=bool)
            
            stop_ranges = data['phase_duration']
            stop_ranges = re.findall(r'\[(\d+\.\d+),(\d+\.\d+)\]', stop_ranges)
            stop_ranges = [(float(start), float(end)) for start, end in stop_ranges]
            # Loop through each stop range and update the mask
            i = 1
            for start, end in stop_ranges:
                #mask |= ((t >= start) & (t <= end))  
                mask = (t >= start) & (t <= end)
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
                        fig.savefig(Path(fig_dir, f'fluctuation_{trial}_{i}.png'))
                        fig.savefig(Path(fig_dir, f'fluctuation_{trial}_{i}.eps'), format = 'eps', dpi = 300)
                    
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
                        fig.savefig(Path(fig_dir, f'gaussian_filtered_fluctuation_{trial}_{kernel_size}_{i}.png'))
                        fig.savefig(Path(fig_dir, f'gaussian_filtered_fluctuation_{trial}_{kernel_size}_{i}.eps'), format = 'eps', dpi = 300)
                        
                        plt.rcParams.update({'font.size': 18})
                        fig, ax = plt.subplots()
                        ax.plot(x, y, color = 'black')
                        ax.spines['top'].set_visible(False)
                        ax.spines['right'].set_visible(False)
                        plt.xlabel('Membrane Potential (mV)')
                        plt.ylabel(r'Rate of $V_{m}$ Change (mV/s)')
                        fig.tight_layout()
                        fig.savefig(Path(fig_dir, f'phase_plot_{trial}_gaussian_{kernel_size}_{i}.png'))
                        fig.savefig(Path(fig_dir, f'phase_plot_{trial}_gaussian_{kernel_size}_{i}.eps'), format = 'eps', dpi = 300)
                        
                        i += 1
                        
def highpass_filter(data, cutoff_freq, fs, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff_freq / nyquist
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    return filtfilt(b, a, data)

def plot_highpass_filtered_trials(df_file, save_dir, toxin, cutoff_freq=100, HPC_num=None):
    df = pd.read_csv(df_file)
    df = df[df.use == 'y']
    df = df[df.expt == toxin]
    df.index = np.arange(df.shape[0])
    
    for idx, data in df.iterrows():
        if HPC_num is not None and idx != HPC_num:
            continue
        print(data.trial_string)
        
        if pd.notna(data.get('plot_cc_start')):

            reader = neo.io.Spike2IO(filename=data.SMR_file, try_signal_grouping=False)
            bl = reader.read(lazy=False)[0]

            fs = float(bl.segments[0].analogsignals[0].sampling_rate)
            V_cc = {}
            for asig in bl.segments[0].analogsignals:
                ch = asig.name
                times = asig.times.rescale('s').magnitude
                if ch == 'V_cc':
                    V_cc['times'] = times
                    V_cc['signal'] = np.array(asig)
                    print('the frequency of V_cc is', fs)

            V = np.squeeze(V_cc['signal'])
            times = V_cc['times']
            if len(times) != len(V):
                min_len = min(len(times), len(V))
                times = times[:min_len]
                V = V[:min_len]

            filtered_times, filtered_V_cc = filter_cc_plot_nan(data=data, times=times, V=V)
            filtered_times = np.array(filtered_times, dtype=float)
            filtered_V_cc = np.array(filtered_V_cc, dtype=float)

            V_filtered = highpass_filter(filtered_V_cc, cutoff_freq, fs)

            y_up = int(math.ceil(np.nanmax(V_filtered)))
            y_bottom = int(math.floor(np.nanmin(V_filtered)))

            fig, axs = plt.subplots(figsize=(20, 2))
            x = filtered_times - filtered_times[0]
            axs.plot(x, V_filtered)
            axs.set_ylim(y_bottom, y_up)
            axs.set_xlim(0, 3300)
            plot_scalebar(axs, 0, y_bottom, 300, y_up - y_bottom, thickness=4, color='black')

            if data.infuse_toxin:
                axs.vlines(float(data.infuse_toxin - filtered_times[0]), y_bottom, y_up, linewidth=2, color='black', ls='dashed')
            if data.infuse_washout:
                axs.vlines(float(data.infuse_washout - filtered_times[0]), y_bottom, y_up, linewidth=2, color='black', ls='dashed')
            if data.infuse_toxin_again:
                axs.vlines(float(data.infuse_toxin_again - filtered_times[0]), y_bottom, y_up, linewidth=2, color='black', ls='dashed')

            axs.spines['top'].set_visible(False)
            axs.spines['right'].set_visible(False)
            axs.spines['bottom'].set_visible(False)
            axs.spines['left'].set_visible(False)
            plt.yticks([y_bottom, y_up], fontsize=26)
            axs.yaxis.set_tick_params(width=4)
            plt.xticks([])

            fig.tight_layout()
            fig.savefig(Path(save_dir, f'ts_{data.trial_string}_cc_filtered_{cutoff_freq}Hz.png'), dpi=300)
            fig.savefig(Path(save_dir, f'ts_{data.trial_string}_cc_filtered_{cutoff_freq}Hz.eps'), format='eps', dpi=300)
            plt.close()