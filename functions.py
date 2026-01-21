'''
Author: Yilin Sun
Date: 2024-06-25 13:03:15
LastEditTime: 2024-11-25 19:08:26
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_231\functions.py
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import neo
from pathlib import Path
import os
import re
from sklearn.linear_model import LinearRegression
from scipy import optimize
import math
from sklearn.metrics import r2_score
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import mean_squared_error

def find_vrest_std(df_file, save_dir, HPC_num = None):
    df = pd.read_csv(df_file)
    df = df[df.use == 'y']
    df = df[~df[f'upper_duration'].isna()]
    conditions = ['upper','lower']
    for condition in conditions:
        #df = df[~df[f'{condition}_duration'].isna()]
        df.index = np.arange(df.shape[0])
        
        for idx, data in df.iterrows():
            if HPC_num is not None:  # allows running in parallel on HPC
                if idx != HPC_num:
                    print(HPC_num, idx)
                    continue
            print(data.trial_string)
            data_dir = Path(save_dir,f'{data.trial_string}')
                
            expt = data.expt

            if pd.notna(data[f'{condition}_duration']):
                print(data.trial_string)
                V = np.load(Path(data_dir, f'Vcc_cc_filtered_{expt}_pre.npy'))
                t = np.load(Path(data_dir, f'times_Vcc_cc_filtered_{expt}_pre.npy'))
                
                #mask = np.zeros(len(t), dtype=bool)            
                stop_ranges = data[f'{condition}_duration']
                stop_ranges = re.findall(r'\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]', stop_ranges)
                stop_ranges = [(float(start), float(end)) for start, end in stop_ranges]
                
                std = []
                # Loop through each stop range and update the mask
                for start, end in stop_ranges:
                    #mask |= ((t >= start) & (t <= end))      
                    mask = ((t >= start) & (t <= end))     
                    # Apply the mask to filter out the time points and V_cc values
                    #filtered_t = t[mask]
                    filtered_V = V[mask]          
                    if filtered_V.size > 0:                 
                        std.append(np.std(filtered_V))
                print(condition,'std is', std)
                np.save(Path(data_dir,f'std_{condition}.npy'),std)

def find_vrest_rmse(df_file, save_dir, HPC_num = None):
    conditions = ['upper','lower']
    df = pd.read_csv(df_file)
    df = df[df.use == 'y']
    df = df[~df[f'upper_duration'].isna()]
    for condition in conditions:
        #df = df[~df[f'{condition}_duration'].isna()]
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

            if pd.notna(data[f'{condition}_duration']):
                print(data.trial_string)
                V = np.load(Path(data_dir, f'Vcc_cc_filtered_{expt}_pre.npy'))
                t = np.load(Path(data_dir, f'times_Vcc_cc_filtered_{expt}_pre.npy'))
                
                #mask = np.zeros(len(t), dtype=bool)            
                stop_ranges = data[f'{condition}_duration']
                stop_ranges = re.findall(r'\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]', stop_ranges)
                stop_ranges = [(float(start), float(end)) for start, end in stop_ranges]
                
                rmse = []
                # Loop through each stop range and update the mask
                for start, end in stop_ranges:
                    #mask |= ((t >= start) & (t <= end))      
                    mask = ((t >= start) & (t <= end))           
                    # Apply the mask to filter out the time points and V_cc values
                    #filtered_t = t[mask]
                    filtered_V = V[mask]          
                    
                    if filtered_V.size > 0:
                        x = np.arange(len(filtered_V)).reshape(-1, 1)
                        y = np.array(filtered_V)                  
                        model = LinearRegression()
                        model.fit(x, y)
                        y_pred = model.predict(x)
                        rmse.append(np.sqrt(mean_squared_error(y, y_pred)))
                print(condition,'rmse is', rmse)
                np.save(Path(data_dir,f'rmse_{condition}.npy'),rmse)
                    
def find_derivative(df_file, save_dir,top_percent = 0.1, HPC_num = None):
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

        if pd.notna(data['phase_duration']):
            print(data.trial_string)
            V = np.load(Path(data_dir, f'Vcc_cc_filtered_{expt}_pre.npy'))
            t = np.load(Path(data_dir, f'times_Vcc_cc_filtered_{expt}_pre.npy'))
            
            #mask = np.zeros(len(t), dtype=bool)
            
            stop_ranges = data['phase_duration']
            stop_ranges = re.findall(r'\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]', stop_ranges)
            stop_ranges = [(float(start), float(end)) for start, end in stop_ranges]
            
            de_depo = []
            de_hypo = []
            # Loop through each stop range and update the mask
            for start, end in stop_ranges:
                #mask |= ((t >= start) & (t <= end))  
                mask = (t >= start) & (t <= end)            
                # Apply the mask to filter out the time points and V_cc values
                filtered_t = t[mask]
                filtered_V = V[mask]          
                
                if filtered_V.size > 0:
                    
                    kernel_size = 15000
                    x = filtered_V
                    x = gaussian_filter1d(x, sigma= kernel_size)
                    y = np.ediff1d(x, to_begin = 0)
                    y = y*40000
                    
                    y_depo = np.unique(y[y>0])
                    y_hypo = np.unique(y[y<0])
                    y_hypo = abs(y_hypo)
                    
                    n_depo = int(len(y_depo)*top_percent)
                    n_hypo = int(len(y_hypo)*top_percent)
                    print(len(y_depo), len(y_hypo))
                    print(n_depo,n_hypo)
                    
                    de_depo.append(y_depo[y_depo.argsort()[-n_depo:]])
                    de_hypo.append(y_hypo[y_hypo.argsort()[-n_hypo:]])
            print('depo derivative',de_depo, 'hypo derivative', de_hypo)
            print(len(de_depo), len(de_hypo))
            np.save(Path(data_dir,f'derivative_depo_gaussian_filtered_top_{top_percent}.npy'),de_depo)
            np.save(Path(data_dir,f'derivative_hypo_gaussian_filtered_top_{top_percent}.npy'),de_hypo)
                    
                    
def filter_cc(condition, data, times, V):
    
    start = data[f'cc_{condition}_start']
    end = data[f'cc_{condition}_end']
    if len(times) != len(V):
        print(f'raw times and V are not in same length, length of times is {len(times)}, length of V is {len(V)}')
        min_num = min(len(times), len(V))
        times = times[:min_num]
        V = V[:min_num]
    time = times[(times>start)&(times<end)]
    V_cc = V[(times>=start)&(times<end)]


    mask = np.ones(len(time), dtype=bool)

    if pd.notna(data[f'cc_{condition}_drop']):
        # Extract stop ranges
        stop_ranges = data[f'cc_{condition}_drop']
        stop_ranges = re.findall(r'\[(\d+),(\d+)\]', stop_ranges)
        stop_ranges = [(int(start), int(end)) for start, end in stop_ranges]

        # Loop through each stop range and update the mask
        for start, end in stop_ranges:
            mask &= ~((time >= start) & (time <= end))

    # Apply the mask to filter out the time points and V_cc values
    filtered_times = time[mask]
    filtered_V_cc = V_cc[mask]
    
    return filtered_times, filtered_V_cc

def average_each_time_bin(data, window):
# average time series every time window in scale of seconds
    num_full_chunks = (len(data) // (int(40000*window)))
    #print('calculating num_full_chunks',(40000*window), len(data))
    #print(num_full_chunks)
    # Initialize list to hold the averages
    averages = []

    # Compute averages for full chunks
    for i in range(num_full_chunks):
        chunk = data[i * int(40000 * window): (i + 1) * int(40000 * window)]
        averages.append(chunk.mean())

    # Compute average for the remaining part
    if (len(data) % int(40000*window)) != 0:
        remaining_chunk = data[num_full_chunks * int(40000 * window):]
        averages.append(remaining_chunk.mean())

    # Convert averages list to a numpy array if needed
    averages = np.array(averages)
    return averages

def calculate_running_para(data, window):
    '''
    V_chunk = data
    # Initialize variables
    running_ave = np.zeros_like(V_chunk, dtype=float)
    running_var = np.zeros_like(V_chunk, dtype=float)

    mean = 0.0
    M2 = 0.0  # Sum of squares of differences from the current mean
    n = 0

    # Calculate running statistics using Welford's algorithm
    for i, x in enumerate(V_chunk):
        n += 1
        delta = x - mean
        mean += delta / n
        delta2 = x - mean
        M2 += delta * delta2
        
        running_ave[i] = mean
        running_var[i] = M2 / n  # Population variance
    running_st = np.sqrt(running_var)
    return running_ave, running_var, running_st
    '''
    # average time series every time window
    num_full_chunks = len(data) // (40000*window)
    #print(num_full_chunks)
    # Initialize list to hold the averages
    averages = []
    var = []
    std = []

    # Compute averages for full chunks
    for i in range(num_full_chunks):
        chunk = data[i * int(40000 * window): (i + 1) * int(40000 * window)]
        averages.append(chunk.mean())
        var.append(chunk.var())
        std.append(chunk.std())

    # Compute average for the remaining part
    if len(data) % (40000*window) != 0:
        remaining_chunk = data[num_full_chunks * int(40000 * window):]
        averages.append(remaining_chunk.mean())
        var.append(remaining_chunk.var())
        std.append(remaining_chunk.std())

    # Convert averages list to a numpy array if needed
    averages = np.array(averages)
    var = np.array(var)
    std = np.array(std)
    return averages, var, std

def get_cc_chunk(df_file,save_dir,toxin,chunk_time = 10,HPC_num = None):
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
        data_dir = Path(save_dir,f'{data.trial_string}')
        if not os.path.exists(data_dir):
            #os.mkdir(data_dir)
            os.makedirs(data_dir, exist_ok=True)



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
        
        for condition in ['pre','post','washout']:
            if pd.notna(data[f'cc_{condition}_start']):
        
                filtered_times, filtered_V_cc = filter_cc(condition = condition,
                                                                data = data, times = times, V = V)
                
                #print(f'in {condition}, the length of filtered_times and filtered_V_cc are', filtered_times.shape, filtered_V_cc.shape)
                print(f'in {condition}, the min and max values of filtered_V_cc are', filtered_V_cc.min(), filtered_V_cc.max())
                if filtered_times.shape != filtered_V_cc.shape:
                    print('maybe sth wrong here',f' times shape {filtered_times.shape}',f' V_cc shape {filtered_V_cc.shape}')
                
                print(f'in {condition}, time duration is ', (filtered_times.max() - filtered_times.min())/60,'min')
                '''
                if (filtered_times.max() - filtered_times.min())/60 > chunk_time:
                    data_times = filtered_times[-int(fs*chunk_time):]
                    data_cc = filtered_V_cc[-int(fs*chunk_time):]
                else:
                    data_times = filtered_times
                    data_cc = filtered_V_cc
                '''
                data_times = filtered_times
                data_cc = filtered_V_cc
                
                print(f'in {condition}, length of chunks', data_times.shape,f'starting from {data_times[0]}', f'original start is {filtered_times[0]}')
                
                np.save(Path(data_dir,f'times_Vcc_cc_chunk_{chunk_time}min_{data.expt}_{condition}.npy'),data_times)
                np.save(Path(data_dir,f'Vcc_cc_chunk_{chunk_time}min_{data.expt}_{condition}.npy'),data_cc)
                
                std_cc = np.std(data_cc)
                np.save(Path(data_dir,f'std_{chunk_time}min_{data.expt}_{condition}.npy'),std_cc)
                cv = np.std(data_cc) / np.mean(data_cc)
                #np.save(Path(data_dir,f'cv_{chunk_time}min_{data.expt}_{condition}.npy'),cv)
                print(f'std is {std_cc}, cv is {cv}')             

def load_cc_data(df_file,save_dir,toxin,HPC_num = None, running_window_std = 1):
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
        data_dir = Path(save_dir,f'{data.trial_string}')
        if not os.path.exists(data_dir):
            #os.mkdir(data_dir)
            os.makedirs(data_dir, exist_ok=True)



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
        
        for condition in ['pre','post','washout']:
            if pd.notna(data[f'cc_{condition}_start']):
        
                filtered_times, filtered_V_cc = filter_cc(condition = condition,
                                                                data = data, times = times, V = V)
                
                print(f'in {condition}, the length of filtered_times and filtered_V_cc are', filtered_times.shape, filtered_V_cc.shape)
                print(f'in {condition}, the min and max values of filtered_V_cc are', filtered_V_cc.min(), filtered_V_cc.max())
                
                
                #find the start of the time chunks.
                diffs = np.diff(filtered_times)
                # Find indices where the difference is greater than 1
                discontinuity_indices = np.where(diffs > 1)[0] + 1
                running_window = running_window_std
                running_window_derivative = 0.2
        
                if discontinuity_indices.size == 0:
                    mean, var, std = calculate_running_para(data = filtered_V_cc, window = running_window)
                    V_cc_window = average_each_time_bin(data = filtered_V_cc, window = running_window)
                    times_window = average_each_time_bin(data = filtered_times, window = running_window)
                    V_de = average_each_time_bin(data = filtered_V_cc, window = running_window_derivative)
                    t_de = average_each_time_bin(data = filtered_times, window = running_window_derivative)
                    derivative = np.ediff1d(V_de, to_begin = 0)
                    derivative = derivative/running_window_derivative
                    
                    V_smooth = gaussian_filter1d(V_de, sigma= 3)
                    de_smooth = np.ediff1d(V_smooth, to_begin = 0)
                    de_smooth = de_smooth/running_window_derivative
                    
                    print(f'in {condition}, no discontinuity, max and min of derivative',derivative.max(),derivative.min())
                    print(f'V_cc_windows length and max and min are {len(V_cc_window), V_cc_window.max(), V_cc_window.min()}')
                    
                else:
                    print(f'in {condition}, has discontinuity',len(discontinuity_indices),filtered_times[discontinuity_indices])
                    time_chunks = np.split(filtered_times, discontinuity_indices)
                    V_cc_chunks = np.split(filtered_V_cc, discontinuity_indices)
                    
                    # average V_cc every certain time window.
                    times_window = []
                    V_cc_window = []
                    derivative = []
                    mean = []
                    var = []
                    std = []
                    V_de = []
                    t_de = []
                    de_smooth = []
                    
                    for chunk in V_cc_chunks:
                        V_chunk = average_each_time_bin(data = chunk, window = running_window)
                        print('length of V_chunk after binning',len(V_chunk))
                        V_cc_window.append(V_chunk)
                        
                        V_de_t = average_each_time_bin(data = chunk, window = running_window_derivative)
                        de = np.ediff1d(V_de_t, to_begin = 0)
                        de = de/running_window_derivative
                        V_de.append(V_de_t)
                        
                        V_de_smooth = gaussian_filter1d(V_de_t, sigma= 3)
                        de_smooth_t = np.ediff1d(V_de_smooth, to_begin = 0)
                        de_smooth_t = de_smooth_t/running_window_derivative
                        de_smooth.append(de_smooth_t)
                        print('max and min of derivatives',de.max(),de.min())
                        derivative.append(de)
                        
                        running_mean, running_var, running_std = calculate_running_para(data = chunk, window = running_window)
                        if running_mean.size != V_chunk.size:
                            print('sth wrong here!')
                        print(running_mean.size, V_chunk.size)
                        
                        mean.append(running_mean)
                        var.append(running_var)
                        std.append(running_std)
                        
                    for chunk in time_chunks:
                        time_chunk = average_each_time_bin(data = chunk, window = running_window)
                        time_chunk = time_chunk[~np.isnan(time_chunk)]
                        print('the lenght of time chunk after binning',len(time_chunk), 'should agree with above V_chunk length')
                        times_window.append(time_chunk)
                        t_de_t = average_each_time_bin(data = chunk, window = running_window_derivative)
                        t_de.append(t_de_t)

                    mean = np.concatenate(mean)
                    var = np.concatenate(var)
                    std = np.concatenate(std)
                    derivative = np.concatenate(derivative)
                    times_window = np.concatenate(times_window)
                    V_cc_window = np.concatenate(V_cc_window) #V_cc_window is the array of averaged V for each time window.
                    V_de = np.concatenate(V_de)
                    t_de = np.concatenate(t_de)
                    de_smooth = np.concatenate(de_smooth)
                
                    print(V_cc_window.shape,times_window.shape, V_cc_window.min(),V_cc_window.max())
                
                np.save(Path(data_dir,f'times_Vcc_cc_windowed_{running_window}s_{data.expt}_{condition}.npy'),times_window)
                np.save(Path(data_dir,f'Vcc_cc_windowed_{running_window}s_{data.expt}_{condition}.npy'),V_cc_window)
                
                np.save(Path(data_dir,f'running_mean_{running_window}s_{data.expt}_{condition}.npy'),mean)
                np.save(Path(data_dir,f'running_var_{running_window}s_{data.expt}_{condition}.npy'),var)
                np.save(Path(data_dir,f'running_std_{running_window}s_{data.expt}_{condition}.npy'),std)
                
                np.save(Path(data_dir,f'derivative_{data.expt}_{condition}_{running_window_derivative}.npy'),derivative)
                np.save(Path(data_dir,f'V_for_derivative_{data.expt}_{condition}_{running_window_derivative}.npy'),V_de)
                np.save(Path(data_dir,f'time_for_derivative_{data.expt}_{condition}_{running_window_derivative}.npy'),t_de)
                print('the lengh of derivative',derivative.shape, f'the number should roughly agree with {filtered_times.shape[0]/(running_window_derivative*40000)}')
                print(f'in {condition}, the min and max of derivative is {derivative.min(), derivative.max()}')

                np.save(Path(data_dir,f'times_Vcc_cc_filtered_{data.expt}_{condition}.npy'),filtered_times)
                np.save(Path(data_dir,f'Vcc_cc_filtered_{data.expt}_{condition}.npy'),filtered_V_cc)
                
                np.save(Path(data_dir,f'derivative_smoothed_{data.expt}_{condition}_{running_window_derivative}.npy'),de_smooth)
                print(f'finished saving {data.trial_string} {condition} times and V_cc')
            
def load_vc_data(df_file, save_dir, toxin, HPC_num = None):
# This function gets I_vc and V_vc data on depolarization and hyperpolarization states respectively.

    df = pd.read_csv(df_file)
    df = df[df.use == 'y']
    df = df[df.expt == toxin]
    df.index = np.arange(df.shape[0])
    
    for idx, data in df.iterrows():
        if HPC_num is not None:  # allows running in parallel on HPC
            if idx != HPC_num:
                print(HPC_num, idx)
                continue
        
        data_dir = Path(save_dir,f'{df.trial_string[idx]}')
        if not os.path.exists(data_dir):
            os.mkdir(data_dir)
            
        reader = neo.io.Spike2IO(filename=data['SMR_file'],try_signal_grouping=False)
        # read the block
        bl = reader.read(lazy=False)[0]
        asig_t = bl.segments[0].analogsignals[0]
        # Extract sample times
        #times = asig_t.times.rescale('s').magnitude
        # Determine channel name, without leading b' 
        asig = asig_t
        ch = asig.name

        V_vc = {}
        I_vc = {}
        # Extract sampling frequency
        #fs = float(asig.sampling_rate)
        # Assign sampling times, sampling frequency and data to correct dictionary
        for asig in bl.segments[0].analogsignals:
            ch = asig.name
            times = asig.times.rescale('s').magnitude

            if ch == 'I_vc':

                I_vc['times'] = times
                I_vc['signal'] = np.array(asig)

            elif ch == 'V_vc':

                V_vc['times'] = times
                V_vc['signal'] = np.array(asig)

        V = np.squeeze(V_vc['signal'])
        I = np.squeeze(I_vc['signal'])
        
        if len(times) != len(V):
            print(f'raw times and V are not in same length, length of times is {len(times)}, length of V is {len(V)}')
            min_num = min(len(times), len(V), len(I))
            times = times[:min_num]
            V = V[:min_num]
            I = I[:min_num]
        
        for condition in ['pre_depo', 'pre_hypo','post_depo', 'post_hypo','washout_depo', 'washout_hypo']:
            calculate_para_for_vc(condition, data = data, times = times, V = V, I = I, data_dir = data_dir)
        
def model_func(t, A, K, C):
    return A * np.exp(K * t) + C
def fit_exp_nonlinear(t, y):
    opt_parms, parm_cov = optimize.curve_fit(model_func, t, y, p0=[1,-0.5, 1],maxfev = 5000)
    A, K, C = opt_parms
    return A, K, C
def integrate(x, y):
    area = np.trapz(y=y, x=x)
    return area

def calculate_para_for_vc(condition, data, times, V, I, data_dir):
# Calculate G (in nano Siemens) and reversal potential (V_rev in mV), and specific G (G/C, G in uS, C in u-Farad).
    mask = np.zeros(len(times), dtype=bool)

    if pd.notna(data[f'vc_{condition}']):
        # Extract stop ranges
        stop_ranges = data[f'vc_{condition}']
        stop_ranges = re.findall(r'\[(\d+),(\d+)\]', stop_ranges)
        stop_ranges = [(int(start), int(end)) for start, end in stop_ranges]

        Vs_eg = []
        Is_eg = []
        g = []
        V_rev = []
        Cm = []
        g_spec = []
        # Loop through each stop range and update the mask
        for start, end in stop_ranges:
            mask |= ((times >= start) & (times <= end))
            v_temp = V[(times >= start)& (times <= end)]
            i_temp = I[(times >= start)& (times <= end)]
            t_temp = times[(times >= start) & (times <= end)]


            t_ramp = t_temp[(v_temp < -119)&(v_temp > -120)][0]
            #print(t_ramp)
            Vs_eg.append(v_temp[(t_temp>=t_ramp)&(t_temp<t_ramp+0.999)])
            Is_eg.append(i_temp[(t_temp>=t_ramp)&(t_temp<t_ramp+0.999)])
            vs_temp = v_temp[(t_temp>=t_ramp)&(t_temp<t_ramp+0.999)]
            is_temp = i_temp[(t_temp>=t_ramp)&(t_temp<t_ramp+0.999)]
            #print(vs_temp, is_temp)
            v_g = vs_temp[(vs_temp>-100)&(vs_temp<50)]
            i_g = is_temp[(vs_temp>-100)&(vs_temp<50)]
            g.append((i_g[-1] - i_g[0])/ (v_g[-1] - v_g[0]))
            # Create and fit the model
            model = LinearRegression()
            lim = 10
            model.fit(v_g[(i_g>= -lim)&(i_g<= lim)].reshape(-1,1), i_g[(i_g>= -lim)&(i_g<= lim)].reshape(-1,1))

            # Get the slope (coefficient) and intercept
            slope = model.coef_[0]
            intercept = model.intercept_

            # Calculate the x-intercept
            x_intercept = -intercept / slope 
            V_rev.append(x_intercept[0])

            #now calculate capacitance

            #find the peak of a pulse test current after the ramp
            t_range = t_temp[(t_temp>=t_ramp+1.2)&(t_temp<t_ramp+1.5)]
            I_range = i_temp[(t_temp>=t_ramp+1.2)&(t_temp<t_ramp+1.5)]
            #t_max is the time point of the peak
            t_max = t_range[I_range.argmax()]
            #find the non-linear line that needed to be fit - 70% of the whole curve
            t = times[(times>=t_max)&(times<t_max+0.007)]
            ttest = t - t[0]
            I_exp = I[(times>=t_max)&(times<t_max+0.007)]
            y = I_exp - I_exp.min()
            #fit_y is the fitted curve.
            A, K, C = fit_exp_nonlinear(ttest, y)
            fit_y = model_func(ttest, A, K, C)
            r2 = r2_score(y, fit_y)
            print('Fitting r2:',r2)
            if r2 < 0.8:
                print(vs_temp, is_temp, t)
                print('Should redo this cell and refind the time - not fitting well.',r2)
                raise ValueError('Not fitting well - redo!')

            #and then find the upper and lower V and I of the test pulse (the I should be in the rest 30% part).
            I_u = I[(times>=t_max+0.007)&(times<t_max+0.009)].mean()
            I_l = I[(times>=t_max+0.017)&(times<t_max+0.019)].mean()

            V_u = V[(times>=t_max+0.002)&(times<t_max+0.004)].mean()
            V_l = V[(times>=t_max+0.012)&(times<t_max+0.014)].mean()

            if any(m<0 for m in fit_y):
                integrate_part = fit_y + np.abs(fit_y.min())
                #if any(n < 0 for n in integrate_part):
                    #print('Warning - still have netative values here')
            else:
                integrate_part = fit_y - fit_y.min()
            
            #if any(n < 0 for n in integrate_part):
                #print('Warning - still have netative values here')
            q1 = integrate(ttest, integrate_part)
            q1 = q1*1e-12
            tau = 1/-K #tau is in seconds
            q2 = (I_u - I_l)*1e-12 * tau #tau is in seconds, deltaI is in pico-amps
            cm = (q1+q2)/(V_u - V_l)
            cm = cm/1e-3 #cm is now in micro-farad
            #Cm.append(cm*1e12)#now cm is in pF
            Cm.append(cm)
            g_spec.append(((i_g[-1] - i_g[0])/ (v_g[-1] - v_g[0]))/cm)
            #g is now in micro-Siemens/micro-Farad, so it's in Siemens/Farad.
            
        # Apply the mask to filter out the time points and V_cc values
        times_vc = times[mask]
        v_vc = V[mask]
        i_vc = I[mask]
        
        #the units in the names are not correct, capacitance is in uF, conductance is in uS, specific conductance is in S/F.
        np.save(Path(data_dir,f'{condition}_times_vc.npy'),times_vc)
        np.save(Path(data_dir,f'{condition}_v_vc.npy'),v_vc)
        np.save(Path(data_dir,f'{condition}_i_vc.npy'),i_vc)
        np.save(Path(data_dir,f'{condition}_ramp_v_vc.npy'),Vs_eg)
        np.save(Path(data_dir,f'{condition}_ramp_i_vc.npy'),Is_eg)
        np.save(Path(data_dir,f'{condition}_g_in_uS.npy'),g)
        np.save(Path(data_dir,f'{condition}_g_spec_in_S_F.npy'),g_spec)
        np.save(Path(data_dir,f'{condition}_V_rev_in_mV.npy'),V_rev)
        np.save(Path(data_dir,f'{condition}_Capacitance_in_uFarad.npy'),Cm)
        print(f'finished saving {data.trial_string} {condition} vc.')


# =============================================================================
# UNIT CLARIFICATION FOR CONDUCTANCE CALCULATIONS
# =============================================================================
# Due to unit conversion handling in this script, the output values differ from
# the units stated in the filenames. The correct units are:
#
# - Capacitance (saved as '*_Capacitance_in_uFarad.npy'):
#   Actual unit is NOT µF. See note below.
#
# - Conductance (saved as '*_g_in_uS.npy'):
#   Actual unit: nS (nano-Siemens)
#   (calculated as pA/mV, which equals nS)
#
# - Specific conductance (saved as '*_g_spec_in_S_F.npy'):
#   Actual unit: nS/F (nano-Siemens per Farad)
#   To convert to S/F, multiply saved values by 1e-9.
#
# Example:
#   Saved g_spec value: 33.3e9 (labelled as S/F)
#   Actual value: 33.3e9 * 1e-9 = 33.3 S/F
#
# For plotting and reporting, multiply g_spec values by 1e-9 to obtain
# specific conductance in S/F.
# =============================================================================       