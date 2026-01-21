'''
Author: Yilin Sun
Date: 2024-06-26 11:57:40
LastEditTime: 2024-11-21 18:27:13
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_468\concat_data.py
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


def concat_pre(df, filename):
    
    if '.npy' in filename:
        arrays = []
        for idx, row in df.iterrows():
            data_dir = Path(save_dir, row.trial_string)
            file_path = os.path.join(data_dir,filename)
            if os.path.isfile(file_path):
                arrays.append(np.load(file_path))
        concatenated_array = np.concatenate(arrays, axis=None)
        print("Concatenation complete. The shape of the concatenated array is:", concatenated_array.shape)
        output_path = os.path.join(save_dir, 'concat_data', f'concatenated_{filename[:-4]}.npy')
        np.save(output_path, concatenated_array)
        print(f"Concatenated  array saved to {output_path}")
    
    else:
        arrays = []
        expt = df.expt.unique()
        for exp in expt:
            plot_df = df[df.expt == exp]
            for idx, row in plot_df.iterrows():
                data_dir = Path(save_dir, row.trial_string)
                file_path = os.path.join(data_dir,f'{filename}_{exp}_pre.npy')
                if os.path.isfile(file_path):
                    arrays.append(np.load(file_path))
        print(len(arrays))
        if len(arrays)==0:
            print(filename)
        
        else:
            concatenated_array = np.concatenate(arrays, axis=None)
            print("Concatenation complete. The shape of the concatenated array is:", concatenated_array.shape)
            save_path = Path(save_dir, 'concat_data',toxin)
            if not os.path.exists(save_path):
                os.mkdir(save_path)
            output_path = os.path.join(save_path, f'concatenated_{filename}_pre.npy')
            np.save(output_path, concatenated_array)
            print(f"Concatenated  array saved to {output_path}")
                
def concat_post(df, filename,toxin, condition):
    if '.npy' in filename:
        expt = df.expt.unique()
        for exp in expt:
            arrays = []
            plot_df = df[df.expt == exp]
            for idx, row in df.iterrows():
                data_dir = Path(save_dir, row.trial_string)
                file_path = os.path.join(data_dir,filename)
                if os.path.isfile(file_path):
                    arrays.append(np.load(file_path))
            concatenated_array = np.concatenate(arrays, axis=None)
            print("Concatenation complete. The shape of the concatenated array is:", concatenated_array.shape)
            output_path = os.path.join(save_dir, 'concat_data', f'concatenated_{filename[:-4]}_{exp}.npy')
            np.save(output_path, concatenated_array)
            print(f"Concatenated  array saved to {output_path}")
    
    else:
        expt = df.expt.unique()
        for exp in expt:
            arrays = []
            plot_df = df[df.expt == exp]
            for idx, row in plot_df.iterrows():
                data_dir = Path(save_dir, row.trial_string)
                file_path = os.path.join(data_dir,f'{filename}_{exp}_{condition}.npy')
                if os.path.isfile(file_path):
                    arrays.append(np.load(file_path))
            print(len(arrays))
            if len(arrays) == 0:
                print(filename)
            
            else:
                concatenated_array = np.concatenate(arrays, axis=None)
                print("Concatenation complete. The shape of the concatenated array is:", concatenated_array.shape)
                save_path = Path(save_dir, 'concat_data',toxin)
                if not os.path.exists(save_path):
                    os.mkdir(save_path)
                output_path = os.path.join(save_path, f'concatenated_{filename}_{exp}_{condition}.npy')
                np.save(output_path, concatenated_array)
                print(f"Concatenated  array saved to {output_path}")
                
def concat_washout(df, filename, toxin, condition):
    if '.npy' in filename:
        expt = df.expt.unique()
        for exp in expt:
            arrays = []
            plot_df = df[df.expt == exp]
            for idx, row in df.iterrows():
                data_dir = Path(save_dir, row.trial_string)
                file_path = os.path.join(data_dir,filename)
                if os.path.isfile(file_path):
                    arrays.append(np.load(file_path))
            concatenated_array = np.concatenate(arrays, axis=None)
            print("Concatenation complete. The shape of the concatenated array is:", concatenated_array.shape)
            output_path = os.path.join(save_dir, 'concat_data', f'concatenated_{filename[:-4]}_{exp}.npy')
            np.save(output_path, concatenated_array)
            print(f"Concatenated  array saved to {output_path}")
    
    else:
        expt = df.expt.unique()
        for exp in expt:
            arrays = []
            plot_df = df[df.expt == exp]
            for idx, row in plot_df.iterrows():
                data_dir = Path(save_dir, row.trial_string)
                file_path = os.path.join(data_dir,f'{filename}_{exp}_{condition}.npy')
                if os.path.isfile(file_path):
                    arrays.append(np.load(file_path))
                else:
                    print(file_path)
            print(len(arrays))
            if len(arrays) == 0:
                print(exp)
            
            else:
                concatenated_array = np.concatenate(arrays, axis=None)
                print("Concatenation complete. The shape of the concatenated array is:", concatenated_array.shape)
                save_path = Path(save_dir, 'concat_data',toxin)
                if not os.path.exists(save_path):
                    os.mkdir(save_path)
                output_path = os.path.join(save_path, f'concatenated_{filename}_{exp}_{condition}.npy')
                np.save(output_path, concatenated_array)
                print(f"Concatenated  array saved to {output_path}")
                
def concat_g(df, filename, condition, toxin):
    expt = df.expt.unique()
    for exp in expt:
        arrays = []
        for idx, row in df.iterrows():
            data_dir = Path(save_dir, row.trial_string)
            file_path = os.path.join(data_dir,f'{condition}_{filename}.npy')
            if os.path.isfile(file_path):
                arrays.append(np.load(file_path))
        print(condition, len(arrays))
        if len(arrays)==0:
            print(condition, filename)
        
        else:
            concatenated_array = np.concatenate(arrays, axis=None)
            print("Concatenation complete. The shape of the concatenated array is:", concatenated_array.shape)
            save_path = Path(save_dir, 'concat_data',toxin)
            if not os.path.exists(save_path):
                os.mkdir(save_path)
            output_path = os.path.join(save_path,f'concatenated_{filename}_{exp}_{condition}.npy')
            np.save(output_path, concatenated_array)
            print(f"Concatenated  array saved to {output_path}")   

def concat_derivative(df, filename, condition, toxin):
    expt = df.expt.unique()
    for exp in expt:
        arrays = []
        for idx, row in df.iterrows():
            data_dir = Path(save_dir, row.trial_string)
            file_path = os.path.join(data_dir,f'{filename}_{exp}_{condition}_1.npy')
            if (os.path.isfile(file_path)):
                arrays.append(np.load(file_path))
        print(len(arrays))
        if len(arrays)==0:
            print(filename)
        
        else:
            concatenated_array = np.concatenate(arrays, axis=None)
            print("Concatenation complete. The shape of the concatenated array is:", concatenated_array.shape)
            save_path = Path(save_dir, 'concat_data',toxin)
            if not os.path.exists(save_path):
                os.mkdir(save_path)
            output_path = os.path.join(save_path, f'concatenated_{filename}_{condition}_1s.npy')
            np.save(output_path, concatenated_array)
            print(f"Concatenated  array saved to {output_path}")   
            
def concat_derivative_smoothed(df, filename, condition, toxin):
    expt = df.expt.unique()
    for exp in expt:
        arrays = []
        for idx, row in df.iterrows():
            data_dir = Path(save_dir, row.trial_string)
            file_path = os.path.join(data_dir,f'{filename}_{exp}_{condition}.npy')
            if (os.path.isfile(file_path)):
                arrays.append(np.load(file_path))
        print(len(arrays))
        if len(arrays)==0:
            print(filename)
        
        else:
            concatenated_array = np.concatenate(arrays, axis=None)
            print("Concatenation complete. The shape of the concatenated array is:", concatenated_array.shape)
            save_path = Path(save_dir, 'concat_data',toxin)
            if not os.path.exists(save_path):
                os.mkdir(save_path)
            output_path = os.path.join(save_path, f'concatenated_{filename}_{condition}.npy')
            np.save(output_path, concatenated_array)
            print(f"Concatenated  array saved to {output_path}")  

def concat_time_for_each_trial(df, filename):

    # List to store the arrays
    arrays = []
    sampling_rate = 50
    if 'windowed' in(filename):
        sampling_rate = 50
    time = 5
    print(sampling_rate*time)
    
    if '.npy' in filename:
        arrays = []
        for idx, row in df.iterrows():
            data_dir = Path(save_dir, row.trial_string)
            file_path = os.path.join(data_dir,filename)
            if os.path.isfile(file_path):
                arrays.append(np.load(file_path))
        concatenated_array = np.concatenate(arrays, axis=None)
        print("Concatenation complete. The shape of the concatenated array is:", concatenated_array.shape)
        output_path = os.path.join(save_dir, 'concat_data', f'concatenated_{filename[:-4]}.npy')
        np.save(output_path, concatenated_array)
        print(f"Concatenated  array saved to {output_path}")
    
    else:
        arrays = []
        expt = df.expt.unique()
        for exp in expt:
            plot_df = df[df.expt == exp]
            for idx, row in plot_df.iterrows():
                data_dir = Path(save_dir, row.trial_string)
                file_path = os.path.join(data_dir,f'{filename}_{exp}_pre.npy')
                if os.path.isfile(file_path):
                    arrays.append(np.load(file_path))
    
    if arrays:
        first = []
        #left = []
        for arr in arrays:
            first.append(arr[:time])
            #print(first)
            #left.append(arr[sampling_rate*time:])
        first =np.array(first).flatten()
        #left = np.concatenate(left)

        print("Concatenation complete. The shape of the concatenated array is:", first.shape)
    else:
        print("No files found.")
        

    # Optionally, save the concatenated array to a new .npy file
    output_path = os.path.join(save_dir, 'concat_data_50s', f'concatenated_{filename}_50s_first.npy')
    np.save(output_path, first)
    #np.save(os.path.join(data_dir, 'concat_data_50s', f'concatenated_{filename[:-4]}_50s_left.npy'), left)
    print(f"Concatenated  array saved to {output_path}")

if __name__ == '__main__':
    home = Path.home()
    save_dir = Path(home, 'firefly_link/468_patch_clamp/results_profiles')
    #save_dir = Path('/rds/general/user/ys5320/ephemeral/468_patch_clamp/results_profiles')

    df = pd.read_csv(Path(home,'firefly_link/468_patch_clamp/patch_468', 'patch_468.csv' ))
    df = df[df.use == 'y']
    toxins = ['Ca-free',
              #'4-AP_40uM','A01_50uM','Apamin_100nM','Ca-free','DMSO_0.1%','E4031_200uM','EGTA_1mM','IbTx_100nM','TEA_1mM','TEA_10mM','TRAM-34_1uM','TTX','ZD_1mM'
              ]
    for toxin in toxins:
        df = df[df.expt == toxin]
        if df.shape[0] == 0:
            print(toxin)
        #print(df)
        
        
        running_window_std = 1
        time_chunk = 10
        files_pre = [f'running_std_{running_window_std}s', f'times_Vcc_cc_windowed_{running_window_std}s', f'Vcc_cc_windowed_{running_window_std}s',
                'Vcc_cc_filtered', f'std_{time_chunk}min',
                ]
        #files_pre = [f'cv_{time_chunk}min',]
        print('pre')
        for file in files_pre:
            concat_post(df = df, filename = file, toxin = toxin,condition = 'pre')
        
        print('post')
        files_post = [f'running_std_{running_window_std}s', f'times_Vcc_cc_windowed_{running_window_std}s', f'Vcc_cc_windowed_{running_window_std}s',
                'Vcc_cc_filtered', f'std_{time_chunk}min',
                ]
        #files_post = [f'cv_{time_chunk}min',]
        
        for file in files_post:
            concat_post(df = df, filename = file, toxin = toxin, condition = 'post')
        
        files_washout = [f'running_std_{running_window_std}s', f'times_Vcc_cc_windowed_{running_window_std}s', f'Vcc_cc_windowed_{running_window_std}s',
                'Vcc_cc_filtered', f'std_{time_chunk}min',
                ]
        #files_washout = [f'cv_{time_chunk}min',]
        print('washout')
        for file in files_washout:
            concat_washout(df = df, filename = file, toxin = toxin, condition = 'washout')
        
        files = ['g_spec_in_S_F']
        conditions = ['pre_depo', 'pre_hypo', 'post_depo','post_hypo','washout_depo','washout_hypo']
        for file in files:
            for condition in conditions:
                concat_g(df = df, filename = file, condition = condition, toxin = toxin)
        
        files = ['derivative',]
        conditions = ['pre','post','washout']
        for file in files:
            for condition in conditions:
                concat_derivative(df = df, filename = file, condition = condition, toxin = toxin)
        
        files = ['derivative_smoothed',]
        conditions = ['pre','post','washout']
        for file in files:
            for condition in conditions:
                concat_derivative_smoothed(df = df, filename = file, condition = condition, toxin = toxin)
        
    
    