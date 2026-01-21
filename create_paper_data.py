'''
Author: Yilin Sun
Date: 2024-06-25 13:03:46
LastEditTime: 2024-11-25 13:58:20
LastEditors: Please set LastEditors
Description: 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
FilePath: \patch_231\create_paper_data.py
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import neo
from pathlib import Path
import os
import re
import sys

home = Path.home()
if "ys5320" in str(home):
    HPC = True
    top_dir = Path(Path.home(), "firefly_link/468_patch_clamp")
    df_str = "_HPC"
    HPC_num = (
        int(sys.argv[1]) - 1
    )  # allows running on HPC with data parallelism with Yilin
    df = Path(top_dir, 'patch_468','patch_468.csv')
    #df = Path(top_dir, 'patch_468','phase_plot_468.csv')

    save_dir = Path(top_dir, 'results_profiles')

HPC = True
if HPC:
    
    toxin = '4-AP_5mM'
    '''
    print('Loading cc data.')
    
    from functions import get_cc_chunk
    get_cc_chunk(df_file = df,save_dir = save_dir,toxin = toxin, chunk_time = 10, HPC_num = HPC_num)
    
    from functions import load_cc_data
    load_cc_data(df_file = df,save_dir = save_dir,toxin = toxin, HPC_num = HPC_num, running_window_std = 1)
    
    print('Loading vc data.')
    from functions import load_vc_data
    load_vc_data(df_file = df,save_dir = save_dir,toxin = toxin, HPC_num = HPC_num)
    
    print('plotting individual V_cc')
    from plot_functions import plot_cc_data
    fig_dir = Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure/ts_figure',toxin)
    plot_cc_data(df_file = df, save_dir = fig_dir, toxin = toxin,HPC_num = HPC_num)
    
    print('finding derivative')
    from functions import find_derivative
    find_derivative(df_file = df, save_dir = save_dir, top_percent = 0.1, HPC_num = HPC_num)
    
    print('ploting fluctuations and phase plots')
    from plot_functions import plot_fluctuations
    fig_dir = Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure/phase_figure')
    plot_fluctuations(df_file = df, save_dir = save_dir, fig_dir = fig_dir, HPC_num = HPC_num )
    
    
    print('finding rmse')
    from functions import find_vrest_rmse
    find_vrest_rmse(df_file = df, save_dir = save_dir, HPC_num = HPC_num)
    
    print('finding std')
    from functions import find_vrest_std
    find_vrest_std(df_file = df, save_dir = save_dir, HPC_num = HPC_num)
    '''
    print('plotting individual V_cc with 100Hz cutoff filter')
    from plot_functions import plot_highpass_filtered_trials
    fig_dir = Path(home, 'firefly_link/468_patch_clamp/results_profiles/figure/ts_figure',toxin)
    plot_highpass_filtered_trials(df_file = df, save_dir = fig_dir, toxin = toxin,HPC_num = HPC_num)
    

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
    

    