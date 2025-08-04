import os
import pandas as pd
from Dataset import Dataset
import numpy as np
import time
from helper_functions import *
import sys
from DataLoader import load_demographic_data, load_selection_data

'''
1. Assign alarms to minute by minute data
2. Aggregate data into panel and graph data. The panel data should have the associated graph_id at each point
3. Create an alarm dataset based on condition of number/period of alarms in each aggregate
'''

#### Process the demographic data
data_path_demographics = find_path_demogrphics()
data_path_pysiology = find_path_physiology()
data_path_processed = find_path_processed()

demographic_data = load_demographic_data(filepath=data_path_demographics,
                                         filename='Demographic.xlsx').reset_index(drop=True)

demographic_data = calculate_LOS_all(demographic_data, data_path_pysiology, unit='d')
demographic_data = assign_center(demographic_data)
demographic_data = assign_age_category(demographic_data)

onehot_cols = ['SEX', 'EYE', 'VERBAL', 'MOTOR', 'GCS', 'PUPIL_REACT', 'AGECAT']

demographic_data_onehot = demographic_data.copy()

demographic_data_onehot = pd.get_dummies(demographic_data_onehot, columns=onehot_cols)

#### Load the  physiology data
data_physiology = load_selection_data(demographic_data, filepath=data_path_pysiology)

############## 1. Assign the alarms to the minute by minute physiology data ##################

#### Impute missing data using forward fill methodology
data_physiology = clean_physiology(data_physiology, imputation_method='ffill')

#### Assign alarms to data

# data_physiology = apply_all_alarms(data_physiology, alarm_dict)

#### Calculate the Time Until Discharge
data_physiology = calculate_time_until_discharge_all(data_physiology, rounding=True)


############## 2. Aggregate data into panel and graph dataset ##################

aggregation_columns = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']
static_columns = ['Time Stamp', 'NUMBER', 'SECONDS', 'MINUTES', 'HOURS', 'DAYS', 'TUD_s', 'TUD_m', 'TUD_h', 'TUD_d']
chunk_size = 1
time_column = 'HOURS'

process_data_all(data_physiology=data_physiology,
                 data_demographic=demographic_data,
                 data_demographic_onehot=demographic_data_onehot,
                 aggregate_columns=aggregation_columns,
                 time_column='HOURS',
                 aggregation_type='mean',
                 time_chunk_size=2)


# final_data.to_csv(os.path.join(data_path_processed, 'full_panel_data.csv'), index=False)