import sys
sys.path.insert(1, '')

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
data_path = find_path_data()
data_path_pysiology = find_path_physiology()
data_path_processed = find_path_processed()

print(data_path_pysiology)
print(data_path_processed)

physiology_limits = pd.read_csv(path.join(data_path, 'physiology_limits.csv'))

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

# #### Calculate the Time Until Discharge
# data_physiology = calculate_time_until_discharge_all(data_physiology, rounding=True)

############## 2. Aggregate data into panel and graph dataset ##################

aggregation_columns = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']
static_columns = ['Time Stamp', 'NUMBER', 'SECONDS', 'MINUTES', 'HOURS', 'DAYS', 'TUD_s', 'TUD_m', 'TUD_h', 'TUD_d']
# chunk_size = 24
time_column = 'HOURS'

demographic_cols = ['NUMBER', 'AGEYR', 'SEX_Female', 'SEX_Male', 'EYE_1.0',
       'EYE_2.0', 'EYE_3.0', 'EYE_4.0', 'VERBAL_1.0', 'VERBAL_2.0',
       'VERBAL_3.0', 'VERBAL_4.0', 'VERBAL_5.0', 'VERBAL_6.0', 'MOTOR_1.0',
       'MOTOR_2.0', 'MOTOR_3.0', 'MOTOR_4.0', 'MOTOR_5.0', 'MOTOR_6.0',
       'GCS_3.0', 'GCS_4.0', 'GCS_5.0', 'GCS_6.0', 'GCS_7.0', 'GCS_8.0',
       'GCS_9.0', 'GCS_10.0', 'GCS_11.0', 'GCS_12.0', 'GCS_13.0', 'GCS_14.0',
       'GCS_15.0', 'PUPIL_REACT_Both equal and reacting',
       'PUPIL_REACT_Neither reacting', 'PUPIL_REACT_One reacting',
       'PUPIL_REACT_Unequal and reacting',
       'PUPIL_REACT_both equal and reacting',
       'PUPIL_REACT_local factors affecting assessment', 'AGECAT_0-4 years',
       'AGECAT_5-12 years', 'AGECAT_>=14 years']
