import os
import pandas as pd
from Dataset import Dataset
import numpy as np
import time
from helper_functions import find_path_demogrphics, find_path_physiology, find_path_processed, file_save
from helper_functions import calculate_LOS_all, assign_center, assign_age_category, clean_physiology
from helper_functions import calculate_physiological_stats, graph_all_patient, demographic_onehot, calculate_time_until_discharge_all
import sys
from DataLoader import load_demographic_data, load_selection_data


############################# Load and prepare the demographic data #####################################
data_path_demographics = find_path_demogrphics()
data_path_physiology = find_path_physiology()
data_path_processed = find_path_processed()

demographic_data = load_demographic_data(filepath=data_path_demographics,
                                         filename='Demographic.xlsx').reset_index(drop=True)

demographic_data = calculate_LOS_all(demographic_data, data_path_physiology, unit='d')
demographic_data = assign_center(demographic_data)
demographic_data = assign_age_category(demographic_data)

# Exclude patients with abnormally long length of stays
demographic_data_filt = demographic_data[demographic_data['LOS'] <= 50]

# Onehot encode Demographic data
onehot_cols = ['SEX', 'EYE', 'VERBAL', 'MOTOR', 'GCS', 'PUPIL_REACT', 'AGECAT']
demographic_data_onehot = demographic_onehot(demographic_data_filt, onehot_columns=onehot_cols)

########################### Load and prepare the physiology data #########################################
data_physiology = load_selection_data(demographic_data_filt, filepath=data_path_physiology)

# Impute missing data using forward fill methodology
data_physiology = clean_physiology(data_physiology, imputation_method='ffill')

########################### Create the final data set ###################################################

# target_columns = ['HRT', 'RR', 'BPs', 'BPd', 'BPm', 'SaO2', 'ETCO2', 'ICPm', 'CPP', 'T1', 'T2']

final_data = calculate_time_until_discharge_all(data_physiology, unit='h')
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

final_data = pd.merge(final_data, demographic_data_onehot[demographic_cols])

final_data.to_csv(os.path.join(data_path_processed, 'full_panel_data.csv'), index=False)



