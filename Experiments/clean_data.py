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

import argparse


'''
This script is used to clean full dataset the dataset using a structured cleaning methodology. This involves
the following steps:

1. Load in the demographic and physiology data.
2. Check for incorrect timestamping and correct if possible.
3. Check for duplicated files and remove all duplicates.
4. Check for files with more than 1 day worth of continuous data missing and remove these.
5. Check for data artifacts and remove them
6. Write a function to check for more than 1/2 the data missing in initial data after admission (based on the first X hours).
7. Fit imputation models on remaining data.
8. Impute missing data.

'''

###### Step 1 - Load the data #######

#### Process the demographic data
data_path_demographics = find_path_demogrphics()
data_path = find_path_data()
data_path_pysiology = find_path_physiology()
data_path_processed = find_path_processed()

physiology_limits = pd.read_csv(path.join(data_path, '.csv'))

demographic_data = load_demographic_data(filepath=data_path_demographics,
                                         filename='Demographic.xlsx').reset_index(drop=True)

columns = ['ICPm', 'SaO2', 'RR', 'HRT', 'BPs', 'BPd', 'BPm', 'T1', 'T2', 'ETCO2', 'CPP']

print(f'The starting number of patients={demographic_data.shape[0]}')

#### Load the  physiology data
data_physiology = load_selection_data(demographic_data, filepath=data_path_pysiology)

patient_ids = list(demographic_data['NUMBER'].unique())

###### Step 2 - Check for missing time points in the dataset #######

data_physiology, n_corrected = check_timestamps(data_physiology, patient_ids)

print(f'Step 2 - Files with incorrect timestamps ------- {n_corrected}')

###### Step 3 - Check for dupliacte files in the dataset #######

patient_ids_duplicated = check_for_duplicates(data_physiology, patient_ids)

for patient_id_pair in patient_ids_duplicated:
    if patient_id_pair[0] in patient_ids:
        patient_ids.remove(patient_id_pair[0])
    if patient_id_pair[1] in patient_ids:
        patient_ids.remove(patient_id_pair[1])

print(f'Step 3 - Removal of duplicated files ------- {len(patient_ids_duplicated)} removed')

###### Step 4 - Remove any files in the dataset which have a gap of more than 1 day  #######

patient_ids_removed = check_for_breaks(data_physiology, patient_ids)

for patient_id in patient_ids_removed:
    if patient_id in patient_ids:
        patient_ids.remove(patient_id)

print(f'Step 4 - Removal of files ------- {len(patient_ids_removed)} removed')

###### Step 5 - Remove any files in the dataset which have a gap of more than 1 day  #######

patient_ids_removed = check_for_breaks_segment(data_physiology, patient_ids, segment_size=24, max_missing=12)

for patient_id in patient_ids_removed:
    if patient_id in patient_ids:
        patient_ids.remove(patient_id)

print(f'Step 5 - Removal of files ------- {len(patient_ids_removed)} removed')

###### Step 6 - Remove outliers  #######

data_physiology = remove_outliers(data_physiology, columns)

print(f'Step 6 - Removed Outliers')

###### Step 7 - Add in any missing data with Na values  #######

data_physiology = add_missing_timestamps(data_physiology, patient_ids)

print(f'Step 7 - Added in missing timestamps')

###### Step 8 - Impute where there is no data  #######

data_physiology = impute_missing_timestamps(data_physiology, patient_ids, method='ffill')
# print(data_physiology[data_physiology['Missing']==True])

print(f'Step 8 - Saved data')

save_physiology(data_physiology)

