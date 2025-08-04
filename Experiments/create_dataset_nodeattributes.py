import os
import pandas as pd
from Dataset import Dataset
import numpy as np
import time
from helper_functions import find_path_demogrphics, find_path_physiology, find_path_processed, file_save
from helper_functions import calculate_LOS_all, assign_center, assign_age_category
from helper_functions import calculate_physiological_stats, graph_all_patient
import sys
from DataLoader import load_demographic_data, load_selection_data


data_path_demographics = find_path_demogrphics()
data_path_pysiology = find_path_physiology()
data_path_processed = find_path_processed()

demographic_data = load_demographic_data(filepath=data_path_demographics,
                                         filename='Demographic.xlsx').reset_index(drop=True)

demographic_data = calculate_LOS_all(demographic_data, data_path_pysiology, unit='d')
demographic_data = assign_center(demographic_data)
demographic_data = assign_age_category(demographic_data)

# Load the physiology data for all patients excluding those with abnormally long length of stays
demographic_data_filt = demographic_data[demographic_data['LOS'] <= 50]
data_physiology = load_selection_data(demographic_data_filt, filepath=data_path_pysiology)

# Impute missing data using forward fill methodology

data_physiology_cleaned = []

for patient in data_physiology['NUMBER'].unique():
    data_patient = data_physiology[data_physiology['NUMBER'] == patient]
    for column in data_patient.columns:
        initial_index = data_patient[column].first_valid_index()
        final_index = data_patient[column].last_valid_index()
        data_patient.loc[initial_index:final_index, column] = data_patient.loc[initial_index:final_index,
                                                              column].fillna(method='ffill')
    data_physiology_cleaned.append(data_patient)

data_physiology = pd.concat(data_physiology_cleaned, axis=0).reset_index(drop=True)

all_patient_graphs = Dataset()

target_columns = ['HRT', 'RR', 'BPs', 'BPd', 'BPm', 'SaO2', 'ETCO2', 'ICPm', 'CPP', 'T1', 'T2']

time_column = 'HOURS'
chunk_size = 1

patient_ids = list(data_physiology['NUMBER'].unique())
# patient_ids = patient_ids[:10]
times = []
time_rem = 10

onehot_cols = ['SEX', 'EYE', 'VERBAL', 'MOTOR', 'GCS', 'PUPIL_REACT', 'AGECAT']

demographic_data_onehot = demographic_data_filt.copy()

demographic_data_onehot = pd.get_dummies(demographic_data_onehot, columns=onehot_cols)

z_scores_all = {}


for k, patient_id in enumerate(patient_ids):
    time_start = time.time()
    print(f'Processing {patient_id}, file {k + 1} of {len(patient_ids)}, approx. time remaining = {time_rem:.1f}s')
    agecode = demographic_data_filt[demographic_data_filt['NUMBER'] == patient_id]['AGECODE'].values[0]
    demographic_data_patient = demographic_data_filt[demographic_data_filt['AGECODE'] == agecode]
    data_statistics = calculate_physiological_stats(demographic_data=demographic_data_patient,
                                                    physiological_data=data_physiology,
                                                    target_columns=target_columns)

    time_start_proc = time.time()
    graphs, graph_ids, y_list, z_scores = graph_all_patient(data=data_physiology,
                                                  data_statistics=data_statistics,
                                                  demographic_data=demographic_data_onehot,
                                                  patient_id=patient_id,
                                                  target_columns=target_columns,
                                                  time_column=time_column,
                                                  chunk_size=chunk_size)

    z_scores_all[patient_id] = z_scores

    time_end_proc = time.time()
    time_proc = time_end_proc - time_start_proc

    time_start_graph = time.time()
    for i in range(len(graphs)):
        all_patient_graphs.add_graph(graphs[i], graph_ids[i], y_list[i])
    time_end_graph = time.time()
    time_graph = time_end_graph - time_start_graph
    time_end = time.time()
    total_time = time_end - time_start
    times.append(time_end - time_start)
    print(f'Time processing = {time_proc:.1f}s, time graph = {time_graph:.1f}s, time total = {total_time:.1f}s')
    time_rem = np.median(times) * (len(patient_ids) - (k + 1))

file_save(data=all_patient_graphs, filename='graphs_demographics_included_1hr.pkl', file_path=data_path_processed)
file_save(data=z_scores_all, filename='z_scores_all_1hr.pkl', file_path=data_path_processed)
