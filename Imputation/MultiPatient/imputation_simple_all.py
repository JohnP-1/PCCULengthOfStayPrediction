import pandas as pd
import random
import os.path as path
from DataLoader import *
from imputation_helper_functions import prepare_data_full, add2results, simple_imputer_experiment
from sklearn.metrics import mean_squared_error
from helper_functions import *

seed = 10

random.seed(seed)
np.random.seed(seed)

data_path_physiology = ''
data_path_demographics = ''

data_removal_fracs = [0.05, 0.1, 0.2, 0.4]

individual_models = True

target_columns = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']

demographic_data = load_demographic_data(filepath=data_path_demographics,
                                            filename='Demographic.xlsx').reset_index(drop=True)

# print(list(demographic_data.columns))

data = load_selection_data(demographic_data, filepath=data_path_physiology)


patient_ids = list(data['NUMBER'].unique())
# patient_ids = patient_ids[0:2]

include_lags = True
n_lags = 2
include_covariates = True
cut_off_length = 2 #hours
cutt_off_n = cut_off_length * 60
n_measurements_min = 4

# Create indicator columns
data['n_valid_measurements'] = 0
data['use_for_impute'] = 0
for column in target_columns:
    data[f'missing_{column}_startup'] = 0
    data[f'missing_{column}_shutdown'] = 0
    data[f'missing_{column}_missing'] = 0
    data[f'missing_{column}_missing_all'] = 0
    data[f'missing_{column}_missing_chunk'] = 0
    data[f'missing_{column}_imputed'] = 0

# Detect startup, shutdown, all_missing, missing_chunk
data_list = []
for patient_id in patient_ids:
    data_patient = data[data['NUMBER'] == patient_id]
    data_patient.loc[:, 'Time Stamp'] = pd.to_datetime(data_patient['Time Stamp'])
    data_patient = data_patient.sort_values('Time Stamp').reset_index(drop=True)
    data_patient.loc[:, 'n_valid_measurements'] = len(target_columns) - data_patient[target_columns].isnull().sum(
        axis=1)
    for column in target_columns:
        data_patient.loc[data_patient[data_patient[column].isna()].index, f'missing_{column}_missing'] = 1
        if data_patient[column].isnull().all():
            data_patient.loc[:, f'missing_{column}_missing_all'] = 1
        else:
            start_index = data_patient[column].first_valid_index()
            end_index = data_patient[column].last_valid_index()
            if start_index > 0:
                data_patient.loc[0:start_index-1, f'missing_{column}_startup'] = 1
            if end_index < data_patient.shape[0]:
                data_patient.loc[end_index+1:, f'missing_{column}_shutdown'] = 1
            nan_chunks = find_nan_chunks(data=data_patient, column=column, n_cutt_off=cutt_off_n)
            for nan_chunk in nan_chunks:
                data_patient.loc[nan_chunk[0]:nan_chunk[0]+nan_chunk[1], f'missing_{column}_missing_chunk'] = 1

    idxs = data_patient[(data_patient['n_valid_measurements']>=n_measurements_min)].index
    data_patient.loc[idxs, 'use_for_impute'] = 1

    data_list.append(data_patient)

data = pd.concat(data_list, axis=0).reset_index(drop=True)

patient_data, patient_data_groundtruth = prepare_data_full(data_physiology=data,
                                                           demographic_data=demographic_data,
                                                           target_columns=target_columns,
                                                           data_removal_fracs=data_removal_fracs,
                                                           cut_off_length=cut_off_length,
                                                           include_lags=True,
                                                           individual_models=individual_models,
                                                           n_lags=n_lags,
                                                           seed=10)

# for column in list(patient_data.columns):
#     if column not in target_columns and column.split('_')[0] in target_columns:
#         covariate_columns.append(column)
#     elif column not in target_columns and column.split('_')[0] not in target_columns:
#         static_columns.append(column)

covariate_columns = ['AGEYR', 'SEX']
static_columns = []

for column in patient_data[list(patient_data.keys())[0]]['train'].columns:
    if column not in target_columns and column.split('_')[0] in target_columns:
        covariate_columns.append(column)
    elif column not in target_columns and column.split('_')[0] not in target_columns:
        static_columns.append(column)

results = pd.DataFrame()
new_results = []

for frac in data_removal_fracs:
    new_results.append(simple_imputer_experiment(data_dict=patient_data[frac],
                                                 data_dict_ground_truth=patient_data_groundtruth,
                                                 data_columns=target_columns,
                                                 strategy='mean',
                                                 frac=frac,
                                                 individual_models=individual_models))

    new_results.append(simple_imputer_experiment(data_dict=patient_data[frac],
                                                 data_dict_ground_truth=patient_data_groundtruth,
                                                 data_columns=target_columns,
                                                 strategy='median',
                                                 frac=frac,
                                                 individual_models=individual_models))

    new_results.append(simple_imputer_experiment(data_dict=patient_data[frac],
                                                 data_dict_ground_truth=patient_data_groundtruth,
                                                 data_columns=target_columns,
                                                 strategy='most_frequent',
                                                 frac=frac,
                                                 individual_models=individual_models))

    new_results.append(simple_imputer_experiment(data_dict=patient_data[frac],
                                                 data_dict_ground_truth=patient_data_groundtruth,
                                                 data_columns=target_columns,
                                                 strategy='ffill',
                                                 frac=frac,
                                                 individual_models=individual_models))

    new_results.append(simple_imputer_experiment(data_dict=patient_data[frac],
                                                 data_dict_ground_truth=patient_data_groundtruth,
                                                 data_columns=target_columns,
                                                 strategy='bfill',
                                                 frac=frac,
                                                 individual_models=individual_models))

results = add2results(results, new_results)

if individual_models:
    results.to_csv(path.join('', 'imputation_baseline_individual_final.csv'))
else:
    results.to_csv(path.join('',
                             'imputation_baseline_all_final.csv'))
