import pandas as pd
import random
import os.path as path
from DataLoader import *
from GaussianProcessRegressorGPU import RbfModule, VariationalModule
from sklearn.linear_model import BayesianRidge
from IterativeImputer import IterativeImputerClass
from imputation_helper_functions import *
from helper_functions import *
import torch
import gpytorch
# from skorch.probabilistic import GPRegressor
import pickle
import dill
import ast
from tqdm import tqdm

seed = 10

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

data_path_physiology = ''
data_path_demographics = ''
results_path = ''

files = {'Baseline - Global':'imputation_baseline_all_final.csv',
         'Baseline - Individual':'imputation_baseline_individual_final.csv',
         'KNN - Global':'imputation_KNN_all_final.csv',
         'KNN - Individual':'imputation_KNN_individual_final.csv',
         # 'Bayesian - Global':'imputation_iterative_BayesianRidge_withlags_all_final.csv',
         'BayesianRidge':'imputation_iterative_BayesianRidge_individual_final.csv',
         'XGboost - Global': 'imputation_iterative_XGBoost_all_final.csv',
         'XGboost - Individual': 'imputation_iterative_XGBoost_individual_final.csv'
        }

results = []
for imputation_type in files.keys():
    result = pd.read_csv(path.join(results_path, files[imputation_type]), index_col=False)
    if imputation_type != 'Baseline - Global' and imputation_type != 'Baseline - Individual':
        result['method'] = imputation_type
    # result['Imputation Type'] = imputation_type
    if 'Unnamed: 0' in result.columns:
        result = result.drop(['Unnamed: 0'],axis=1)
    results.append(result)

results = pd.concat(results, axis=0).reset_index(drop=True)

individual_models = False

target_columns = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']

demographic_data = load_demographic_data(filepath=data_path_demographics,
                                            filename='Demographic.xlsx').reset_index(drop=True)


data = load_selection_data(demographic_data, filepath=data_path_physiology)

alpha_1 = 0.001
alpha_2 = 10
lambda_1 = 100
lambda_2 = 1e-5

parameters = {'alpha_1': alpha_1,
              'alpha_2': alpha_2,
              'lambda_1': lambda_1,
              'lambda_2': lambda_2}

estimator = BayesianRidge(**parameters)

patient_ids = list(data['NUMBER'].unique())

cut_off_length = 2 #hours
cutt_off_n = cut_off_length * 60
n_measurements_min = 4
limit_timeseries_length = True
timeseries_length = 48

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
for patient_id in tqdm(patient_ids, desc="Add initial indicator columns"):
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

    if len(idxs)> 0:
        data_list.append(data_patient)

data = pd.concat(data_list, axis=0).reset_index(drop=True)
# print(data.shape)

full_data = []

for patient_id in tqdm(data['NUMBER'].unique(), desc="Apply initial imputation for large blocks"):
    data_patient = data[data['NUMBER'] == patient_id]
    data_patient = data_patient[data_patient['use_for_impute']==1]
    # Determine the number of rows that need to have valid measurements for the measurement column to be included
    # Iterate for each measurement column
    for column in target_columns:
        # if all measurements are nan then fill with the global median or -111
        if data_patient[column].isnull().all():
            # data_patient.loc[:, column] = data_patient[column].fillna(np.nanmedian(data[column]))
            data_patient.loc[:, column] = data_patient[column].fillna(-111)
        nan_chunks = find_nan_chunks(data=data_patient, column=column, n_cutt_off=cutt_off_n)
        for nan_chunk in nan_chunks:
            data_patient.loc[nan_chunk[0]:nan_chunk[0] + nan_chunk[1], column] = np.nanmean(data_patient.loc[:, column])

    full_data.append(data_patient)

patient_data = pd.concat(full_data, axis=0)
# print(patient_data.shape)

# print(data.index)
# print(patient_data.index)

# patient_data.to_csv()


include_lags = False
n_lags = 2
include_covariates = True

missing_amounts = patient_data[target_columns].isna().sum()/(patient_data[target_columns].shape[0])
# print(f'% nan to be imputed: {(patient_data[target_columns].isna().sum()/(patient_data[target_columns].shape[0]))*100}')

if include_lags:
    patient_data = process_lags(patient_data, n_lags=n_lags, target_columns=target_columns)

# Add age and sex to the covariates:

patient_data_list = []
for patient_id in tqdm(patient_data['NUMBER'].unique(),desc="Add additional covariates"):
    patient_data_temp = patient_data[patient_data['NUMBER'] == patient_id].copy()
    patient_age = demographic_data[demographic_data['NUMBER'] == patient_id]['AGEYR'].iloc[0]
    patient_sex = demographic_data[demographic_data['NUMBER'] == patient_id]['SEX'].iloc[0]
    if patient_sex == 'Male':
        patient_sex = 0
    else:
        patient_sex = 1
    # print(patient_age)
    # print(patient_sex)
    patient_data_temp.loc[patient_data_temp.index, 'AGEYR'] = patient_age
    patient_data_temp.loc[patient_data_temp.index, 'SEX'] = patient_sex
    patient_data_list.append(patient_data_temp)

patient_data = pd.concat(patient_data_list, axis=0)
# print(patient_data.shape)

covariate_columns = ['AGEYR', 'SEX']
static_columns = []

for column in list(patient_data.columns):
    if column not in target_columns and column.split('_')[0] in target_columns:
        covariate_columns.append(column)
    elif column not in target_columns and column.split('_')[0] not in target_columns:
        static_columns.append(column)

# print(covariate_columns)
if include_covariates:
    data_covariates = patient_data[covariate_columns]
else:
    data_covariates = None

missing_amounts = patient_data.isna().sum()/patient_data.shape[0]
model_parameters = {}
model_types = {}
for target_column in tqdm(target_columns, desc="Collecting the best model parameters for each measurement"):
    frac = take_closest(myList=[0.05, 0.10, 0.20, 0.40], myNumber=missing_amounts[target_column])
    results_frac = results[results['missing'] == frac]
    results_frac = results_frac.sort_values(target_column, ascending=True)
    model_parameters[target_column] = ast.literal_eval(results_frac['parameters'].iloc[0])
    model_types[target_column] = results_frac['method'].iloc[0]


path_imputed = ''

imputed_data = []
# print(list(patient_data['NUMBER'].unique()))
patient_ids = list(patient_data['NUMBER'].unique())

for patient_id in tqdm(patient_ids, desc="Carrying out imputation"):
    if limit_timeseries_length:
        patient_data_current_full = patient_data[patient_data['NUMBER'] == patient_id].copy()
        data_current_full = data[data['NUMBER']==patient_id].copy()
        # print(patient_data_current_full.shape, data_current_full.shape)
        # patient_data_current = patient_data[patient_data['NUMBER'] == patient_id]
        patient_data_current = patient_data[(patient_data['NUMBER']==patient_id) & (patient_data['HOURS']<=timeseries_length)]
        # print(patient_data_current)
        # print('patient data current:', patient_data_current.index)
    else:
        patient_data_current = patient_data[patient_data['NUMBER'] == patient_id]
        data_current_full = data[data['NUMBER'] == patient_id].copy()

    ImputerObj = ImputerTemporal(model_parameters=model_parameters, model_types=model_types)
    # print(patient_data_current[target_columns].shape)
    # print(patient_data_current_full.index)
    imputed_data_patient = ImputerObj.fit_transform(X_train=patient_data_current[target_columns],
                                                    X_train_cov=patient_data_current[covariate_columns],
                                                    overwrite=False,
                                                    seed=seed)


    imputed_data_patient = pd.concat([imputed_data_patient, patient_data_current[static_columns]], axis=1)

    data_current_full.loc[imputed_data_patient.index, :] = imputed_data_patient
    for column in target_columns:
        data_current_full.loc[data_current_full[
            data_current_full[f'missing_{column}_missing_all'] == 1].index, column] = np.nan
        data_current_full.loc[data_current_full[
            data_current_full[f'missing_{column}_missing_chunk'] == 1].index, column] = np.nan
        # print(column, data_current_full[data_current_full[f'missing_{column}_startup'] == 1].index)
        data_current_full.loc[data_current_full[data_current_full[f'missing_{column}_startup'] == 1].index, column] = np.nan
        data_current_full.loc[data_current_full[
            data_current_full[f'missing_{column}_shutdown'] == 1].index, column] = np.nan
    data_current_full.to_csv(path.join(path_imputed, patient_id + '.csv'), index=False)

# print(imputed_data.shape)




