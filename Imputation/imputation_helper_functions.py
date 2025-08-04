import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import random
import copy

sys.path.insert(0, '')
from DataLoader import *
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from IterativeImputer import IterativeImputerClass, IterativeImputerTimeSeriesClass
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import BayesianRidge, RANSACRegressor, Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from xgboost import XGBRegressor

from skorch.probabilistic import ExactGPRegressor, GPRegressor
import torch
from darts.models import *


def prepare_data(data_path_physiology,
                 data_path_demographics,
                 data_removal_fracs,
                 cut_off_frac=0.5,
                 seed=10):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


    demographic_data = load_demographic_data(filepath=data_path_demographics,
                                             filename='Demographic.xlsx').reset_index(drop=True)

    data = load_selection_data(demographic_data, filepath=data_path_physiology)
    target_columns = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']

    data_na_removed = []
    patient_data_columns = {}

    # Find out which set of measurements are present for each patient
    for patient_id in data['NUMBER'].unique():
        measurements_include = []
        # Filter the data to that of the specific patient
        data_temp = data[data['NUMBER'] == patient_id]
        # Determine the number of rows that need to have valid measurements for the measurement column to be included
        cut_off_n = int(np.round(cut_off_frac * data_temp.shape[0]))
        # Iterate for each measurement column
        for column in target_columns:
            # Create a series of the non-null measurements for the specific measurement column
            n_not_null = data_temp[column].dropna().shape[0]
            # If the number of valid measurements is greater than equal to the number of measurement for cutoff
            # then include the measurement column, else exclude it.
            if n_not_null >= cut_off_n:
                measurements_include.append(column)
            # If a column contains no measurements then fill with zeros - This feels like a mistake so may exclude it.
            if data_temp[column].isnull().all():
                data_temp[column] = 0

        # Keep track of all the valid columns for all the patients
        patient_data_columns[patient_id] = measurements_include
        # Create a dataframe containing only the data with valid measurements
        data_na_removed.append(data_temp.dropna(subset=measurements_include, axis=0))

    data = pd.concat(data_na_removed, axis=0).reset_index(drop=True)

    patient_data = {}

    for patient_id in data['NUMBER'].unique():
        patient_data[patient_id] = split_data(data[data['NUMBER'] == patient_id], train_split=0.8, validation_split=0.2,
                                              test_split=0, shuffle=True, seed=seed)
        # print(patient_id, patient_data[patient_id]['train'].shape, patient_data[patient_id]['validation'].shape)

    patient_data_groundtruth = patient_data

    patient_data_dict = {}

    for frac in data_removal_fracs:
        patient_data_dict[frac] = copy.deepcopy(patient_data)

        for patient_id in patient_data_dict[frac].keys():
            for data_set in patient_data_dict[frac][patient_id].keys():
                patient_data_dict[frac][patient_id][data_set] = remove_data(
                    patient_data_dict[frac][patient_id][data_set],
                    target_columns,
                    frac=frac)

    return patient_data_dict, patient_data_groundtruth, patient_data_columns


def prepare_data_full(data_physiology,
                      demographic_data,
                      target_columns,
                      data_removal_fracs,
                      cut_off_length=2,
                      include_lags=False,
                      individual_models=False,
                      removal='single',
                      n_lags=5,
                      seed=10):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # demographic_data = load_demographic_data(filepath=data_path_demographics,
    #                                          filename='Demographic.xlsx').reset_index(drop=True)
    #
    # data = load_selection_data(demographic_data, filepath=data_path_physiology)

    data_na_removed = []

    cutt_off_n = cut_off_length * 60 # converts the cut_off_length in hours to samples take in minutes

    # Impute missing blocks of data which are longer than two hours with the median,
    # if there is no data then impute with the population median.
    for patient_id in data_physiology['NUMBER'].unique():
        # Filter the data to that of the specific patient
        data_patient = data_physiology[data_physiology['NUMBER'] == patient_id].reset_index(drop=True)
        # Determine the number of rows that need to have valid measurements for the measurement column to be included
        # Iterate for each measurement column
        for column in target_columns:
            i = data_patient[column].isnull()
            if data_patient[column][~i].shape[0] == 0:
                data_patient[column] = np.nanmedian(data_physiology[column])
            else:
                m = ~(data_patient[column].groupby(i.ne(i.shift()).cumsum().values).transform('size').le(cutt_off_n) & i)
                m_nan = [(m == True) & (data_patient[column].isnull() == True)]
                data_patient.loc[data_patient[column][m_nan[0]].index, column] = np.nanmedian(data_patient[column])

        data_na_removed.append(data_patient.dropna(axis=0))

    data = pd.concat(data_na_removed, axis=0).reset_index(drop=True)

    if include_lags:
        data = process_lags(data, n_lags=n_lags, target_columns=target_columns)
        # print(data_dict[frac][dataset])

    patient_data_list = []
    for patient_id in data['NUMBER'].unique():
        patient_data_temp = data[data['NUMBER'] == patient_id].copy()
        patient_age = demographic_data[demographic_data['NUMBER'] == patient_id]['AGEYR'].iloc[0]
        patient_sex = demographic_data[demographic_data['NUMBER'] == patient_id]['SEX'].iloc[0]
        if patient_sex == 'Male':
            patient_sex = 0
        else:
            patient_sex = 1
        patient_data_temp.loc[patient_data_temp.index, 'AGEYR'] = patient_age
        patient_data_temp.loc[patient_data_temp.index, 'SEX'] = patient_sex
        patient_data_list.append(patient_data_temp)

    data = pd.concat(patient_data_list, axis=0)

    data_split = split_data(data,
                            train_split=0.8,
                            validation_split=0.2,
                            test_split=0,
                            shuffle=True,
                            individual_models=individual_models,
                            seed=seed)

    data_dict_ground_truth = copy.deepcopy(data_split)

    data_dict = {}

    for frac in data_removal_fracs:
        data_dict[frac] = copy.deepcopy(data_split)

        for data_set in data_dict[frac].keys():
            if removal =='single':
                data_dict[frac][data_set] = remove_data(data_dict[frac][data_set], target_columns, frac=frac)
            elif removal == 'block':
                data_dict[frac][data_set] = remove_data_chunks(data_dict[frac][data_set],
                                                               target_columns,
                                                               frac=frac,
                                                               min_chunk=1,
                                                               max_chunk=120,
                                                               seed=10)

    return data_dict, data_dict_ground_truth


def split_data(data, train_split=0.7, validation_split=0.2, test_split=0.1, shuffle=True, individual_models=False, min_measurements=5, seed=10):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if individual_models:

        data_train_list = []
        data_val_list = []
        data_test_list = []
        for patient_id in data['NUMBER'].unique():
            patient_data = data[data['NUMBER']==patient_id]
            if patient_data.shape[0] >= min_measurements:
                idxs = list(patient_data.index)
                random.shuffle(idxs)
                # if patient_id == 'A658':
                #     print(patient_id, patient_data)
                # print(patient_id, patient_data.shape)

                N = len(idxs)

                N_train = int(np.floor(N * train_split))
                N_validation = int(np.floor(N * validation_split))
                N_test = int(np.floor(N * test_split))

                idx_train = idxs[:N_train]
                idx_validation = idxs[N_train:N_train + N_validation]
                idx_test = idxs[N_train + N_validation:]

                data_train_list.append(patient_data.loc[idx_train, :])
                data_val_list.append(patient_data.loc[idx_validation, :])
                data_test_list.append(patient_data.loc[idx_test, :])
            else:
                print(f'Patient {patient_id} does not have enough valid measurements to impute')

        data_dict = {'train': pd.concat(data_train_list, axis=0),
                     'validation': pd.concat(data_val_list, axis=0),
                     'test': pd.concat(data_test_list, axis=0)}

    else:
        idxs = list(data.index)
        random.shuffle(idxs)

        N = len(idxs)

        N_train = int(np.floor(N * train_split))
        N_validation = int(np.floor(N * validation_split))
        N_test = int(np.floor(N * test_split))

        idx_train = idxs[:N_train]
        idx_validation = idxs[N_train:N_train + N_validation]
        idx_test = idxs[N_train + N_validation:]

        data_dict = {'train': data.loc[idx_train, :].reset_index(drop=True),
                     'validation': data.loc[idx_validation, :].reset_index(drop=True),
                     'test': data.loc[idx_test, :].reset_index(drop=True)}

    return data_dict


def remove_data(data, target_columns, frac=0.1, jitter=False, seed=10):
    random.seed(seed)
    np.random.seed(seed)

    for column in target_columns:
        if jitter:
            frac_column = frac + np.random.uniform(-0.05, 0.05)
            if frac_column < 0:
                frac_column = 0
            elif frac_column > 1:
                frac_column=1
        else:
            frac_column = frac

        idxs = list(data.index)
        random.shuffle(idxs)

        N = len(idxs)
        N_remove = int(np.floor(N * frac_column))
        idx_remove = idxs[:N_remove]

        data.loc[idx_remove, column] = np.nan

    return data

def remove_data_chunks(data,
                       target_columns,
                       frac=0.1,
                       min_chunk=1,
                       max_chunk=120,
                       seed=10):
    random.seed(seed)
    np.random.seed(seed)

    N = data.shape[0]

    data_removed = []

    for patient_id in data['NUMBER'].unique():
        # print(patient_id)
        data_patient = data[data['NUMBER']==patient_id].copy().reset_index(drop=True)
        for column in target_columns:
            frac_column = frac
            if frac_column < 0:
                frac_column = 0
            elif frac_column > 1:
                frac_column=1

            # total number of data points
            N = data_patient.shape[0]
            frac_removed = 0

            idx_removed_all = set()
            while frac_removed < frac_column:

                # print(patient_id, column, frac_removed, frac)

                chunk_found = False

                while not chunk_found:
                    # total number of data_points_removed
                    n_remove = np.random.randint(low=min_chunk, high=max_chunk)
                    n_start = np.random.randint(low=0, high=N)

                    if n_start + n_remove >= N:
                        n_remove = N - n_start

                    idx_remove = set(range(n_start, n_start + n_remove))

                    if len(idx_removed_all.intersection(idx_remove)) == 0:
                        chunk_found = True

                # print(frac_removed, frac_column, n_start, n_remove, idx_remove)
                # print('before', idx_remove, idx_removed_all)
                idx_removed_all = idx_removed_all.union(idx_remove)
                # print('after', idx_remove, idx_removed_all)
                frac_removed = len(idx_removed_all) / N


            data_patient.loc[list(idx_removed_all), column] = np.nan

        data_removed.append(data_patient)

    data_removed = pd.concat(data_removed, axis=0).reset_index(drop=True)

    return data_removed

def add2results(results, new_results):

    new_results = pd.concat(new_results).reset_index(drop=True)
    subset = list(new_results.columns)
    subset.remove('parameters')
    results = pd.concat([results, new_results]).drop_duplicates(subset=subset).reset_index(drop=True)

    return results

def save_result(result, file_path):

    if path.isfile(file_path):
        results = pd.read_csv(file_path, index_col=False)
        results = pd.concat([results, result]).reset_index(drop=True)
    else:
        results = result

    results.to_csv(file_path, index=False)

def simple_imputer_experiment(data_dict,
                              data_dict_ground_truth,
                              data_columns,
                              strategy,
                              frac,
                              individual_models=False):

    imputer = SimpleImputer(missing_values=np.nan, strategy=strategy)

    result = {'method': strategy,
             'missing': frac,
             'parameters':[{}]}

    data_train = data_dict['train'].copy()
    data_val = data_dict['validation'].copy()

    data_train_gt = data_dict_ground_truth['train'].copy()
    data_val_gt = data_dict_ground_truth['validation'].copy()

    data_train[data_columns] = data_train[data_columns].astype(np.float32)
    data_val[data_columns] = data_val[data_columns].astype(np.float32)

    if individual_models:
        data_impute_list = []
        data_ground_truth_list = []
        for i, patient_id in enumerate(data_dict_ground_truth['train']['NUMBER'].unique()):

            data_train_patient = data_train[data_train['NUMBER'] == patient_id][data_columns]
            data_val_patient = data_val[data_val['NUMBER'] == patient_id][data_columns]

            data_train_patient_gt = data_train_gt[data_train_gt['NUMBER'] == patient_id][data_columns]
            data_val_patient_gt = data_val_gt[data_val_gt['NUMBER'] == patient_id][data_columns]

            data_impute_temp = data_val_patient.copy()
            for column in data_columns:
                if strategy == 'ffill':
                    data_impute_temp[column] = data_val_patient[column].fillna(method='ffill').fillna(method='bfill').fillna(0).values
                elif strategy == 'bfill':
                    data_impute_temp[column] = data_val_patient[column].fillna(method='bfill').fillna(method='ffill').fillna(0).values
                else:
                    imputer.fit(data_train_patient[column].values.reshape(-1, 1))
                    data_impute_temp[column] = imputer.transform(data_val_patient[column].values.reshape(-1, 1))

            data_impute_list.append(data_impute_temp)
            data_ground_truth_list.append(data_val_patient_gt.copy())

        data_impute = pd.concat(data_impute_list, axis=0).fillna(0)
        data_ground_truth = pd.concat(data_ground_truth_list, axis=0)

        for i, column in enumerate(data_columns):
            # print(data_ground_truth[column].isnull().values.any(), data_val_patient[column].isnull().values.any())
            rmse = np.sqrt(
                mean_squared_error(data_ground_truth[column].astype(np.float32),
                                   data_impute.loc[:, column]))
            if column in result.keys():
                result[column][0] += rmse
            else:
                result[column] = [rmse]

        result = pd.DataFrame(result)

        result = pd.DataFrame(result)

    else:
        for column in data_columns:
            if strategy == 'ffill':
                data_impute = data_dict['validation'][column].fillna(method='ffill').fillna(
                    method='bfill').fillna(0).values
            elif strategy == 'bfill':
                data_impute = data_dict['validation'][column].fillna(method='bfill').fillna(
                    method='ffill').fillna(0).values
            else:
                imputer.fit(data_dict['train'][column].values.reshape(-1, 1))
                data_impute = imputer.transform(data_dict['validation'][column].values.reshape(-1, 1))
                data_impute = np.nan_to_num(data_impute)

            # print(np.any(np.isnan(data_dict_ground_truth[frac][patient_id]['validation'][column])), np.any(np.isnan(data_impute)))
            rmse = np.sqrt(
                mean_squared_error(data_dict_ground_truth['validation'][column], data_impute))
            if column in result.keys():
                result[column][0] += rmse
            else:
                result[column] = [rmse]

        result = pd.DataFrame(result)

    return result


def knn_imputer_experiment(data_dict,
                           data_dict_ground_truth,
                           data_columns,
                           n_neighbors,
                           weights,
                           frac,
                           sample_frac,
                           individual_models=False,
                           include_covariates=False,
                           covariate_columns=None,
                           random_state=10):

    imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights)

    result = {'method': 'nearest_neighbour',
             'missing': frac,
             'parameters': [{'n_neighbors':n_neighbors,
                            'weight': weights}]}

    data_train = data_dict['train'].copy()
    data_val = data_dict['validation'].copy()

    data_train_gt = data_dict_ground_truth['train'].copy()
    data_val_gt = data_dict_ground_truth['validation'].copy()

    data_train[data_columns] = data_train[data_columns].astype(np.float32)
    data_val[data_columns] = data_val[data_columns].astype(np.float32)

    if individual_models:

        data_impute_list = []
        data_ground_truth_list = []
        for i, patient_id in enumerate(data_dict_ground_truth['train']['NUMBER'].unique()):

            data_train_patient = data_train[data_train['NUMBER'] == patient_id][data_columns]
            data_val_patient = data_val[data_val['NUMBER'] == patient_id][data_columns]

            # print(patient_id, data_train_patient.shape, data_val_patient.shape)

            if include_covariates:
                data_train_patient_cov = data_train[data_train['NUMBER'] == patient_id][covariate_columns]
                data_val_patient_cov = data_val[data_val['NUMBER'] == patient_id][covariate_columns]
                data_train_patient = pd.concat([data_train_patient, data_train_patient_cov], axis=1)
                data_val_patient = pd.concat([data_val_patient, data_val_patient_cov], axis=1)

            data_train_patient_gt = data_train_gt[data_train_gt['NUMBER'] == patient_id][data_columns]
            data_val_patient_gt = data_val_gt[data_val_gt['NUMBER'] == patient_id][data_columns]

            imputer.fit(data_train_patient)

            columns_values = []
            columns_nan = []
            for column in data_train_patient.columns:
                if data_train_patient[column].isnull().all():
                    columns_nan.append(column)
                else:
                    columns_values.append(column)

            data_val_patient_imputed = pd.DataFrame(imputer.transform(data_val_patient), columns=columns_values)
            data_val_patient_imputed[columns_nan] = data_train[columns_nan].mean(skipna=True, numeric_only=True)


            # data_impute_list.append(pd.DataFrame(imputer.transform(data_val_patient), columns=data_val_patient.columns))
            data_impute_list.append(data_val_patient_imputed)
            data_ground_truth_list.append(data_val_patient_gt.copy())

        data_impute = pd.concat(data_impute_list, axis=0)
        data_ground_truth = pd.concat(data_ground_truth_list, axis=0)

        for i, column in enumerate(data_columns):
            # print(data_val_patient[column].isnull().values.any(), data_val_patient[column].isnull().values.any())
            rmse = np.sqrt(
                mean_squared_error(data_ground_truth[column].astype(np.float32),
                                   data_impute.loc[:, column]))
            if column in result.keys():
                result[column][0] += rmse
            else:
                result[column] = [rmse]

        result = pd.DataFrame(result)


    else:
        imputer.fit(data_dict['train'][data_columns].sample(frac=sample_frac, random_state=random_state).values)
        data_impute = imputer.transform(data_dict['validation'][data_columns].values)

        for i, column in enumerate(data_columns):
            rmse = np.sqrt(mean_squared_error(data_dict_ground_truth['validation'][column], data_impute[:, i]))
            if column in result.keys():
                result[column][0] += rmse
            else:
                result[column] = [rmse]

    result = pd.DataFrame(result)

    return result


def iterative_imputer_experiment(data_dict,
                                 data_dict_ground_truth,
                                 data_columns,
                                 estimator_type,
                                 estimator_parameters,
                                 sample_posterior,
                                 frac,
                                 frac_inducing=0.05,
                                 individual_models=False,
                                 include_covariates=False,
                                 covariate_columns=None,
                                 static_columns=None,
                                 seed=10):

    torch.cuda.empty_cache()

    inducing_points = False
    if estimator_type == 'BayesianRidge':
        estimator = BayesianRidge(**estimator_parameters)
    if estimator_type == 'Ridge':
        estimator = Ridge(**estimator_parameters)
    elif estimator_type == 'XGBoost':
        estimator = XGBRegressor(**estimator_parameters)
    elif estimator_type == 'GaussianProcess':
        estimator = GaussianProcessRegressor(**estimator_parameters)
    elif estimator_type == 'GaussianProcessExactGPU':
        estimator = ExactGPRegressor(**estimator_parameters)
    elif estimator_type == 'GaussianProcessApproximateGPU':
        estimator = GPRegressor(**estimator_parameters)
        inducing_points = True
    elif estimator_type == 'RANSAC':
        estimator = RANSACRegressor(**estimator_parameters)

    result = {'method': 'iterative',
             'missing': frac,
             'parameters': [estimator_parameters]}

    if individual_models:
        data_train = data_dict['train'].copy()
        data_val = data_dict['validation'].copy()

        data_train_gt = data_dict_ground_truth['train'].copy()
        data_val_gt = data_dict_ground_truth['validation'].copy()

        data_train[data_columns] = data_train[data_columns].astype(np.float32)
        data_val[data_columns] = data_val[data_columns].astype(np.float32)
        data_impute_list = []
        data_ground_truth_list = []

        for i, patient_id in enumerate(data_dict_ground_truth['train']['NUMBER'].unique()):

            # print(i, patient_id)

            data_train_patient = data_train[data_train['NUMBER']==patient_id][data_columns]
            data_val_patient = data_val[data_val['NUMBER'] == patient_id][data_columns]

            data_train_patient_gt = data_train_gt[data_train_gt['NUMBER'] == patient_id][data_columns]
            data_val_patient_gt = data_val_gt[data_val_gt['NUMBER'] == patient_id][data_columns]

            if include_covariates:
                data_train_covariates = data_train[data_train['NUMBER']==patient_id][covariate_columns]
                data_val_covariates = data_val[data_val['NUMBER'] == patient_id][covariate_columns]
            else:
                data_train_covariates = None
                data_val_covariates = None

            # if patient_id == 'A658':
            #     print(patient_id, data_train_patient.shape, data_val_patient.shape)

            if estimator_type == 'GaussianProcessApproximateGPU':
                estimator.set_params(criterion__num_data=int(data_dict['train'].shape[0]))

            # if estimator_type == 'RANSAC':
            #     estimator.set_params(min_samples=data_dict[patient_id]['train'].shape[1]+1)

            imputer = IterativeImputerClass(estimator=estimator,
                                            estimator_type=estimator_type,
                                            initial_strategy='median',
                                            imputation_order='ascending',
                                            sample_posterior=sample_posterior,
                                            inducing_points=inducing_points,
                                            max_iter=5,
                                            frac_inducing=frac_inducing,
                                            tol=1e-3,
                                            random_state=seed)

            if estimator_type == 'XGBoost':
                data_val_patient_model = data_val_patient.copy()
            else:
                data_val_patient_model = None

            imputer.fit(X_train=data_train_patient,
                        X_val=data_val_patient_model,
                        X_cov=data_train_covariates,
                        X_val_cov=data_val_covariates)

            data_impute_list.append(
                imputer.transform(X=data_val_patient[data_columns], X_cov=data_val_covariates))
            data_ground_truth_list.append(data_val_patient_gt.copy())

        data_impute = pd.concat(data_impute_list, axis=0)
        data_ground_truth = pd.concat(data_ground_truth_list, axis=0)

        for i, column in enumerate(data_columns):
            # print(data_val_patient[column].isnull().values.any(), data_val_patient[column].isnull().values.any())
            rmse = np.sqrt(
                mean_squared_error(data_ground_truth[column].astype(np.float32),
                                   data_impute.loc[:, column]))
            if column in result.keys():
                result[column][0] += rmse
            else:
                result[column] = [rmse]

        result = pd.DataFrame(result)

    else:
        data_dict['train'][data_columns] = data_dict['train'][data_columns].astype(np.float32)

        if estimator_type == 'GaussianProcessApproximateGPU':
            estimator.set_params(criterion__num_data=int(data_dict['train'].shape[0]))

        # if estimator_type == 'RANSAC':
        #     estimator.set_params(min_samples=data_dict[patient_id]['train'].shape[1]+1)

        imputer = IterativeImputerClass(estimator=estimator,
                                        estimator_type=estimator_type,
                                        initial_strategy='median',
                                        imputation_order='ascending',
                                        sample_posterior=sample_posterior,
                                        inducing_points=inducing_points,
                                        max_iter=5,
                                        frac_inducing=frac_inducing,
                                        tol=1e-3,
                                        random_state=seed)

        if estimator_type == 'XGBoost':
            data_val = data_dict_ground_truth['validation'][data_columns]
        else:
            data_val = None

        if include_covariates:
            data_covariates = data_dict['train'][covariate_columns]
            data_val_covariates = data_dict['validation'][covariate_columns]
        else:
            data_covariates = None
            data_val_covariates = None

        imputer.fit(X_train=data_dict['train'][data_columns],
                    X_val=data_val,
                    X_cov=data_covariates,
                    X_val_cov=data_val_covariates)

        data_impute = imputer.transform(X=data_dict['validation'][data_columns], X_cov=data_val_covariates)

        for i, column in enumerate(data_columns):
            rmse = np.sqrt(
                mean_squared_error(data_dict_ground_truth['validation'][column].astype(np.float32),
                                   data_impute.loc[:, column]))
            if column in result.keys():
                result[column][0] += rmse
            else:
                result[column] = [rmse]

        result = pd.DataFrame(result)

    return result

def iterative_imputer_temporal_experiment(data_dict,
                                          data_dict_ground_truth,
                                          data_columns,
                                          estimator_type,
                                          estimator_parameters,
                                          sample_posterior,
                                          frac,
                                          frac_inducing=0.05,
                                          individual_models=False,
                                          include_covariates=False,
                                          covariate_columns=None,
                                          lags=25,
                                          static_columns=None,
                                          seed=10):

    torch.cuda.empty_cache()

    inducing_points = False
    if estimator_type == 'BayesianRidge':
        estimator = BayesianRidge(**estimator_parameters)
    elif estimator_type == 'XGBoost':
        estimator = XGBRegressor(**estimator_parameters)
    elif estimator_type == 'GaussianProcess':
        estimator = GaussianProcessRegressor(**estimator_parameters)
    elif estimator_type == 'GaussianProcessExactGPU':
        estimator = ExactGPRegressor(**estimator_parameters)
    elif estimator_type == 'GaussianProcessApproximateGPU':
        estimator = GPRegressor(**estimator_parameters)
        inducing_points = True
    elif estimator_type == 'RANSAC':
        estimator = RANSACRegressor(**estimator_parameters)

    result = {'method': 'iterative',
             'missing': frac,
             'parameters': [estimator_parameters]}

    if individual_models:
        data_train = data_dict['train'].copy()
        data_val = data_dict['validation'].copy()

        data_train_gt = data_dict_ground_truth['train'].copy()
        data_val_gt = data_dict_ground_truth['validation'].copy()

        data_train[data_columns] = data_train[data_columns].astype(np.float32)
        data_val[data_columns] = data_val[data_columns].astype(np.float32)
        data_impute_list = []
        data_ground_truth_list = []

        for i, patient_id in enumerate(data_dict_ground_truth['train']['NUMBER'].unique()):

            # print(i, patient_id)

            data_train_patient = data_train[data_train['NUMBER']==patient_id][data_columns]
            data_val_patient = data_val[data_val['NUMBER'] == patient_id][data_columns]

            data_train_patient_gt = data_train_gt[data_train_gt['NUMBER'] == patient_id][data_columns]
            data_val_patient_gt = data_val_gt[data_val_gt['NUMBER'] == patient_id][data_columns]

            if include_covariates:
                data_train_covariates = data_train[data_train['NUMBER']==patient_id][covariate_columns]
                data_val_covariates = data_val[data_val['NUMBER'] == patient_id][covariate_columns]
            else:
                data_train_covariates = None
                data_val_covariates = None

            # if patient_id == 'A658':
            #     print(patient_id, data_train_patient.shape, data_val_patient.shape)

            if estimator_type == 'GaussianProcessApproximateGPU':
                estimator.set_params(criterion__num_data=int(data_dict['train'].shape[0]))

            # if estimator_type == 'RANSAC':
            #     estimator.set_params(min_samples=data_dict[patient_id]['train'].shape[1]+1)

            estimator = RegressionModel(
                model=estimator,
                lags=lags,
                lags_past_covariates=lags,
                output_chunk_length=1
            )

            imputer = IterativeImputerTimeSeriesClass(estimator=estimator,
                                                      estimator_type=estimator_type,
                                                      initial_strategy='mean',
                                                      imputation_order='ascending',
                                                      sample_posterior=False,
                                                      max_iter=5,
                                                      tol=1e-3,
                                                      random_state=seed)

            if estimator_type == 'XGBoost':
                data_val_patient_model = data_val_patient.copy()
            else:
                data_val_patient_model = None

            imputer.fit(X_train=data_train_patient,
                        X_val=data_val_patient_model,
                        X_cov=data_train_covariates,
                        X_val_cov=data_val_covariates)

            data_impute_list.append(
                imputer.transform(X=data_val_patient[data_columns], X_cov=data_val_covariates))
            data_ground_truth_list.append(data_val_patient_gt.copy())

        data_impute = pd.concat(data_impute_list, axis=0)
        data_ground_truth = pd.concat(data_ground_truth_list, axis=0)

        for i, column in enumerate(data_columns):
            # print(data_val_patient[column].isnull().values.any(), data_val_patient[column].isnull().values.any())
            rmse = np.sqrt(
                mean_squared_error(data_ground_truth[column].astype(np.float32),
                                   data_impute.loc[:, column]))
            if column in result.keys():
                result[column][0] += rmse
            else:
                result[column] = [rmse]

        result = pd.DataFrame(result)

    else:
        data_dict['train'][data_columns] = data_dict['train'][data_columns].astype(np.float32)

        if estimator_type == 'GaussianProcessApproximateGPU':
            estimator.set_params(criterion__num_data=int(data_dict['train'].shape[0]))

        # if estimator_type == 'RANSAC':
        #     estimator.set_params(min_samples=data_dict[patient_id]['train'].shape[1]+1)

        imputer = IterativeImputerClass(estimator=estimator,
                                        estimator_type=estimator_type,
                                        initial_strategy='median',
                                        imputation_order='ascending',
                                        sample_posterior=sample_posterior,
                                        inducing_points=inducing_points,
                                        max_iter=5,
                                        frac_inducing=frac_inducing,
                                        tol=1e-3,
                                        random_state=seed)

        if estimator_type == 'XGBoost':
            data_val = data_dict_ground_truth['validation'][data_columns]
        else:
            data_val = None

        if include_covariates:
            data_covariates = data_dict['train'][covariate_columns]
            data_val_covariates = data_dict['validation'][covariate_columns]
        else:
            data_covariates = None
            data_val_covariates = None

        imputer.fit(X_train=data_dict['train'][data_columns],
                    X_val=data_val,
                    X_cov=data_covariates,
                    X_val_cov=data_val_covariates)

        data_impute = imputer.transform(X=data_dict['validation'][data_columns], X_cov=data_val_covariates)

        for i, column in enumerate(data_columns):
            rmse = np.sqrt(
                mean_squared_error(data_dict_ground_truth['validation'][column].astype(np.float32),
                                   data_impute.loc[:, column]))
            if column in result.keys():
                result[column][0] += rmse
            else:
                result[column] = [rmse]

        result = pd.DataFrame(result)

    return result

def process_lags(data, n_lags, target_columns):
    """

    @param data:
    @param n_lags:
    @param target_columns:
    @return:
    """
    data = data.sort_values(['NUMBER', 'Time Stamp'])
    # data = data.reset_index(drop=True)

    data_list = []
    static_columns = []
    final_columns = []

    # First determine the static columns:
    for column in data.columns:
        if column not in target_columns:
            static_columns.append(column)

    for patient_id in list(data['NUMBER'].unique()):
        data_patient = data[data['NUMBER']==patient_id]
        data_patient_list = [data_patient[static_columns]]
        for column in target_columns:
            data_column = []
            data_column.append(data_patient[column])
            data_column_names = []
            data_column_names.append(column)

            for lag in range(n_lags):
                data_column.append(data_patient[column].shift(lag+1))
                data_column_names.append(column + '_' + str(lag + 1))
                data_column.append(data_patient[column].shift(-lag - 1))
                data_column_names.append(column + '_' + str(-lag - 1))

            data_column = pd.concat(data_column, axis=1)
            data_column.columns = data_column_names
            data_patient_list.append(data_column)
            # data_column = data_column.reset_index(drop=True)
            # print(data_column)

            # data_patient_list.append(data_column)

        data_list.append(pd.concat(data_patient_list, axis=1))

    data = pd.concat(data_list, axis=0)

    return data

class Imputer:

    def __init__(self, model_types, model_parameters):

        self.imputation_columns = []
        self.imputation_model_parameters = {}
        self.model_types = model_types
        self.models = {}

        self.initialise(model_parameters=model_parameters)

    def initialise(self, model_parameters):

        for imputation_column in model_parameters:
            self.imputation_columns.append(imputation_column)
            self.imputation_model_parameters[imputation_column] = model_parameters[imputation_column]

        # print(self.imputation_columns)
        # print(self.imputation_model_parameters)

    def fit_transform(self,
                      X_train,
                      X_train_cov=None,
                      overwrite=False,
                      seed=10):
        """

        @param X_train: DataFrame containing self.target_columns to impute missing values
        @param X_train_cov: DataFrame containing covariates used for imputation
        @param overwrite: Boolean flag indicating whether the X_train data should be overwritten once imputation is
        completed for a column.
        @param seed: Random seed
        @return: imputed dataframe
        """
        X_transformed = X_train.copy()

        for target_column in self.imputation_columns:
            # print(target_column)
            #
            # for col in self.imputation_columns:
            #     print(col, X_train[col].isnull().all())
            #
            # for col in X_train_cov.columns:
            #     print(col, X_train_cov[col].isnull().all())

            torch.cuda.empty_cache()

            estimator_type = self.model_types[target_column]
            estimator_parameters = self.imputation_model_parameters[target_column]

            inducing_points = False
            if estimator_type == 'BayesianRidge':
                estimator = BayesianRidge(**estimator_parameters)
            elif estimator_type == 'XGBoost':
                estimator = XGBRegressor(**estimator_parameters)
            elif estimator_type == 'GaussianProcess':
                estimator = GaussianProcessRegressor(**estimator_parameters)
            elif estimator_type == 'GaussianProcessExactGPU':
                estimator = ExactGPRegressor(**estimator_parameters)
            elif estimator_type == 'GaussianProcessApproximateGPU':
                estimator = GPRegressor(**estimator_parameters)
                inducing_points = True
            elif estimator_type == 'RANSAC':
                estimator = RANSACRegressor(**estimator_parameters)

            if estimator_type == 'GaussianProcessApproximateGPU':
                estimator.set_params(criterion__num_data=int(X_train.shape[0]))

            imputer = IterativeImputerClass(estimator=estimator,
                                            estimator_type=estimator_type,
                                            initial_strategy='median',
                                            imputation_order='ascending',
                                            sample_posterior=False,
                                            inducing_points=inducing_points,
                                            max_iter=5,
                                            frac_inducing=0.001,
                                            tol=1e-3,
                                            random_state=seed)


            imputer.fit(X_train=X_train,
                        X_val=None,
                        X_cov=X_train_cov,
                        X_val_cov=None)

            data_impute = imputer.transform(X=X_train, X_cov=X_train_cov)

            if overwrite:
                X_train[target_column] = data_impute[target_column]

            X_transformed[target_column] = data_impute[target_column]

        return X_transformed

class ImputerTemporal:

    def __init__(self, model_types, model_parameters):

        self.imputation_columns = []
        self.imputation_model_parameters = {}
        self.model_types = model_types
        self.models = {}

        self.initialise(model_parameters=model_parameters)

    def initialise(self, model_parameters):

        for imputation_column in model_parameters:
            self.imputation_columns.append(imputation_column)
            self.imputation_model_parameters[imputation_column] = model_parameters[imputation_column]

        # print(self.imputation_columns)
        # print(self.imputation_model_parameters)

    def fit_transform(self,
                      X_train,
                      X_train_cov=None,
                      overwrite=False,
                      seed=10):
        """

        @param X_train: DataFrame containing self.target_columns to impute missing values
        @param X_train_cov: DataFrame containing covariates used for imputation
        @param overwrite: Boolean flag indicating whether the X_train data should be overwritten once imputation is
        completed for a column.
        @param seed: Random seed
        @return: imputed dataframe
        """
        X_transformed = X_train.copy()

        torch.cuda.empty_cache()

        target_column = 'HRT'

        estimator_type = self.model_types[target_column]
        estimator_parameters = self.imputation_model_parameters[target_column]

        inducing_points = False
        if estimator_type == 'BayesianRidge':
            estimator = BayesianRidge(**estimator_parameters)
        elif estimator_type == 'XGBoost':
            estimator = XGBRegressor(**estimator_parameters)

        lags = 25
        estimator = RegressionModel(
            model=estimator,
            lags=lags,
            lags_past_covariates=lags,
            output_chunk_length=1
        )

        imputer = IterativeImputerTimeSeriesClass(estimator=estimator,
                                                  estimator_type=estimator_type,
                                                  initial_strategy='mean',
                                                  imputation_order='ascending',
                                                  lags=lags,
                                                  sample_posterior=False,
                                                  impute_short=False,
                                                  impute_short_length=4,
                                                  early_stopping=True,
                                                  max_iter=5,
                                                  tol=1e-3,
                                                  random_state=seed,
                                                  verbose=False)

        # print('X_train', X_train.index)

        imputer.fit(X_train=X_train,
                    X_val=None,
                    X_cov=X_train_cov,
                    X_val_cov=None)

        data_impute = imputer.transform(X=X_train, X_cov=X_train_cov)

        X_transformed = data_impute

        return X_transformed