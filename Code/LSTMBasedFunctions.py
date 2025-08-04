import torch
import torch.nn
import pandas as pd
import numpy as np
from helper_functions import *
from DataLoader import *
from checks import *
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from scipy.stats import kurtosis
from os import path
from numpy.polynomial import polynomial
from time import time
from sklearn.metrics import f1_score, roc_curve, RocCurveDisplay, auc, confusion_matrix, ConfusionMatrixDisplay, \
    roc_auc_score, precision_recall_curve, precision_score, recall_score, average_precision_score, PrecisionRecallDisplay
from copy import deepcopy
from sklearn.decomposition import NMF, TruncatedSVD, PCA
import umap

class SequenceDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.len = x.shape[0]

    def __getitem__(self, idx):
        x = self.x[idx, :, :]
        y = self.y[idx, :]
        return x, y

    def __len__(self):
        return self.len


def load_all_data(chunk_size, imputed, los_cutoff, smoothing, total_data):
    # get all the correct paths
    # dataset_name_pattern = 'DataSet1 - age_corrected - 10 splits - 24hrInitial - 4dayLoS'
    dataset_name_panel = f'DATASET_panel_TOTALDATA_{total_data}hrs_CHUNKSIZE_{chunk_size}hrs_IMPUTED_{imputed}_LOSCUTOFF_{los_cutoff}_SMOOTHING_{smoothing}'
    dataset_name_medical = f'DATASET_medical_TOTALDATA_{total_data}hrs_CHUNKSIZE_{chunk_size}hrs_IMPUTED_{imputed}_LOSCUTOFF_{los_cutoff}_SMOOTHING_{smoothing}'

    data_path_demographics = find_path_demogrphics()
    # pattern_data_path = get_patterndata_path(dataset_name_pattern)
    panel_data_path = get_paneldata_path(dataset_name_panel)
    medical_data_path = get_medicaldata_path(dataset_name_medical)
    if imputed:
        physiology_path = ''
    else:
        physiology_path = ''

    # Load all the data
    data_panel = pd.read_csv(path.join(panel_data_path, 'data_auto_extracted.csv'))
    data_medical_features = pd.read_csv(path.join(medical_data_path, 'data_auto_extracted.csv'))
    data_targets = pd.read_csv(path.join(panel_data_path, 'targets.csv'))
    demographic_data = load_demographic_data(filepath=data_path_demographics,
                                             filename='Demographic.xlsx').reset_index(drop=True)
    data_raw = load_selection_data(demographic_data, filepath=physiology_path, verbosity=False)

    # Make sure the data is trimmed to the correct length
    max_chunk_idx = (total_data / chunk_size) - 1

    data_medical_features = data_medical_features[data_medical_features['chunk_idx'] <= max_chunk_idx]
    data_targets = data_targets[data_targets['chunk_idx'] <= max_chunk_idx]
    data_panel = data_panel[data_panel['chunk_idx'] <= max_chunk_idx]

    # truncate the raw data to the correct length (i.e. maximum 24 hours)
    data_raw = truncate_timeseries(data=data_raw, max_length=total_data, unit='HOURS')

    # Convert the index to be the patient_ids in each case
    data_targets = data_targets.set_index('NUMBER')
    demographic_data = demographic_data.set_index('NUMBER')
    data_panel = data_panel.set_index('NUMBER')
    data_medical_features = data_medical_features.set_index('NUMBER')
    # dataset_name_pattern = dataset_name_pattern.set_index('NUMBER')

    datasets = {'data_targets': data_targets,
                'demographic': demographic_data,
                'panel': data_panel,
                'medical': data_medical_features,
                # 'patient_ids': patient_ids,
                'pattern': None,
                'raw': data_raw}

    # sanity_check_datasets(datasets)

    return datasets


def remove_columns(dataset, column_names):
    for column in column_names:
        if column in dataset.columns:
            dataset = dataset.drop(column, axis=1)

    return dataset


def process_all_data(datasets,
                     dimensionality_reduction,
                     n_components,
                     scale,
                     impute_missing,
                     aggregations,
                     physiology_cols,
                     frequencies):

    datasets_processed = {}
    reducers = {}

    # Process the demographic data
    datasets_processed['demographic'], reducers['demographic'] = process_demographic(datasets=datasets,
                                                                                     dimensionality_reduction=
                                                                                     dimensionality_reduction[
                                                                                         'demographic'],
                                                                                     n_components=n_components[
                                                                                         'demographic'],
                                                                                     scale=scale['demographic'],
                                                                                     impute_missing=impute_missing[
                                                                                         'demographic'])

    print(len(datasets_processed['demographic']['train']['full'][0].index.unique()))
    print('Finished processing demographic data')

    # Process the panel data
    datasets_processed['panel'], reducers['panel'] = process_panel(datasets=datasets,
                                                                   dimensionality_reduction=dimensionality_reduction[
                                                                       'panel'],
                                                                   n_components=n_components['panel'],
                                                                   scale=scale['panel'],
                                                                   impute_missing=impute_missing['panel'])

    print(len(datasets_processed['panel']['train']['full'][0].index.unique()))
    print('Finished processing panel data')

    # Process the medical data
    datasets_processed['medical'], reducers['medical'] = process_medical(datasets=datasets,
                                                                         dimensionality_reduction=
                                                                         dimensionality_reduction['medical'],
                                                                         n_components=n_components['medical'],
                                                                         scale=scale['medical'],
                                                                         impute_missing=impute_missing['medical'])

    print('Finished processing medical data')

    # process the pattern data

    # Process the raw data
    datasets_processed['raw'], reducers['raw'] = process_raw(datasets,
                                                             scale=scale['demographic'],
                                                             impute_missing=impute_missing['raw'],
                                                             physiology_cols=physiology_cols)

    print('Finished processing raw data')

    # Process raw aggregated data
    datasets_processed['aggregated'], reducers['aggregated'] = process_raw_aggregated(datasets=datasets,
                                                                                      aggregations=aggregations,
                                                                                      physiology_cols=physiology_cols,
                                                                                      frequencies=frequencies,
                                                                                      scale=scale['raw'],
                                                                                      impute_missing=impute_missing['raw'])

    print('Finished processing aggregated data')

    # Process the statistics data

    datasets_processed['summary_statistics'], reducers['summary_statistics'] = calculate_summary_statistics(
        datasets=datasets,
        aggregations=aggregations,
        physiology_cols=physiology_cols)

    print('Finished processing summary statistics data')

    # Process the target variable

    datasets_processed['data_targets'] = process_targets(datasets=datasets)

    print('Finished processing target data')

    # Sort all the datasets by timestamp, patient_id and chunk_idx

    return datasets_processed, reducers


def process_targets(datasets):

    targets = datasets['data_targets']

    targets_final = {'train': [],
                     'validation': [],
                     'test': []}

    for dataset_type in datasets['patient_ids']:
        for n_cv in range(len(datasets['patient_ids'][dataset_type])):
            if dataset_type != 'test':
                patient_ids = datasets['patient_ids'][dataset_type][n_cv]
            else:
                patient_ids = datasets['patient_ids'][dataset_type]
            targets_final[dataset_type].append(targets[targets.index.isin(patient_ids)])

    return targets_final



def process_demographic(datasets,
                        dimensionality_reduction=False,
                        n_components=[10],
                        scale=True,
                        impute_missing='median'):

    demographic_data_final = {'train': {},
                              'validation': {},
                              'test': {}}

    demographic_data = assign_center(datasets['demographic'])
    demographic_data = assign_age_category(demographic_data)
    demographic_data = assign_gcs_category(demographic_data)

    # Onehot encode the demographic
    onehot_cols = ['SEX', 'EYE', 'VERBAL', 'MOTOR', 'GCSCAT', 'PUPIL_REACT', 'AGECAT']

    demographic_data_onehot = demographic_data.copy()
    demographic_data_onehot = pd.get_dummies(demographic_data_onehot, columns=onehot_cols)

    demographic_cols = ['AGEYR', 'SEX_Female', 'SEX_Male', 'EYE_1.0',
                        'EYE_2.0', 'EYE_3.0', 'EYE_4.0', 'VERBAL_1.0', 'VERBAL_2.0',
                        'VERBAL_3.0', 'VERBAL_4.0', 'VERBAL_5.0', 'VERBAL_6.0', 'MOTOR_1.0',
                        'MOTOR_2.0', 'MOTOR_3.0', 'MOTOR_4.0', 'MOTOR_5.0', 'MOTOR_6.0',
                        'GCSCAT_GCS <= 8', 'GCSCAT_GCS 9-12', 'GCSCAT_GCS >= 13',
                        'PUPIL_REACT_Both equal and reacting',
                        'PUPIL_REACT_Neither reacting', 'PUPIL_REACT_One reacting',
                        'PUPIL_REACT_Unequal and reacting',
                        'PUPIL_REACT_both equal and reacting',
                        'PUPIL_REACT_local factors affecting assessment', 'AGECAT_0-4 years',
                        'AGECAT_5-12 years', 'AGECAT_>=13 years']

    demographic_data_onehot = demographic_data_onehot[demographic_cols]

    demographic_data_onehot = remove_columns(dataset=demographic_data_onehot,
                                             column_names=['label', 'NUMBER', 'chunk_idx', 'chunk_size', 'patient_id',
                                                           'chunk'])

    demographic_data_onehot = convert_bool(demographic_data_onehot)

    demographic_data_final['train']['full'] = []
    demographic_data_final['validation']['full'] = []
    demographic_data_final['test']['full'] = []

    reducers = {}

    if dimensionality_reduction:
        for n in n_components:
            demographic_data_final['train'][n] = []
            demographic_data_final['validation'][n] = []
            demographic_data_final['test'][n] = []
            reducers[n] = []

    for i in range(len(datasets['patient_ids'][list(datasets['patient_ids'].keys())[0]])):
        data_train = demographic_data_onehot[demographic_data_onehot.index.isin(datasets['patient_ids']['train'][i])]
        data_validation = demographic_data_onehot[
            demographic_data_onehot.index.isin(datasets['patient_ids']['validation'][i])]
        data_test = demographic_data_onehot[demographic_data_onehot.index.isin(datasets['patient_ids']['test'])]
        demographic_data_final['train']['full'].append(data_train)
        demographic_data_final['validation']['full'].append(data_validation)
        demographic_data_final['test']['full'].append(data_test)

        data_train = data_train.replace([np.inf, -np.inf], np.nan)
        data_validation = data_validation.replace([np.inf, -np.inf], np.nan)
        data_test = data_test.replace([np.inf, -np.inf], np.nan)

        if impute_missing != None:
            if impute_missing == 'median':
                data_train = data_train.fillna(np.nanmedian(data_train))
                data_train = data_train.fillna(0)
                data_validation = data_validation.fillna(np.nanmedian(data_train))
                data_validation = data_validation.fillna(0)
                data_test = data_test.fillna(np.nanmedian(data_train))
                data_test = data_test.fillna(0)
            elif impute_missing == 'mean':
                data_train = data_train.fillna(np.nanmean(data_train))
                data_train = data_train.fillna(0)
                data_validation = data_validation.fillna(np.nanmean(data_train))
                data_validation = data_validation.fillna(0)
                data_test = data_test.fillna(np.nanmean(data_train))
                data_test = data_test.fillna(0)
            elif impute_missing == 'zeros':
                data_train = data_train.fillna(0)
                data_validation = data_validation.fillna(0)
                data_test = data_test.fillna(0)

        if scale:
            scaler_train = StandardScaler()
            data_train = pd.DataFrame(scaler_train.fit_transform(data_train), index=data_train.index,
                                      columns=data_train.columns)
            data_validation = pd.DataFrame(scaler_train.transform(data_validation), index=data_validation.index,
                                           columns=data_validation.columns)
            data_test = pd.DataFrame(scaler_train.transform(data_test), index=data_test.index,
                                     columns=data_test.columns)

        if dimensionality_reduction:
            for n in n_components:
                reducers[n].append(umap.UMAP(n_neighbors=data_train.shape[0] - 1, n_components=n, random_state=i))
                data_train_reduced = pd.DataFrame(reducers[n][i].fit_transform(data_train), index=data_train.index,
                                                  columns=list(range(1, n + 1)))
                data_validation_reduced = pd.DataFrame(reducers[n][i].transform(data_validation),
                                                       index=data_validation.index, columns=list(range(1, n + 1)))
                data_test_reduced = pd.DataFrame(reducers[n][i].transform(data_test), index=data_test.index,
                                                 columns=list(range(1, n + 1)))
                demographic_data_final['train'][n].append(data_train_reduced)
                demographic_data_final['validation'][n].append(data_validation_reduced)
                demographic_data_final['test'][n].append(data_test_reduced)

    return demographic_data_final, reducers


def convert_bool(dataset):
    for column in dataset.columns:
        if dataset[column].dtypes == bool:
            dataset[column] = dataset[column].astype(int)

    return dataset


def process_panel(datasets,
                  impute_missing='median'):

    panel_data = datasets['panel']

    print(f'Panel data raw = {len(panel_data.index.unique())}')

    panel_data_final = {}

    panel_data = remove_columns(dataset=panel_data,
                                column_names=['label', 'NUMBER', 'chunk_idx', 'chunk_size', 'patient_id'])

    panel_data_final['full'] = []

    reducers = {}

    for i in range(len(datasets['patient_ids'][list(datasets['patient_ids'].keys())[0]])):
        data_train = panel_data[panel_data.index.isin(datasets['patient_ids']['train'][i])]
        print(i, len(datasets['patient_ids']['train'][i]), len(data_train.index.unique()))
        data_validation = panel_data[
            panel_data.index.isin(datasets['patient_ids']['validation'][i])]
        data_test = panel_data[panel_data.index.isin(datasets['patient_ids']['test'])]

        data_train = data_train.replace([np.inf, -np.inf], np.nan)
        data_validation = data_validation.replace([np.inf, -np.inf], np.nan)
        data_test = data_test.replace([np.inf, -np.inf], np.nan)

        if impute_missing != None:
            if impute_missing == 'median':
                data_train = data_train.fillna(np.nanmedian(data_train))
                data_train = data_train.fillna(0)
                data_validation = data_validation.fillna(np.nanmedian(data_train))
                data_validation = data_validation.fillna(0)
                data_test = data_test.fillna(np.nanmedian(data_train))
                data_test = data_test.fillna(0)
            elif impute_missing == 'mean':
                data_train = data_train.fillna(np.nanmean(data_train))
                data_train = data_train.fillna(0)
                data_validation = data_validation.fillna(np.nanmean(data_train))
                data_validation = data_validation.fillna(0)
                data_test = data_test.fillna(np.nanmean(data_train))
                data_test = data_test.fillna(0)
            elif impute_missing == 'zeros':
                data_train = data_train.fillna(0)
                data_validation = data_validation.fillna(0)
                data_test = data_test.fillna(0)

        panel_data_final['train']['full'].append(data_train)
        panel_data_final['validation']['full'].append(data_validation)
        panel_data_final['test']['full'].append(data_test)

    return panel_data_final, reducers


def process_medical(datasets,
                    dimensionality_reduction=False,
                    n_components=[10],
                    scale=True,
                    impute_missing='median'):
    medical_data = datasets['medical']

    medical_data_final = {'train': {},
                          'validation': {},
                          'test': {}}

    medical_data = remove_columns(dataset=medical_data,
                                  column_names=['label', 'NUMBER', 'chunk_idx', 'chunk_size', 'patient_id'])

    medical_data_final['train']['full'] = []
    medical_data_final['validation']['full'] = []
    medical_data_final['test']['full'] = []

    reducers = {}

    if dimensionality_reduction:
        for n in n_components:
            medical_data_final['train'][n] = []
            medical_data_final['validation'][n] = []
            medical_data_final['test'][n] = []
            reducers[n] = []

    for i in range(len(datasets['patient_ids'][list(datasets['patient_ids'].keys())[0]])):
        data_train = medical_data[medical_data.index.isin(datasets['patient_ids']['train'][i])]
        data_validation = medical_data[
            medical_data.index.isin(datasets['patient_ids']['validation'][i])]
        data_test = medical_data[medical_data.index.isin(datasets['patient_ids']['test'])]

        data_train = data_train.replace([np.inf, -np.inf], np.nan)
        data_validation = data_validation.replace([np.inf, -np.inf], np.nan)
        data_test = data_test.replace([np.inf, -np.inf], np.nan)

        if impute_missing != None:
            if impute_missing == 'median':
                data_train = data_train.fillna(np.nanmedian(data_train))
                data_train = data_train.fillna(0)
                data_validation = data_validation.fillna(np.nanmedian(data_train))
                data_validation = data_validation.fillna(0)
                data_test = data_test.fillna(np.nanmedian(data_train))
                data_test = data_test.fillna(0)
            elif impute_missing == 'mean':
                data_train = data_train.fillna(np.nanmean(data_train))
                data_train = data_train.fillna(0)
                data_validation = data_validation.fillna(np.nanmean(data_train))
                data_validation = data_validation.fillna(0)
                data_test = data_test.fillna(np.nanmean(data_train))
                data_test = data_test.fillna(0)
            elif impute_missing == 'zeros':
                data_train = data_train.fillna(0)
                data_validation = data_validation.fillna(0)
                data_test = data_test.fillna(0)

        if scale:
            scaler_train = StandardScaler()
            data_train = pd.DataFrame(scaler_train.fit_transform(data_train),
                                      index=data_train.index,
                                      columns=data_train.columns)
            data_validation = pd.DataFrame(scaler_train.transform(data_validation),
                                           index=data_validation.index,
                                           columns=data_validation.columns)
            data_test = pd.DataFrame(scaler_train.transform(data_test),
                                     index=data_test.index,
                                     columns=data_test.columns)

        medical_data_final['train']['full'].append(data_train)
        medical_data_final['validation']['full'].append(data_validation)
        medical_data_final['test']['full'].append(data_test)

        if dimensionality_reduction:
            for n in n_components:
                reducers[n].append(umap.UMAP(n_neighbors=data_train.shape[0] - 1, n_components=n, random_state=i))
                data_train_reduced = pd.DataFrame(reducers[n][i].fit_transform(data_train), index=data_train.index,
                                                  columns=list(range(1, n + 1)))
                data_validation_reduced = pd.DataFrame(reducers[n][i].transform(data_validation),
                                                       index=data_validation.index, columns=list(range(1, n + 1)))
                data_test_reduced = pd.DataFrame(reducers[n][i].transform(data_test), index=data_test.index,
                                                 columns=list(range(1, n + 1)))
                medical_data_final['train'][n].append(data_train_reduced)
                medical_data_final['validation'][n].append(data_validation_reduced)
                medical_data_final['test'][n].append(data_test_reduced)

    return medical_data_final, reducers


def process_raw(datasets,
                physiology_cols,
                scale=True,
                impute_missing='ffill'):


    raw_data = datasets['raw']

    raw_data_final = {'train': {},
                      'validation': {},
                      'test': {}}

    raw_data = remove_columns(dataset=raw_data,
                              column_names=['label', 'chunk_idx', 'chunk_size', 'patient_id', 'Missing'])

    raw_data = raw_data.sort_values(['NUMBER', 'Time Stamp']).reset_index(drop=True)

    raw_data_final['train']['full'] = []
    raw_data_final['validation']['full'] = []
    raw_data_final['test']['full'] = []

    reducers = {}

    for i in range(len(datasets['patient_ids'][list(datasets['patient_ids'].keys())[0]])):
        data_train = raw_data[raw_data['NUMBER'].isin(datasets['patient_ids']['train'][i])]
        data_validation = raw_data[
            raw_data['NUMBER'].isin(datasets['patient_ids']['validation'][i])]
        data_test = raw_data[raw_data['NUMBER'].isin(datasets['patient_ids']['test'])]

        data_train = data_train.replace([np.inf, -np.inf], np.nan)
        data_validation = data_validation.replace([np.inf, -np.inf], np.nan)
        data_test = data_test.replace([np.inf, -np.inf], np.nan)

        if scale:
            scaler_train = StandardScaler()
            data_train[physiology_cols] = scaler_train.fit_transform(data_train[physiology_cols])
            data_validation[physiology_cols] = scaler_train.transform(data_validation[physiology_cols])
            data_test[physiology_cols] = scaler_train.transform(data_test[physiology_cols])

        raw_data_final['train']['full'].append(data_train)
        raw_data_final['validation']['full'].append(data_validation)
        raw_data_final['test']['full'].append(data_test)

    return raw_data_final, reducers


def process_raw_aggregated(datasets,
                           aggregations,
                           physiology_cols,
                           frequencies=[1],
                           scale=True,
                           impute_missing='ffill'):
    reducers = {}

    raw_data_final, reducers = process_raw(datasets,
                                           scale=scale,
                                           impute_missing=impute_missing,
                                           physiology_cols=physiology_cols)

    for frequency in frequencies:

        raw_data_final['train'][frequency] = []
        raw_data_final['validation'][frequency] = []
        raw_data_final['test'][frequency] = []
        for n_cv in range(len(raw_data_final['train']['full'])):
            start_time = time()
            raw_data_final['train'][frequency].append(aggregate_dataset(dataset=raw_data_final['train']['full'][n_cv],
                                                                        aggregations=aggregations,
                                                                        physiology_cols=physiology_cols,
                                                                        frequency=frequency))
            raw_data_final['validation'][frequency].append(aggregate_dataset(dataset=raw_data_final['validation']['full'][n_cv],
                                                                        aggregations=aggregations,
                                                                        physiology_cols=physiology_cols,
                                                                        frequency=frequency))
            raw_data_final['test'][frequency].append(aggregate_dataset(dataset=raw_data_final['test']['full'][n_cv],
                                                                        aggregations=aggregations,
                                                                        physiology_cols=physiology_cols,
                                                                        frequency=frequency))

            # diff_time = time() - start_time
            # print(f'completed, {frequency}, {n_cv} in {diff_time:.2f}s')

    return raw_data_final, reducers


def aggregate_physiology(data,
                         aggregations,
                         frequency):
    # print(data['NUMBER'])

    start_time = time()
    aggregated_data = aggregate_dataset(dataset=data,
                                        aggregations=aggregations,
                                        frequency=frequency)

    # diff_time = time() - start_time
    # print(f'completed, {frequency}, {n_cv} in {diff_time:.2f}s')

    return aggregated_data


def aggregate_dataset(dataset,
                      aggregations,
                      frequency=1):

    # print(list(dataset.columns))
    # print(dataset.dtypes)
    patient_ids = dataset['NUMBER'].unique()
    # patient_ids = dataset.index.unique()

    dataset_final = []

    for patient_id in patient_ids:
        data_set_patient = []
        patient_data = dataset[dataset['NUMBER'] == patient_id]
        # print(patient_data['NUMBER'])
        # patient_data = dataset[dataset.index == patient_id]

        # print(patient_data)
        start_time = time()

        time_chunking = time() - start_time

        start_time = time()
        data_set_patient.append(aggregate_timeseries(timeseries=patient_data,
                                                     aggregations=aggregations,
                                                     frequency=frequency))

        time_aggregating= time() - start_time

        # print(f'{patient_id}, no. chunks={len(chunk_idxs)}, time_chunking={time_chunking:.2f}, time_aggregating={time_aggregating:.2f}')

        dataset_final.append(pd.concat(data_set_patient, axis=1))

    dataset_final = pd.concat(dataset_final, axis=0)

    return dataset_final

def aggregate_timeseries(timeseries,
                         aggregations,
                         frequency):
    data_aggregated_list = []

    counter = list(range(0, timeseries.shape[0]))
    timeseries['counter'] = counter


    # print(list(timeseries.columns))

    physiology_cols = list(timeseries.columns)

    if 'counter' in physiology_cols:
        physiology_cols.remove('counter')

    if 'Time Stamp' in physiology_cols:
        physiology_cols.remove('Time Stamp')

    if 'NUMBER' in physiology_cols:
        physiology_cols.remove('NUMBER')

    if 'Time Stamp Norm' in physiology_cols:
        physiology_cols.remove('Time Stamp Norm')

    if 'SECONDSTime Stamp Norm' in physiology_cols:
        physiology_cols.remove('SECONDS')

    if 'MINUTES' in physiology_cols:
        physiology_cols.remove('MINUTES')

    if 'HOURS' in physiology_cols:
        physiology_cols.remove('HOURS')

    if 'DAYS' in physiology_cols:
        physiology_cols.remove('DAYS')

    if 'Missing' in physiology_cols:
        timeseries["Missing"] = timeseries["Missing"].astype(int)

    if frequency != 1 and frequency > 0:
        timeseries['Time Stamp Norm'] = timeseries['Time Stamp Norm'] / frequency

    # mean
    if aggregations['mean']:
        # print(timeseries)
        data_agg = timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].mean()
        data_agg = data_agg.add_suffix('_mean')
        # print(data_agg)
    else:
        data_agg = timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].mean()
        data_agg.loc[:] = np.nan
        data_agg = data_agg.add_suffix('_mean')

    data_aggregated_list.append(data_agg)

    # median
    if aggregations['median']:
        data_agg = timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].median()
        data_agg = data_agg.add_suffix('_median')
    else:
        data_agg = timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].median()
        data_agg.loc[:] = np.nan
        data_agg = data_agg.add_suffix('_median')

    data_aggregated_list.append(data_agg)

    # std
    if aggregations['std']:
        data_agg = timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].std()
        data_agg = data_agg.add_suffix('_std')
    else:
        data_agg = timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].std()
        data_agg.loc[:] = np.nan
        data_agg = data_agg.add_suffix('_std')

    data_aggregated_list.append(data_agg)

    # range
    if aggregations['range']:
        data_agg = timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].max() - timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].min()
        data_agg = data_agg.add_suffix('_range')
    else:
        data_agg = timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].max() - timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].min()
        data_agg.loc[:] = np.nan
        data_agg = data_agg.add_suffix('_range')

    data_aggregated_list.append(data_agg)

    # IQR
    if aggregations['IQR']:
        data_agg = timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].quantile(0.75) - \
                   timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].quantile(0.25)
        data_agg = data_agg.add_suffix('_IQR')
    else:
        data_agg = timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].quantile(0.75) - \
                   timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_cols].quantile(0.25)
        data_agg.loc[:] = np.nan
        data_agg = data_agg.add_suffix('_IQR')

    data_aggregated_list.append(data_agg)

    for physiology_col in physiology_cols:

        # kurtosis
        if aggregations['kurtosis']:
            try:
                data_agg = pd.DataFrame(timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')]).apply(lambda x: kurtosis(timeseries[physiology_col], nan_policy='omit')), columns=[physiology_col+'_kurtosis'])
                # print(data_agg)
            except:
                data_agg = pd.DataFrame(timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_col].mean(), columns=[physiology_col+'_kurtosis'])
        else:
            try:
                data_agg = pd.DataFrame(timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')]).apply(lambda x: kurtosis(timeseries[physiology_col], nan_policy='omit')), columns=[physiology_col+'_kurtosis'])
            except:
                data_agg = pd.DataFrame(timeseries.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')])[physiology_col].mean(), columns=[physiology_col+'_kurtosis'])
            data_agg.loc[:] = np.nan

        data_aggregated_list.append(data_agg)

        # polynomial
        if aggregations['polynomial']:
            try:
                data_agg = pd.DataFrame(timeseries.ffill().bfill().fillna(0).groupby([pd.Grouper(key='Time Stamp Norm', freq='h')]).apply(lambda x: np.polyfit(x.counter, x[physiology_col], aggregations['polynomial_order'])), columns=['fit'])
                data_agg.columns = ['fit']
                columns = list(range(aggregations['polynomial_order']+1))
                data_agg[columns] = data_agg['fit'].apply(pd.Series)
                data_agg = data_agg.drop(columns='fit')
                data_agg = data_agg.add_prefix(f'{physiology_col}_coefficient_')
            except:
                time_stamp = []
                time_stamp_norm = []
                column_A = []
                increment = []

                n_total = 24 * 60

                time_stamp_start = pd.Timestamp(year=2017, month=1, day=1, hour=0)

                counter = 0
                for n in range(0, n_total):
                    time_stamp.append(time_stamp_start + pd.Timedelta(minutes=n))
                    time_stamp_norm.append((time_stamp_start + pd.Timedelta(minutes=n)) - time_stamp_start)
                    column_A.append(0)
                    increment.append(counter)
                    counter += 1

                data = pd.DataFrame(zip(time_stamp, time_stamp_norm, increment, column_A),
                                    columns=['Time Stamp', 'Time Stamp Norm', 'counter', physiology_col])

                # print(data)
                # print(data.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')]))
                data_agg = pd.DataFrame(data.groupby([pd.Grouper(key='Time Stamp Norm', freq='h')]).apply(lambda x: np.polyfit(x.counter, x[physiology_col], aggregations['polynomial_order']), include_groups=False),columns=['fit'])
                data_agg.columns = ['fit']
                columns = list(range(aggregations['polynomial_order'] + 1))
                data_agg[columns] = data_agg['fit'].apply(pd.Series)
                data_agg = data_agg.drop(columns='fit')
                data_agg = data_agg.add_prefix(f'{physiology_col}_coefficient_')


        data_aggregated_list.append(data_agg)

    data_aggregated_final = pd.concat(data_aggregated_list, axis=1)
    data_aggregated_final = data_aggregated_final.copy()

    data_aggregated_final['NUMBER'] = timeseries['NUMBER'].iloc[0]
    data_aggregated_final = data_aggregated_final.reset_index(drop=False)
    # data_aggregated_final = data_aggregated_final.set_index('NUMBER')
    data_aggregated_final = data_aggregated_final.rename(columns={'index': 'Time Stamp Norm'})

    if frequency != 1 and frequency > 0:
        data_aggregated_final['Time Stamp Norm'] = data_aggregated_final['Time Stamp Norm'] * frequency

    return data_aggregated_final


def calculate_summary_statistics(datasets,
                                 aggregations,
                                 physiology_cols,
                                 scale=True,
                                 impute_missing='ffill'):

    data_aggregated_final = {'train': [],
                              'validation': [],
                              'test': []}

    reducers = {}

    data_raw, _ = process_raw(datasets=datasets,
                              physiology_cols=physiology_cols,
                              scale=scale,
                              impute_missing=impute_missing)


    for data_set_type in data_raw.keys():

        for n_cv in range(len(data_raw[data_set_type]['full'])):

            patient_ids = data_raw[data_set_type]['full'][n_cv]['NUMBER'].unique()
            data_aggregated_cv = []

            for patient_id in patient_ids:
                patient_data = data_raw[data_set_type]['full'][n_cv][data_raw[data_set_type]['full'][n_cv]['NUMBER']==patient_id]
                # print(patient_data)
                data_aggregated_patient = []
                for physiology_col in physiology_cols:
                    timeseries = patient_data[physiology_col]
                    data_aggregated = []
                    data_columns = []

                    # print(data_chunk.shape)
                    if aggregations['mean']:
                        if timeseries.shape[0] != 0:
                            try:
                                data_aggregated.append(np.nanmean(timeseries))
                            except:
                                data_aggregated.append(np.nan)
                        else:
                            data_aggregated.append(np.nan)
                        data_columns.append(physiology_col + '_mean')
                    if aggregations['median']:
                        if timeseries.shape[0] != 0:
                            try:
                                data_aggregated.append(np.nanmedian(timeseries))
                            except:
                                data_aggregated.append(np.nan)
                        else:
                            data_aggregated.append(np.nan)
                        data_columns.append(physiology_col + '_median')
                    if aggregations['std']:
                        if timeseries.shape[0] != 0:
                            try:
                                data_aggregated.append(np.nanstd(timeseries))
                            except:
                                data_aggregated.append(np.nan)
                        else:
                            data_aggregated.append(np.nan)
                        data_columns.append(physiology_col + '_std')
                    if aggregations['range']:
                        if timeseries.shape[0] != 0:
                            try:
                                data_aggregated.append(timeseries.max() - timeseries.min())
                            except:
                                data_aggregated.append(np.nan)
                        else:
                            data_aggregated.append(np.nan)
                        data_columns.append(physiology_col + '_range')
                    if aggregations['IQR']:
                        if timeseries.shape[0] != 0:
                            try:
                                data_aggregated.append(np.nanpercentile(timeseries, 75) - np.nanpercentile(timeseries, 25))
                            except:
                                data_aggregated.append(np.nan)
                        else:
                            data_aggregated.append(np.nan)
                        data_columns.append(physiology_col + '_IQR')
                    if aggregations['kurtosis']:
                        if timeseries.shape[0] != 0:
                            try:
                                data_aggregated.append(kurtosis(timeseries, nan_policy='omit'))
                            except:
                                data_aggregated.append(0)
                        else:
                            data_aggregated.append(np.nan)
                        data_columns.append(physiology_col + '_kurtosis')
                    if aggregations['polynomial']:
                        x = np.arange(0, timeseries.shape[0])
                        for poly_order in range(1, aggregations['polynomial_order'] + 1):
                            if timeseries.shape[0] != 0:
                                if not timeseries.isnull().all():
                                    timeseries = timeseries.fillna(timeseries.mean())
                                # print(x.shape, data_chunk.shape)
                                    try:
                                        coefficients = list(polynomial.polyfit(x, timeseries, poly_order, full=False))
                                    except:
                                        coefficients = [np.nan] * (poly_order + 1)
                                else:
                                    coefficients = [np.nan] * (poly_order + 1)
                            else:
                                coefficients = [np.nan] * (poly_order + 1)
                            coefficient_columns = []
                            for coeff_n, coeff in enumerate(coefficients):
                                coefficient_columns.append(f'{physiology_col}_poly_fit_{poly_order}_{coeff_n}')

                        data_aggregated += coefficients
                        data_columns += coefficient_columns

                    data_aggregated_patient.append(pd.DataFrame([data_aggregated], columns=data_columns))

                data_aggregated_patient = pd.concat(data_aggregated_patient, axis=1)
                data_aggregated_patient['NUMBER'] = patient_id
                data_aggregated_cv.append(data_aggregated_patient)

            data_aggregated_final[data_set_type].append(pd.concat(data_aggregated_cv, axis=0).set_index('NUMBER'))

    return data_aggregated_final, reducers

    return dataset_final


def check_index(data, column):

    if column in data.columns:
        data = data.set_index(column)

    return data

def convert2static_input(data_X,
                         data_y,
                         targets_column,
                         fillna=False,
                         convert_columnnames=False,
                         vector=False,
                         drop_index=False):

    X = data_X.sort_index()
    y = data_y.sort_index()
    y_index = y.index
    if vector:
        y = y.loc[:, targets_column].values.ravel()
    else:
        y = y.loc[:, targets_column].values.reshape((-1, 1))

    y = pd.DataFrame(y, columns=[targets_column], index=y_index)

    columns = list(X.columns)
    columns_corrected = []

    for column in columns:
        if isinstance(column, str):
            column = column.replace('<', 'lessthan')
            column = column.replace('>', 'greaterthan')
            column = column.replace('=', 'equalto')
        else:
            if convert_columnnames:
                column = str(column)
        columns_corrected.append(column)

    X.columns = columns_corrected

    columns_bool = X.select_dtypes("bool").columns
    X[columns_bool] = X[columns_bool].astype('int')

    if drop_index:
        X = X.reset_index(drop=True)

    return X, y

def ConverRawt2LSTMinput(timeseries_X,
                         timeseries_Y,
                         targets_column,
                         max_time=24,
                         y_pad=True,
                         scale=True,
                         scaler_fit=True,
                         scaler=None,

                         fillna=False):

    timeseries_X = timeseries_X.reset_index(drop=False)
    timeseries_Y = timeseries_Y.reset_index(drop=False)

    timeseries_X = timeseries_X.sort_values(['NUMBER', 'Time Stamp Norm'])
    timeseries_Y = timeseries_Y.sort_values('NUMBER')

    idx = timeseries_X[timeseries_X['Time Stamp Norm'].dt.total_seconds()/3600<max_time].index
    timeseries_X = timeseries_X.loc[idx, :]

    #Make sure the data is alligned by sorting based on patient_id
    # timeseries_Y = timeseries_Y.reset_index(drop=False)
    patient_ids_Y = list(timeseries_Y['NUMBER'].unique())
    timeseries_Y = timeseries_Y.sort_values('NUMBER')

    # timeseries_X = timeseries_X.reset_index(drop=False)
    timeseries_X = timeseries_X[timeseries_X['NUMBER'].isin(patient_ids_Y)]
    timeseries_X = timeseries_X.sort_values(['NUMBER', 'Time Stamp Norm'])
    patient_ids_X = list(timeseries_X['NUMBER'].unique())

    # Filter the patient_ids based on the targets patients_ids to ensure the same patients are used accross all
    # experiments

    if patient_ids_X != patient_ids_Y:
        print('WARNING - The datset contains different patients!')
        print(len(patient_ids_X), len(patient_ids_Y))
        print(patient_ids_X)
        print(patient_ids_Y)

    timeseries_X = timeseries_X.set_index('NUMBER', drop=True)
    timeseries_Y = timeseries_Y.set_index('NUMBER', drop=True)

    if 'Time Stamp Norm' in timeseries_X.columns:
        timeseries_X = timeseries_X.drop('Time Stamp Norm', axis=1)

    if 'Time Stamp' in timeseries_X.columns:
        timeseries_X = timeseries_X.drop('Time Stamp', axis=1)

    if 'DAYS' in timeseries_X.columns:
        timeseries_X = timeseries_X.drop('DAYS', axis=1)

    if 'HOURS' in timeseries_X.columns:
        timeseries_X = timeseries_X.drop('HOURS', axis=1)

    if 'MINUTES' in timeseries_X.columns:
        timeseries_X = timeseries_X.drop('MINUTES', axis=1)

    if 'SECONDS' in timeseries_X.columns:
        timeseries_X = timeseries_X.drop('SECONDS', axis=1)

    if 'chunk_idx' in timeseries_X.columns:
        timeseries_X = timeseries_X.drop('chunk_idx', axis=1)

    timeseries_Y = timeseries_Y[targets_column]

    # print(timeseries_X.shape)

    if fillna:
        #Need to check this is done along the correct axis!
        with pd.option_context("future.no_silent_downcasting", True):
            timeseries_X = timeseries_X.replace({True: 1, False: 0}).infer_objects(copy=False)
            timeseries_X = timeseries_X.replace([np.inf, -np.inf], np.nan).infer_objects(copy=False)
            timeseries_X = timeseries_X.fillna(np.nanmean(timeseries_X)).infer_objects(copy=False)
            timeseries_X = timeseries_X.fillna(0).infer_objects(copy=False)

    # print(timeseries_X.shape)

    if scale:
        timeseries_X_columns = timeseries_X.columns
        timeseries_X_index = timeseries_X.index
        if scaler_fit:
            timeseries_X = scaler.fit_transform(timeseries_X)
            timeseries_X = pd.DataFrame(timeseries_X, columns=timeseries_X_columns, index=timeseries_X_index)
        else:
            timeseries_X = scaler.transform(timeseries_X)
            timeseries_X = pd.DataFrame(timeseries_X, columns=timeseries_X_columns, index=timeseries_X_index)

    n_features = timeseries_X.shape[1]
    n_patients = len(patient_ids_X)
    l_sequences = 0

    for patient_id in patient_ids_X:
        if timeseries_X[timeseries_X.index == patient_id].shape[0] > l_sequences:
            l_sequences = timeseries_X[timeseries_X.index == patient_id].shape[0]

    # Set-up as batch first
    X_data = np.zeros((n_patients, l_sequences, n_features))
    Y_data = np.zeros((n_patients, l_sequences, 1))

    for i, patient_id in enumerate(timeseries_X.index.unique()):
        X_data[i, :timeseries_X[timeseries_X.index==patient_id].shape[0], :] = timeseries_X[timeseries_X.index==patient_id]
        for n in range(l_sequences):
            # print(timeseries_Y[timeseries_Y.index == patient_id].values[0])
            Y_data[i, n, 0] = timeseries_Y[timeseries_Y.index == patient_id].values[0]

    return X_data, Y_data, scaler


def save_model(clf, model_path, n):
    torch.save(clf.state_dict(), path.join(model_path, 'model_' + str(n) + '.pt'))


class Results:

    def __init__(self,
                 model_type,
                 parameters,
                 n_cv,
                 los_target,
                 dataset_type,
                 chunk_size,
                 total_data,
                 debugging=False):

        self.results = {}
        self.results_aggregated = {}
        self.results_best = None
        self.tpr = []
        self.fpr = []
        self.y = []
        self.y_preds = []
        self.y_scores = []
        self.interp_tpr = []
        self.interp_fpr = []
        self.interp_precision = []
        self.interp_recall = []
        self.model_type = model_type
        self.create_results()

        self.parameters = parameters
        self.parameters_outer_folds = {}
        self.n_cv = n_cv
        self.los_target = los_target
        self.dataset_type = dataset_type
        self.chunk_size = chunk_size
        self.total_data = total_data
        self.folder_name = None

        self.debugging=debugging

    def create_results(self,
                       auroc=True,
                       auprc=True,
                       f1=True,
                       precision=True,
                       recall=True):

        if auroc:
            self.results['auroc'] = []

        if auprc:
            self.results['auprc'] = []

        if f1:
            self.results['f1'] = []

        if precision:
            self.results['precision'] = []

        if recall:
            self.results['recall'] = []


    def evaluate_model(self, clf, dataloader, maximise='auroc'):
        y_score, y_final = clf.predict_proba(dataloader)
        y_pred, _ = clf.predict(dataloader)

        interp_fpr = np.linspace(0, 1, 100)
        interp_recall = np.linspace(0, 1, 100)
        fpr, tpr, thresholds = roc_curve(y_final, y_score[:, 1], pos_label=1)
        precision_pr, recall_pr, thresholds_pr = precision_recall_curve(y_final, y_score[:, 1], pos_label=1)
        precision_pr = np.flip(precision_pr)
        recall_pr = np.flip(recall_pr)
        thresholds_pr = np.flip(thresholds_pr)

        self.fpr.append(fpr)
        self.tpr.append(tpr)
        self.y.append(y_final)
        self.y_scores.append(y_score)
        self.y_preds.append(y_pred)
        self.results['precision'].append(precision_score(y_final, y_pred, zero_division=np.nan))
        self.results['recall'].append(recall_score(y_final, y_pred))
        self.results['auroc'].append(roc_auc_score(y_final, y_score[:, 1], average='weighted'))
        # self.results['auprc'].append(average_precision_score(y_final, y_score[:, 1], average='weighted'))
        self.results['auprc'].append(auc(recall_pr, precision_pr))

        interp_tpr = np.interp(interp_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        self.interp_tpr.append(interp_tpr)
        self.interp_fpr.append(interp_fpr)

        interp_precision = np.interp(interp_recall, recall_pr, precision_pr)

        self.interp_recall.append(interp_recall)
        self.interp_precision.append(interp_precision)

        self.results['f1'].append(f1_score(y_final, y_pred, pos_label=1))

        return self.results


    def evaluate_model_static(self, clf, data_X, data_y, maximise='auroc', n_cv=None):
        '''
        Method is used to calulate the performance of a model against a given data set. This method contains no method
        of aggregating results. This purely calculates the performance metrics of a model against a set of data!
        @param clf: Classifier object conforming to the Scikit-learn standard.
        @param data_X: DataFrame containing required scaled prediction data.
        @param data_y: DataFrame containing the ground truth values.
        @param maximise: Not used
        @return:
        '''

        if self.debugging:
            print('evaluate_model_static original data:')
            print(data_X)
            print(data_y)

        if hasattr(clf, 'model_type'):
            # print('entered')
            if clf.model_type == 'heirarchical':
                y_score = clf.predict_proba(data_X, n_cv=n_cv)
                y_pred = clf.predict(data_X, n_cv=n_cv)
        else:
            # Make the predictions from the dataset
            y_score = clf.predict_proba(data_X)
            y_pred = clf.predict(data_X)

        interp_fpr = np.linspace(0, 1, 100)
        interp_recall = np.linspace(0, 1, 100)
        fpr, tpr, thresholds = roc_curve(data_y, y_score[:, 1], pos_label=1)
        precision_pr, recall_pr, thresholds_pr = precision_recall_curve(data_y, y_score[:, 1], pos_label=1)
        precision_pr = np.flip(precision_pr)
        recall_pr = np.flip(recall_pr)
        # thresholds_pr = np.flip(thresholds_pr)

        self.fpr.append(fpr)
        self.tpr.append(tpr)
        self.y.append(data_y)
        self.y_scores.append(y_score)
        self.y_preds.append(y_pred)
        self.results['precision'].append(precision_score(data_y, y_pred, zero_division=np.nan))
        self.results['recall'].append(recall_score(data_y, y_pred))
        self.results['auroc'].append(roc_auc_score(data_y, y_score[:, 1]))
        self.results['auprc'].append(auc(recall_pr, precision_pr))

        interp_tpr = np.interp(interp_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        self.interp_tpr.append(interp_tpr)
        self.interp_fpr.append(interp_fpr)

        interp_precision = np.interp(interp_recall, recall_pr, precision_pr)

        self.interp_recall.append(interp_recall)
        self.interp_precision.append(interp_precision)

        self.results['f1'].append(f1_score(data_y, y_pred, pos_label=1))

        if self.debugging:
            print('evaluate_model_static AUROC:')
            print(self.results['auroc'])

        return self.results


    def aggregate_results(self):
        '''
        Calculates the aggregates of each of the performance metrics, including the mean, standard deviation and the
        standard error.
        @return:
        '''

        for key in self.results.keys():
            if self.debugging:
                print('aggregate_results results:')
                print(key)
                print(self.results[key])
            try:
                self.results_aggregated[key] = {'mean': np.nanmean(self.results[key]),
                                                'std': np.nanstd(self.results[key]),
                                                'ste': np.nanstd(self.results[key]) / len(self.results[key])}
            except:
                self.results_aggregated[key] = {'mean': 0,
                                                'std': 0,
                                                'ste': 0}

            if self.debugging:
                print('aggregate_results agregated:')
                print(self.results_aggregated[key])

        return self.results_aggregated

    def check_update_best(self, maximise='auroc'):

        update_best = False

        if self.results_best is not None:
            if self.results_aggregated[maximise]['mean'] > self.results_best[maximise]['mean']:
                update_best = True
            else:
                update_best = False
        else:
            update_best = False

        return update_best

    def update_best(self, results_path, n_cv=10, maximise='auroc', data_type='validation', update=False):



        if update:
            self.results_best = deepcopy(self.results_aggregated)
            self.results_best['y'] = deepcopy(self.y)
            self.results_best['y_scores'] = deepcopy(self.y_scores)
            self.results_best['y_preds'] = deepcopy(self.y_preds)
            self.results_best['tprs'] = deepcopy(self.tpr)
            self.results_best['fprs'] = deepcopy(self.fpr)
            self.results_best['tprs_interp'] = deepcopy(self.interp_tpr)
            self.results_best['fprs_interp'] = deepcopy(self.interp_fpr)
            self.results_best['precision_interp'] = deepcopy(self.interp_precision)
            self.results_best['recall_interp'] = deepcopy(self.interp_recall)
            self.results_best['auroc'] = deepcopy(self.results_aggregated['auroc'])
            self.results_best['auprc'] = deepcopy(self.results_aggregated['auprc'])
            self.results_best['f1'] = deepcopy(self.results_aggregated['f1'])
            self.results_best['precision'] = deepcopy(self.results_aggregated['precision'])
            self.results_best['recall'] = deepcopy(self.results_aggregated['recall'])
            self.plotting(results_path=results_path, n_cv=n_cv, data_type=data_type)

    def plotting(self, results_path, data_type='validation', n_cv=10):

        results_path_final = path.join(results_path, data_type)

        if not self.check_folder_exists(results_path_final):
            os.mkdir(results_path_final)

        fig, ax = plt.subplots(figsize=(6, 6))

        for fold in range(n_cv):
            viz = RocCurveDisplay.from_predictions(
                y_true=self.results_best['y'][fold],
                y_pred=self.results_best['y_scores'][fold][:, 1],
                name=f"ROC fold {fold}",
                alpha=0.3,
                lw=1,
                ax=ax,
            )

        ax.plot([0, 1], [0, 1], "k--", label="chance level (AUC = 0.5)")

        mean_tpr = np.mean(self.results_best['tprs_interp'], axis=0)
        mean_fpr = np.mean(self.results_best['fprs_interp'], axis=0)

        # mean_tpr[-1] = 1.0
        mean_auc = auc(mean_fpr, mean_tpr)
        std_auc = self.results_best['auroc']['std']
        ax.plot(
            mean_fpr,
            mean_tpr,
            color="b",
            label=r"Mean ROC (AUC = %0.2f $\pm$ %0.2f)" % (mean_auc, std_auc),
            lw=2,
            alpha=0.8,
        )

        std_tpr = np.std(self.results_best['tprs_interp'], axis=0)
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
        ax.fill_between(
            mean_fpr,
            tprs_lower,
            tprs_upper,
            color="grey",
            alpha=0.2,
            label=r"$\pm$ 1 std. dev.",
        )

        ax.set(
            xlim=[-0.05, 1.05],
            ylim=[-0.05, 1.05],
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=self.model_type + " Classifier"
        )
        ax.axis("square")
        ax.legend(loc="lower right", prop={'size': 6})

        plt.grid()
        fig.savefig(path.join(results_path_final, 'ROCcurve_all.png'), bbox_inches='tight', dpi=300)
        plt.close()

        fig, ax = plt.subplots(figsize=(6, 6))

        ax.plot([0, 1], [0, 1], "k--", label="chance level (AUC = 0.5)")

        ax.plot(
            mean_fpr,
            mean_tpr,
            color="b",
            label=r"Mean ROC (AUC = %0.2f $\pm$ %0.2f)" % (mean_auc, std_auc),
            lw=2,
            alpha=0.8,
        )

        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
        ax.fill_between(
            mean_fpr,
            tprs_lower,
            tprs_upper,
            color="grey",
            alpha=0.2,
            label=r"$\pm$ 1 std. dev.",
        )

        ax.set(
            xlim=[-0.05, 1.05],
            ylim=[-0.05, 1.05],
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=self.model_type + " Classifier"
        )
        ax.axis("square")
        ax.legend(loc="lower right", prop={'size': 6})

        plt.grid()
        fig.savefig(path.join(results_path_final, 'ROCcurve_mean.png'), bbox_inches='tight', dpi=300)
        plt.close()

        # Total precision recall curve
        fig, ax = plt.subplots(figsize=(6, 6))

        for fold in range(n_cv):
            viz = PrecisionRecallDisplay.from_predictions(
                y_true=np.squeeze(self.results_best['y'][fold]),
                y_pred=self.results_best['y_scores'][fold][:, 1],
                name=f"ROC fold {fold}",
                alpha=0.3,
                lw=1,
                ax=ax,
            )

        ax.plot([0, 1], [0.5, 0.5], "k--", label="chance level (AUC = 0.5)")

        mean_recall = np.mean(self.results_best['recall_interp'], axis=0)
        mean_precision = np.mean(self.results_best['precision_interp'], axis=0)

        # mean_tpr[-1] = 1.0
        mean_pr = auc(mean_recall, mean_precision)
        std_pr = self.results_best['auprc']['std']
        ax.plot(
            mean_recall,
            mean_precision,
            color="b",
            label=r"Mean ROC (AUC = %0.2f $\pm$ %0.2f)" % (mean_pr, std_pr),
            lw=2,
            alpha=0.8,
        )

        std_precision = np.std(self.results_best['precision_interp'], axis=0)
        precision_upper = np.minimum(mean_precision + std_precision, 1)
        precision_lower = np.maximum(mean_precision - std_precision, 0)
        ax.fill_between(
            mean_recall,
            precision_lower,
            precision_upper,
            color="grey",
            alpha=0.2,
            label=r"$\pm$ 1 std. dev.",
        )

        ax.set(
            xlim=[-0.05, 1.05],
            ylim=[-0.05, 1.05],
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=self.model_type + " Classifier"
        )
        ax.axis("square")
        ax.legend(loc="lower right", prop={'size': 6})

        plt.grid()
        fig.savefig(path.join(results_path_final, 'PRcurve_all.png'), bbox_inches='tight', dpi=300)
        plt.close()

        # Mean precision recall plot
        fig, ax = plt.subplots(figsize=(6, 6))

        mean_recall = np.mean(self.results_best['recall_interp'], axis=0)
        mean_precision = np.mean(self.results_best['precision_interp'], axis=0)

        mean_pr = auc(mean_recall, mean_precision)
        std_pr = self.results_best['auprc']['std']

        ax.plot([0, 1], [0.5, 0.5], "k--", label="chance level (AUC = 0.5)")

        ax.plot(
            mean_recall,
            mean_precision,
            color="b",
            label=r"Mean ROC (AUC = %0.2f $\pm$ %0.2f)" % (mean_pr, std_pr),
            lw=2,
            alpha=0.8,
        )

        std_precision = np.std(self.results_best['precision_interp'], axis=0)
        precision_upper = np.minimum(mean_precision + std_precision, 1)
        precision_lower = np.maximum(mean_precision - std_precision, 0)
        ax.fill_between(
            mean_recall,
            precision_lower,
            precision_upper,
            color="grey",
            alpha=0.2,
            label=r"$\pm$ 1 std. dev.",
        )

        ax.set(
            xlim=[-0.05, 1.05],
            ylim=[-0.05, 1.05],
            xlabel="Recall",
            ylabel="Precision",
            title=self.model_type + " Classifier"
        )
        ax.axis("square")
        ax.legend(loc="lower right", prop={'size': 6})

        plt.grid()
        fig.savefig(path.join(results_path_final, 'PRcurve_mean.png'), bbox_inches='tight', dpi=300)
        plt.close()

        # # y_validation_all = pd.concat(y_validation_best, axis=0).reset_index(drop=True)
        # print(self.results_best['y'][0].shape, self.results_best['y_preds'][0].shape)
        if len(self.results_best['y'][0].shape) > 1:
            y_validation_all = np.vstack(self.results_best['y'])
        else:
            y_validation_all = np.hstack(self.results_best['y'])

        if len(self.results_best['y_preds'][0].shape) > 1:
            y_pred_all = np.vstack(self.results_best['y_preds'])
        else:
            y_pred_all = np.hstack(self.results_best['y_preds'])

        fig2, ax2 = plt.subplots(figsize=(6, 6))

        cm_display = ConfusionMatrixDisplay.from_predictions(y_true=y_validation_all, y_pred=y_pred_all,
                                                             display_labels=[f'<={self.los_target} days', f'>{self.los_target} days'], normalize='true',
                                                             ax=ax2)
        ax2.set(
            title=self.model_type + " Classifier"
        )

        # cm_display.plot()
        fig2.savefig(path.join(results_path_final, 'ConfusionMatrix.png'), bbox_inches='tight', dpi=300)
        plt.close()

    def save_results(self, path_save, aggregated=True, filename='results.csv'):

        file_exists = self.check_file_exists(path_folder=path_save, filename=filename)

        if aggregated:
            results = pd.DataFrame.from_dict(self.results_aggregated)
            results_list = []
            for i in range(results.shape[0]):
                results_temp = results.iloc[i, :].to_frame().T.reset_index(drop=True)
                results_list.append(results_temp.add_suffix('_' + results.index[i]))
        else:
            pass

        results = pd.concat(results_list, axis=1)
        # print(self.parameters)
        parameters = pd.DataFrame.from_dict(self.parameters)

        results = pd.concat([results, parameters], axis=1)
        results['n_folds'] = self.n_cv
        results['model_type'] = self.model_type
        results['los_target'] = self.los_target
        results['dataset_type'] = self.dataset_type
        results['chunk_size'] = self.chunk_size
        results['total_data'] = self.total_data
        results['los_target'] = self.los_target

        if self.folder_name is not None:
            results['folder_name'] = self.folder_name

        if file_exists:
            current_results = self.load_results(path_load=path_save, filename=filename)
            n_experiment = current_results.shape[0] + 1
            results['n_experiment'] = n_experiment
            results = pd.concat([current_results, results], axis=0).reset_index(drop=True)
        else:
            n_experiment = 1
            results['n_experiment'] = n_experiment

        results = results.sort_values('n_experiment')
        results.to_csv(path.join(path_save, filename), index=False)

    def load_results(self, path_load, filename='results.csv'):
        return pd.read_csv(path.join(path_load, filename))

    def check_file_exists(self, path_folder, filename='results.csv'):
        return path.exists(path.join(path_folder, filename))

    def check_folder_exists(self, path_folder):
        return path.isdir(path_folder)

    def set_foldername(self, folder_path):
        '''
        Sets the folder path for saving the model results.
        @param folder_path:
        @return:
        '''
        folder_path = os.path.normpath(folder_path)
        self.folder_name = folder_path.split(os.sep)[-1]

    def update_parameters(self, parameters):
        '''
        Updates the parameters used in the model for generating the results.
        @param parameters:
        @return:
        '''
        self.parameters = parameters

    def update_parameters_outerfolds(self, parameters, cv):
        '''
        Stored the model parameters for each given cv fold. Note this is normally used for nested cross-validation where
        the model parameters are different between folds.
        @param parameters: Parameters used within the fold
        @param cv: Cross validation fold to identify the parameters
        @return:
        '''
        self.parameters_outer_folds[cv] = parameters

    def save_model(self,
                   clfs,
                   models_folder,
                   results_path,
                   results_filename,
                   model_type,
                   dataset_type,
                   fitting_type,
                   criteria='auroc',
                   option='best'):

        if option == 'best':
            results = self.load_results(results_path, results_filename)
            results_filtered = results[(results['model_type']==model_type) & (results['dataset_type']==dataset_type)]
            if results_filtered[results_filtered['folder_name']==self.folder_name][criteria].values[0] == results_filtered[criteria].max():
                save = True
            else:
                save = False

        else:
            save = True

        if save:
            if model_type == 'LSTM':
                for n, clf in enumerate(clfs):
                    torch.save(clf.state_dict(), path.join(models_folder, f'model_{fitting_type}' + str(n) + '.pt'))
            if model_type == 'XGBoost':
                for n, clf in enumerate(clfs):
                    # print(clf)
                    clf.save_model(path.join(models_folder, f'model_{fitting_type}' + str(n)))
            if model_type == 'SVM':
                pass

class Experiments:

    def __init__(self, n_experiments=10, seed=42):

        self.n_experiments = n_experiments
        self.seed = seed
        self.hyper_params = {}
        self.experiments = {}
        self.search_type = None

    def add_hyperparameter(self,
                           name,
                           low=None,
                           high=None,
                           values=None,
                           n_levels=None,
                           param_type=None):

        if n_levels is None:
            n_levels = len(values)
        self.hyper_params[name] = {'low': low,
                                   'high': high,
                                   'values': values,
                                   'n_levels': n_levels,
                                   'param_type': param_type}

    def generate_experiments(self, search_type='random'):

        self.search_type = search_type
        np.random.seed(self.seed)

        if search_type == 'random':
            for hyper_param in self.hyper_params.keys():

                if self.hyper_params[hyper_param]['param_type'] == 'float':
                    hyper_param_values = np.random.uniform(low=self.hyper_params[hyper_param]['low'],
                                                                          high=self.hyper_params[hyper_param]['high'],
                                                                          size=self.n_experiments)
                elif self.hyper_params[hyper_param]['param_type'] == 'exp':
                    hyper_param_values = np.random.uniform(low=self.hyper_params[hyper_param]['low'],
                                                                          high=self.hyper_params[hyper_param]['high'],
                                                                          size=self.n_experiments)

                    for i in range(hyper_param_values.shape[0]):
                        hyper_param_values[i] = 10**hyper_param_values[i]

                elif self.hyper_params[hyper_param]['param_type'] == 'int':
                    hyper_param_values = np.random.randint(low=self.hyper_params[hyper_param]['low'],
                                                           high=self.hyper_params[hyper_param]['high'] + 1,
                                                           size=self.n_experiments)

                elif self.hyper_params[hyper_param]['param_type'] == 'values':
                    hyper_param_values_int = np.random.randint(low=0,
                                                               high=len(self.hyper_params[hyper_param]['values']),
                                                               size=self.n_experiments)

                    hyper_param_values = []
                    for i in range(hyper_param_values_int.shape[0]):
                        hyper_param_values.append(self.hyper_params[hyper_param]['values'][hyper_param_values_int[i]])

                self.experiments[hyper_param] = hyper_param_values

        elif search_type == 'grid':

            n_experiments = 0
            levels = []
            level_keys = []
            for hyper_param in self.hyper_params.keys():
                level_keys.append(hyper_param)
                self.experiments[hyper_param] = []
                if self.hyper_params[hyper_param]['param_type'] == 'values':
                    if n_experiments == 0:
                        n_experiments += self.hyper_params[hyper_param]['n_levels']
                    else:
                        n_experiments *= self.hyper_params[hyper_param]['n_levels']
                    levels.append(self.hyper_params[hyper_param]['values'])
                    # self.experiments[hyper_param] = self.hyper_params[hyper_param]['values']
                else:
                    n_experiments += self.hyper_params[hyper_param]['n_levels']
                    current_level = []
                    diff = (self.hyper_params[hyper_param]['high'] - self.hyper_params[hyper_param]['low']) / (self.hyper_params[hyper_param]['n_levels'] - 1)
                    for i in range(self.hyper_params[hyper_param]['n_levels']):
                        if self.hyper_params[hyper_param]['param_type'] == 'exp':
                            current_level.append(10**(self.hyper_params[hyper_param]['low'] + (i*diff)))
                        elif self.hyper_params[hyper_param]['param_type'] == 'int':
                            current_level.append(int(np.round((self.hyper_params[hyper_param]['low'] + (i * diff)))))
                        else:
                            current_level.append(self.hyper_params[hyper_param]['low'] + (i*diff))
                    # self.experiments[hyper_param] = current_level
                    levels.append(current_level)
                    if n_experiments == 0:
                        n_experiments += len(current_level)
                    else:
                        n_experiments *= len(current_level)

            outputs = itertools.product(*levels)
            for experiment in outputs:
                for i, hyper_param in enumerate(level_keys):
                    self.experiments[hyper_param].append(experiment[i])
            self.n_experiments = len(self.experiments[list(self.experiments.keys())[0]])

    def generate_parameters(self, n):

        parameters = {}
        # print(self.experiments)
        for hyper_param in self.hyper_params.keys():
            # print(hyper_param, len(self.experiments[hyper_param]))
            parameters[hyper_param] = [self.experiments[hyper_param][n]]

        return parameters

    def generate_parameters_sklearn(self, n):

        parameters = {}
        for hyper_param in self.hyper_params.keys():
            if type(self.experiments[hyper_param][n]) == np.int64:
                parameters[hyper_param] = int(self.experiments[hyper_param][n])
            elif type(self.experiments[hyper_param][n]) == np.float64:
                parameters[hyper_param] = float(self.experiments[hyper_param][n])
            else:
                parameters[hyper_param] = self.experiments[hyper_param][n]

        if 'medical_dim_reduction' in parameters.keys():
            del parameters['medical_dim_reduction']
        if 'demographic_dim_reduction' in parameters.keys():
            del parameters['demographic_dim_reduction']
        if 'panel_dim_reduction' in parameters.keys():
            del parameters['panel_dim_reduction']
        if 'imputed' in parameters.keys():
            del parameters['imputed']
        if 'aggregation_freq' in parameters.keys():
            del parameters['aggregation_freq']
        if 'mining_frequency' in parameters.keys():
            del parameters['mining_frequency']
        if 'n_clusters' in parameters.keys():
            del parameters['n_clusters']

        return parameters


def process_demographic_static(demographic_data,
                               onehot_encode=False):

    demographic_data = assign_center(demographic_data)
    demographic_data = assign_age_category(demographic_data)
    demographic_data = assign_gcs_category(demographic_data)

    # Onehot encode the demographic
    onehot_cols = ['SEX', 'EYE', 'VERBAL', 'MOTOR', 'GCSCAT', 'PUPIL_REACT', 'AGECAT']

    if onehot_encode:
        demographic_data_onehot = demographic_data.copy()
        demographic_data_onehot = pd.get_dummies(demographic_data_onehot, columns=onehot_cols)

    demographic_cols = ['SEX_Female', 'SEX_Male', 'EYE_1.0',
                        'EYE_2.0', 'EYE_3.0', 'EYE_4.0', 'VERBAL_1.0', 'VERBAL_2.0',
                        'VERBAL_3.0', 'VERBAL_4.0', 'VERBAL_5.0', 'VERBAL_6.0', 'MOTOR_1.0',
                        'MOTOR_2.0', 'MOTOR_3.0', 'MOTOR_4.0', 'MOTOR_5.0', 'MOTOR_6.0',
                        'GCSCAT_GCS <= 8', 'GCSCAT_GCS 9-12', 'GCSCAT_GCS >= 13',
                        'PUPIL_REACT_Both equal and reacting',
                        'PUPIL_REACT_Neither reacting', 'PUPIL_REACT_One reacting',
                        'PUPIL_REACT_Unequal and reacting',
                        'PUPIL_REACT_both equal and reacting',
                        'PUPIL_REACT_local factors affecting assessment', 'AGECAT_0-4 years',
                        'AGECAT_5-12 years', 'AGECAT_>=13 years', 'NUMBER']


    demographic_data = demographic_data_onehot[demographic_cols]

    return demographic_data


def join_datasets(datasets, join_on='NUMBER'):

    joined_data = datasets.pop(0)
    joined_data = joined_data.set_index(join_on)

    for dataset in datasets:
        dataset = dataset.set_index(join_on)
        joined_data = joined_data.merge(dataset, left_index=True, right_index=True)

    return joined_data


def split_list(a_list, n_split):
    n_split = int(n_split)
    return a_list[:n_split], a_list[n_split:]

def recombine_split_data(data, data_type, dim_reduction='full', indexer=0):
    datasets = []
    datasets.append(data[data_type]['train'][dim_reduction][indexer])
    datasets.append(data[data_type]['validation'][dim_reduction][indexer])
    datasets.append(data[data_type]['test'][dim_reduction][indexer])

    return pd.concat(datasets, axis=0)

def create_stratified_sample(data, split_fraction, target_column):

    class_1_data = data[data[target_column] == 0]
    class_2_data = data[data[target_column] == 1]

    class_1_index = list(class_1_data.index)
    class_2_index = list(class_2_data.index)

    split_1 = class_1_index[:int(np.floor(len(class_1_index)*split_fraction))] + class_2_index[:int(np.floor(len(class_2_index) * split_fraction))]
    split_2 = class_1_index[int(np.floor(len(class_1_index) * split_fraction)):] + class_2_index[int(np.floor(len(class_2_index) * split_fraction)):]

    return split_1, split_2

def create_stratified_cv(data, target_column, cv, n_cv, shuffle=True, seed=10):

    if shuffle:
        data = data.sample(frac=1, random_state=seed)

    class_1_data = data[data[target_column] == 0]
    class_2_data = data[data[target_column] == 1]

    n_val_class_1 = int(np.round(len(class_1_data) / n_cv))
    n_val_class_2 = int(np.round(len(class_2_data) / n_cv))

    class_1_index = list(class_1_data.index)
    class_2_index = list(class_2_data.index)

    # First define the stratified validation split
    split_2 = class_1_index[cv*n_val_class_1:(cv+1)*n_val_class_1] + class_2_index[cv*n_val_class_2:(cv+1)*n_val_class_2]
    # The trianing split is then nothing in the validation split
    split_1 = list(set(class_1_index + class_2_index) - set(split_2))

    return split_1, split_2

def remove_duplicates(data):

    unique_ids = list(data['NUMBER'].unique())
    data_list = []

    for unique_id in unique_ids:
        data_filt = data[data['NUMBER']==unique_id].iloc[[0], :]
        data_list.append(data_filt)

    return pd.concat(data_list, axis=0).reset_index(drop=True)

class DimensionalityReduction:

    def __init__(self, technique):

        self.technique = technique
        self.fitted = None
        self. model = None

    def fit(self, data, n_components=2, random_state=42):
        if self.technique == 'NNMF':
            self.model = NMF(n_components=n_components, init='random', random_state=random_state, max_iter=20000)
        elif self.technique == 'SVD':
            self.model = TruncatedSVD(n_components=n_components, n_iter=100, random_state=random_state)
        elif self.technique == 'PCA':
            self.model = PCA(n_components=n_components, random_state=random_state)
        elif self.technique == 'UMAP':
            self.model = umap.UMAP(n_components=n_components, n_neighbors=25, min_dist=0.1, random_state=random_state)
        self.model.fit(data)

    def transform(self, data):

        if self.technique == 'NNMF':
            W = self.model.transform(data)
            H = self.model.components_
            data_reduced = (W, H)
        elif self.technique == 'SVD' or self.technique == 'PCA' or self.technique == 'UMAP':
            data_reduced = self.model.transform(data)

        return data_reduced

    def fit_transform(self, data, n_components=2, random_state=42):

        self.fit(data=data, n_components=n_components, random_state=random_state)
        data_reduced = self.transform(data)

        return data_reduced



