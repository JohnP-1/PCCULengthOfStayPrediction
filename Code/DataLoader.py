import pandas as pd
import os.path as path
import numpy as np
import os
from pandas.api.types import is_string_dtype

def load_demographic_data(filepath, filename, save=False):

    retro_pilot_data = pd.read_excel(path.join(filepath, filename), sheet_name='Retro_Pilot')
    retro_pilot_data['study'] = 'Retro Pilot'
    # Fix Pupil reaction codes and descriptions accross studies
    retro_pilot_data['PUPIL_REACT_CODE'] = retro_pilot_data['PUPIL_REACT'].copy()
    retro_pilot_data['PUPIL_REACT'] = retro_pilot_data['PUPIL_REACT'].astype('object')
    retro_pilot_data.loc[retro_pilot_data[retro_pilot_data['PUPIL_REACT_CODE']==1].index, 'PUPIL_REACT'] = 'Both equal and reacting'
    retro_pilot_data.loc[retro_pilot_data[retro_pilot_data['PUPIL_REACT_CODE']==2].index, 'PUPIL_REACT'] = 'Unequal and reacting'
    retro_pilot_data.loc[retro_pilot_data[retro_pilot_data['PUPIL_REACT_CODE']==3].index, 'PUPIL_REACT'] = 'One reacting'
    retro_pilot_data.loc[retro_pilot_data[retro_pilot_data['PUPIL_REACT_CODE']==4].index, 'PUPIL_REACT'] = 'Neither reacting'
    retro_pilot_data.loc[retro_pilot_data[retro_pilot_data['PUPIL_REACT_CODE']==5].index, 'PUPIL_REACT'] = 'local factors affecting assessment'
    #Fix incosistent labels accross different studies
    retro_pilot_data.loc[retro_pilot_data[retro_pilot_data['SEX']=='M'].index, 'SEX'] = 'Male'
    retro_pilot_data.loc[retro_pilot_data[retro_pilot_data['SEX']=='F'].index, 'SEX'] = 'Female'

    retro_pilot_data.loc[retro_pilot_data[retro_pilot_data['PUPIL_REACT_CODE']==5].index, 'PUPIL_REACT'] = 'local factors affecting assessment'
    prospective_data = pd.read_excel(path.join(filepath, filename), sheet_name='Prospective')
    prospective_data['study'] = 'Prospective'

    final_data = pd.concat([retro_pilot_data, prospective_data], axis=0)

    ### Process the data to same form

    final_data['AGEYR'] = np.floor(final_data['AGEYR']).astype(np.int64)

    if save:
        final_data.to_csv(path.join(filepath, 'Demographics_combined.csv'), index=False)

    return final_data

def filter_demographics(attribute_filter, demographic_data):
    '''

    :param attribute_filter:
    :param demographic_data:
    :return:
    '''

    filtered_data = demographic_data.copy()

    for attribute in attribute_filter.keys():
        filtered_data = filtered_data[filtered_data[attribute].isin(attribute_filter[attribute])]

    return filtered_data.reset_index(drop=True)

def process_data(demographic_data,
                 filepath_load,
                 filepath_save,
                 save=True):

    all_files = os.listdir(filepath_load)
    target_ids = demographic_data['NUMBER'].to_list()

    for i, target_id in enumerate(target_ids):
        print(f'Processing {target_id}, which is file {i+1} of {len(target_ids)}')
        file_found = False
        if target_id + '.csv' in all_files:
            data = pd.read_csv(path.join(filepath_load, target_id + '.csv'), sep=',', low_memory=False)
            file_found = True
        elif target_id + '.ASC' in all_files:
            data = pd.read_csv(path.join(filepath_load, target_id + '.ASC'), sep=',', low_memory=False)
            if data.shape[1] <= 1:
                data = pd.read_csv(path.join(filepath_load, target_id + '.ASC'), sep='  ', low_memory=False)
            file_found = True
        if file_found:
            if 'Timestamp' in data.columns:
                data['Time Stamp'] = data['Timestamp']
                data = data.drop(['Timestamp'], axis=1)
            data['Time Stamp'] = pd.to_datetime(data['Time Stamp'],  infer_datetime_format=True)
            data['NUMBER'] = target_id


        rob_validated = demographic_data.loc[demographic_data[demographic_data['NUMBER']==target_id].index, 'NURSE_VS_ROBDP_Validated'].values[0]
        target_columns_measurements = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']
        target_columns_timestamp = ['Time Stamp']
        final_columns = [] + target_columns_timestamp

        if rob_validated == 'ROB_NP':
            for column in target_columns_measurements:
                if column in data.columns:
                    data.loc[data[data[column+'_invalid']==True].index, column] = pd.NA
                    final_columns.append(column)

        else:
            for column in target_columns_measurements:
                if column in data.columns:
                    if is_string_dtype(data[column]):
                        data[column] = data[column].astype(str)
                        mask = data.loc[data[column].str.contains("\[", case=True, na=False)].index
                        data.loc[mask, column] = '-1000'
                        mask = data.loc[data[column].str.contains("]", case=True, na=False)].index
                        data.loc[mask, column] = '-1000'
                        mask = data.loc[data[column].str.contains("nan", case=True, na=False)].index
                        data.loc[mask, column] = '-1000'
                        data[column] = pd.to_numeric(data[column], errors='ignore', downcast='unsigned')
                        data.loc[data[data[column]==-1000].index, column] = pd.NA
                    final_columns.append(column)

        data = data.loc[:, final_columns]

        if save:
            data.to_csv(path.join(filepath_save, target_id + '.csv'), index=False)


def load_individual_data(target_id, filepath):

    try:
        data = pd.read_csv(path.join(filepath, target_id + '.csv'), low_memory=False)
        data['Time Stamp'] = pd.to_datetime(data['Time Stamp'])
        return data
    except:
        print(f'{target_id} not found ...')
        return None

def load_selection_data(demographic_data, filepath, verbosity=True):

    target_ids = list(demographic_data['NUMBER'].unique())
    target_ids.sort()
    data = []

    for target_id in target_ids:
        file_found = False
        try:
            data_temp = pd.read_csv(path.join(filepath, target_id + '.csv'), low_memory=False)
            file_found = True
        except:
            if verbosity:
                print(f'Subject {target_id} not found')
            else:
                pass
        if file_found:
            data_temp['NUMBER'] = target_id
            data_temp['Time Stamp'] = pd.to_datetime(data_temp['Time Stamp'])
            data_temp['Time Stamp Norm'] = data_temp['Time Stamp'] - data_temp['Time Stamp'].iloc[0]
            data_temp['SECONDS'] = data_temp['Time Stamp Norm'].dt.total_seconds()
            data_temp['MINUTES'] = data_temp['SECONDS'] / 60
            data_temp['HOURS'] = data_temp['SECONDS'] / 3600
            data_temp['DAYS'] = data_temp['SECONDS'] / (3600*24)
            data.append(data_temp)
    data = pd.concat(data, axis=0, ignore_index=True)
    data = data.reset_index(drop=True)
    # data = data.sort_values(['NUMBER', 'Time Stamp']).reset_index(drop=True)

    return data
