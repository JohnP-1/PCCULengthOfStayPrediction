import sys

# adding Folder_2 to the system path
sys.path.insert(0, '')

import os

import pandas as pd
import random
from DataLoader import *
from helper_functions import *
from time import time
from os import path
from FeatureExtractor import FeatureExtractor


seed = 10000
# random.seed(seed)
np.random.seed(seed)


############# Load the cleaned datasets #########################
time_chunk_size_list = [48, 24, 12, 8, 4, 2, 1]
# time_chunk_size_list = [1, 2, 3, 4, 6, 8, 12, 24, 48]
# time_chunk_size_list = [48, 24]
max_time = 48
# imputed_list = [True, False]
imputed_list = [True]
time_column = 'HOURS'

for imputed in imputed_list:
    if imputed:
        data_path_physiology = ''
    else:
        data_path_physiology = ''
    data_path_demographics = ''
    data_save_path_orig = ''

    for time_chunk_size in time_chunk_size_list:
        save_folder_name = f'DATASET_panel_TOTALDATA_{max_time}hrs_CHUNKSIZE_{time_chunk_size}hrs_IMPUTED_{imputed}_LOSCUTOFF_{1}_SMOOTHING_{False}'
        data_save_path = path.join(data_save_path_orig, save_folder_name)

        try:
            os.mkdir(data_save_path)
        except:
            print('File already exists')

        demographic_data = load_demographic_data(filepath=data_path_demographics, filename='Demographic.xlsx').reset_index(
            drop=True)

        data = load_selection_data(demographic_data, filepath=data_path_physiology)
        patient_ids = data['NUMBER'].unique()

        data = data[data['NUMBER'].isin(patient_ids)]
        demographic_data = demographic_data[demographic_data['NUMBER'].isin(patient_ids)]

        ############# Parameters #########################


        # The size of the chunks to include in the analysis
        # time_chunk_size = 2
        # The number of chunks to use in the analysis.
        n_chunks_analysis = int(max_time / time_chunk_size)

        print(f'Processing imputed={imputed}, time_chunk_size={time_chunk_size}, n_chunks={n_chunks_analysis}')


        columns = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']
        static_columns = ['Time Stamp', 'NUMBER', 'Time Stamp Norm', 'SECONDS', 'MINUTES', 'HOURS', 'DAYS', 'Missing']

        data = data[columns+static_columns]

        FeatureExtractorObj = FeatureExtractor()

        FeatureExtractorObj.process_data(data_physiology=data,
                                         data_demographic=demographic_data,
                                         feature_columns=columns,
                                         generate_features=True,
                                         generate_medical_features=False,
                                         time_column='HOURS',
                                         los_cutoff=0,
                                         time_chunk_size=time_chunk_size,
                                         n_chunks=n_chunks_analysis,
                                         impute=True,
                                         include_all=False,
                                         smoothing=True,
                                         save_path=data_save_path,
                                         save=True)

        # data_auto_extracted.to_csv(path.join(data_save_path, 'data_auto_extracted.csv'), index=False)
        # data_targets.to_csv(path.join(data_save_path, 'targets.csv'), index=False)