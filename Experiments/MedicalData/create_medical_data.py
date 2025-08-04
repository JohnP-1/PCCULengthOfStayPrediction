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
import warnings

warnings.simplefilter('ignore', np.RankWarning)
warnings.filterwarnings('ignore')

seed = 10000
# random.seed(seed)
np.random.seed(seed)

############# Load the cleaned datasets #########################
time_chunk_size_list = [48, 24, 12, 8, 4, 2, 1]
# time_chunk_size_list = [1, 2, 3, 4, 6, 8, 12, 24, 48]
# time_chunk_size_list = [48, 24]
max_time = 48 * 4
# imputed_list = [True]
# imputed_list = [True, False]
# smoothing_list = [True, False]
imputed_list = [True]
smoothing_list = [True]
time_column = 'HOURS'

# time_chunk_size_list = [6]
# max_time = 24
# imputed_list = [True]
# time_column = 'HOURS'

# Create datasets for both the imputed and non-imputed data
for imputed in imputed_list:
    if imputed:
        data_path_physiology = ''
    else:
        data_path_physiology = ''
    data_path_demographics = ''
    data_save_path_orig = ''

    # Create datasets for all of the time chunks
    for smoothing in smoothing_list:
        for time_chunk_size in time_chunk_size_list:
            save_folder_name = f'DATASET_medical_TOTALDATA_{max_time}hrs_CHUNKSIZE_{time_chunk_size}hrs_IMPUTED_{imputed}_LOSCUTOFF_{1}_SMOOTHING_{smoothing}'
            data_save_path = path.join(data_save_path_orig, save_folder_name)

            try:
                os.mkdir(data_save_path)
            except:
                print('File already exists')

            #load in the demographic data
            demographic_data = load_demographic_data(filepath=data_path_demographics, filename='Demographic.xlsx').reset_index(
                drop=True)

            #load in the physiology data
            data = load_selection_data(demographic_data, filepath=data_path_physiology)

            # Find all the patient_ids in the physiology data
            patient_ids = data['NUMBER'].unique()

            # Filter the demographic and physiological data to ensure they have the same patient_ids
            data = data[data['NUMBER'].isin(patient_ids)]
            demographic_data = demographic_data[demographic_data['NUMBER'].isin(patient_ids)]

            ############# Parameters #########################

            # Calculate the maximum number of chunks of data to be processed
            n_chunks_analysis = int(max_time / time_chunk_size)

            print(f'Processing imputed={imputed}, time_chunk_size={time_chunk_size}, n_chunks={n_chunks_analysis}, smoothing={smoothing}')

            # Detail the Physiology columns of interest that need to be processed
            columns = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']
            # Detail the static columns in the dataset that need to be kept
            static_columns = ['Time Stamp', 'NUMBER', 'Time Stamp Norm', 'SECONDS', 'MINUTES', 'HOURS', 'DAYS', 'Missing']

            # Filtter the data on the physiology and static columns
            data = data[columns+static_columns]

            FeatureExtractorObj = FeatureExtractor()

            # Process the data
            FeatureExtractorObj.process_data(data_physiology=data,
                                             data_demographic=demographic_data,
                                             feature_columns=columns,
                                             generate_features=False,
                                             generate_medical_features=True,
                                             time_column='HOURS',
                                             los_cutoff=0,
                                             time_chunk_size=time_chunk_size,
                                             n_chunks=n_chunks_analysis,
                                             impute=True,
                                             include_all=False,
                                             smoothing=smoothing,
                                             save_path=data_save_path,
                                             save=True)

