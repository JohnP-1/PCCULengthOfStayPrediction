from helper_functions import *
import os.path as path
import pandas as pd
from scipy.stats import kurtosis
from scipy.signal import sosfiltfilt, butter
from numpy.polynomial import polynomial
from tqdm import tqdm
import warnings
import copy

warnings.simplefilter('ignore', np.RankWarning)


class FeatureExtractor:

    def __init__(self):
        self.insult_limits = pd.read_csv(
            "")

    def process_data(self,
                     data_physiology,
                     data_demographic,
                     feature_columns,
                     save_path,
                     generate_features=False,
                     generate_medical_features=False,
                     time_column='HOURS',
                     time_chunk_size=24,
                     los_cutoff=1,
                     n_chunks=1,
                     impute=True,
                     include_all=True,
                     smoothing=False,
                     save=True):

        # Create a folder and set the new path for the data to be saved in
        # First check if the folder exists

        # Get the patient_ids
        patient_ids = data_physiology['NUMBER'].unique()

        # What does this do?
        if n_chunks <= 1:
            include_all = False

        # Create an empty set for the patient_ids
        patient_ids_set = set()
        # Iterate through all the patients in the physiology data:
        n_patient = 0
        for patient_id in tqdm(patient_ids):
            previous_idx = 0
            # print(f'Processing patient ID {patient_id}, {n_patient} of {len(patient_ids)}')

            data_auto_extracted = []
            data_targets = []

            # start a timer for the patient
            time_start = time.time()

            # Create the dictionary used to store the static data, this is the data that won't change between chunks.
            # These will be converted to DataFrames at a later point:
            data_targets_static_dict = {}

            # Get the patient age, and correct it to within the alarm limits
            patient_age = data_demographic[data_demographic['NUMBER'] == patient_id]['AGEYR'].values[0]

            if patient_age < 1:
                patient_age = 1

            if patient_age > 15:
                patient_age = 15

            # filter the patient data for the current patient - This should probably also be sorted by timestamp at this point!
            patient_data = data_physiology[data_physiology['NUMBER'] == patient_id].sort_values('Time Stamp Norm')

            # 1. Split data into chunks - A chunk should be invalid if half of the data is missing! This needs implementing
            patient_data_chunks = chunk_data_idx(patient_data,
                                                 time_column=time_column,
                                                 chunk_size=time_chunk_size)
            # print('Number of chunks = ', len(patient_data_chunks))

            # calculate the overall LoS of the patient in days
            los_static = calculate_LOS_patient(patient_data, start_index=patient_data_chunks[0][0], unit='d')

            # Round the LoS to the nearest time unit (in this case days)
            los_static_round = round(los_static)

            # Add a filtering step to remove patients below a certain cuttoff. For example if using the first 24hr
            # of data, then it is necessary to remove patients with an LOS of less than 24 hrs.

            # Is this necessary, does it matter if we are making predictions about patients with an LoS lower than the cutoff?
            # To exclude this then los_cutoff can just be set to zero
            if los_static > los_cutoff:

                # Assign the different LoS values to the static dictionary
                data_targets_static_dict['los_static'] = los_static
                data_targets_static_dict['los_static_round'] = los_static_round

                # Calculate a number of binary LoS features up to 10 days
                data_targets_static_dict['los_static_1day'] = calculate_los_binary(los_static, threshold=1)
                data_targets_static_dict['los_static_2day'] = calculate_los_binary(los_static, threshold=2)
                data_targets_static_dict['los_static_3day'] = calculate_los_binary(los_static, threshold=3)
                data_targets_static_dict['los_static_4day'] = calculate_los_binary(los_static, threshold=4)
                data_targets_static_dict['los_static_5day'] = calculate_los_binary(los_static, threshold=5)
                data_targets_static_dict['los_static_6day'] = calculate_los_binary(los_static, threshold=6)
                data_targets_static_dict['los_static_7day'] = calculate_los_binary(los_static, threshold=7)
                data_targets_static_dict['los_static_8day'] = calculate_los_binary(los_static, threshold=8)
                data_targets_static_dict['los_static_9day'] = calculate_los_binary(los_static, threshold=9)
                data_targets_static_dict['los_static_10day'] = calculate_los_binary(los_static, threshold=10)

                # Start a chunk counter used to keep track of the number of chunks processed for this patient
                chunk_count = 0

                # Keep track of when the last insult occured
                last_insult = {}
                for column in feature_columns:
                    last_insult[column] = {'high': patient_data['Time Stamp'].iloc[0],
                                           'low': patient_data['Time Stamp'].iloc[0]}

                # Check if the number of chunks in this specific patient is less than the maximum number ot be analysed
                if n_chunks < len(patient_data_chunks) and n_chunks > 0:
                    chunk_count_max = n_chunks
                else:
                    chunk_count_max = len(patient_data_chunks)

                # If a patient has no chunks of data then they will not be included
                if chunk_count_max == 0:
                    print(f'patient {patient_id} has zero chunks of data')

                # For each data chunk up to the specified number of data chunks
                while chunk_count < chunk_count_max:
                    patient_ids_set.add(patient_id)
                    # print(f'Processing patient ID {patient_id} and chunk {chunk_count + 1} of {chunk_count_max}')

                    # Get the current data chunk indexes
                    chunk_idx = patient_data_chunks[chunk_count]

                    # check if the chunk has data in it
                    if len(chunk_idx) > 0:

                        chunk_end_time = patient_data.loc[chunk_idx[0], 'Time Stamp'] + pd.to_timedelta(time_chunk_size,
                                                                                                        unit='h')
                        # print(chunk_end_time)

                        # Collect the data for the patient data chunk
                        patient_data_chunk = patient_data.loc[chunk_idx, :]

                        # calculate the dynamic LOS, i.e. the LoS remaining from the END of the current chunk!
                        data_targets_dynamic_dict = {}
                        previous_idx = chunk_idx[-1]
                        los_dynamic = calculate_LOS_patient(patient_data, start_index=chunk_idx[-1], unit='d')
                        los_dynamic_round = round(los_dynamic)

                        data_targets_dynamic_dict['los_dynamic'] = los_dynamic
                        data_targets_dynamic_dict['los_dynamic_round'] = los_dynamic_round

                        data_targets_dynamic_dict['los_dynamic_1day'] = calculate_los_binary(los_dynamic, threshold=1)
                        data_targets_dynamic_dict['los_dynamic_2day'] = calculate_los_binary(los_dynamic, threshold=2)
                        data_targets_dynamic_dict['los_dynamic_3day'] = calculate_los_binary(los_dynamic, threshold=3)
                        data_targets_dynamic_dict['los_dynamic_4day'] = calculate_los_binary(los_dynamic, threshold=4)
                        data_targets_dynamic_dict['los_dynamic_5day'] = calculate_los_binary(los_dynamic, threshold=5)
                        data_targets_dynamic_dict['los_dynamic_6day'] = calculate_los_binary(los_dynamic, threshold=6)
                        data_targets_dynamic_dict['los_dynamic_7day'] = calculate_los_binary(los_dynamic, threshold=7)
                        data_targets_dynamic_dict['los_dynamic_8day'] = calculate_los_binary(los_dynamic, threshold=8)
                        data_targets_dynamic_dict['los_dynamic_9day'] = calculate_los_binary(los_dynamic, threshold=9)
                        data_targets_dynamic_dict['los_dynamic_10day'] = calculate_los_binary(los_dynamic, threshold=10)

                        # Collect the data for the all the patient data until the end of the current chunk. This gives a more
                        # dynamic view of the data.
                        if len(chunk_idx) > 0:
                            patient_data_allsofar = patient_data.loc[:chunk_idx[-1], :]
                        else:
                            patient_data_allsofar = pd.DataFrame()

                        # Find out which measurements contain readings in the chunk
                        feature_columns_chunk = self.get_chunk_features(data_chunk=patient_data_chunk,
                                                                        feature_columns=feature_columns)

                        # if necessary then impute any missing data that may still be present in the data
                        if impute:
                            patient_data_chunk = self.impute_chunk(data_chunk=patient_data_chunk,
                                                                   feature_columns=feature_columns_chunk,
                                                                   imputation_method='ffill')

                        chunk_data_dict = self.calculate_data_dicts(data_chunk=patient_data_chunk,
                                                                    data_chunk_columns=feature_columns_chunk,
                                                                    smoothing=smoothing)

                        active_measurements_chunk = self.determine_active_features(features_chunk=feature_columns_chunk,
                                                                                   features_all=feature_columns,
                                                                                   suffix='chunk')

                        # Repeat the process for all the data so far
                        if include_all:
                            # Find out which measurements contain readings in the chunk
                            feature_columns_allsofar = self.get_chunk_features(data_chunk=patient_data_allsofar,
                                                                               feature_columns=feature_columns)

                            if impute:
                                patient_data_allsofar = self.impute_chunk(data_chunk=patient_data_allsofar,
                                                                          feature_columns=feature_columns_allsofar,
                                                                          imputation_method='ffill')

                            allsofar_data_dict = self.calculate_data_dicts(data_chunk=patient_data_allsofar,
                                                                           data_chunk_columns=feature_columns_allsofar,
                                                                           smoothing=smoothing)

                            active_measurements_allsofar = self.determine_active_features(
                                features_chunk=feature_columns_allsofar,
                                features_all=feature_columns,
                                suffix='all')
                        else:
                            active_measurements_allsofar = None

                        if generate_features:
                            if len(chunk_data_dict) > 0:
                                chunk_data_dict_tsfresh = copy.deepcopy(chunk_data_dict)
                                for column_chunk in chunk_data_dict_tsfresh.keys():
                                    chunk_data_dict_tsfresh[column_chunk]['value'] = chunk_data_dict_tsfresh[column_chunk]['value'].fillna(np.nanmedian(chunk_data_dict_tsfresh[column_chunk]['value']))

                                extracted_features = tsfresh.extract_features(chunk_data_dict_tsfresh,
                                                                              column_id='NUMBER',
                                                                              column_kind=None,
                                                                              column_value="value",
                                                                              disable_progressbar=True).reset_index(
                                    drop=True)
                                if smoothing:
                                    for column_chunk in chunk_data_dict_tsfresh.keys():
                                        chunk_data_dict_tsfresh[column_chunk]['value_smoothed'] = chunk_data_dict_tsfresh[column_chunk]['value_smoothed'].fillna(
                                            np.nanmedian(chunk_data_dict_tsfresh[column_chunk]['value_smoothed']))
                                    extracted_features_smoothed = tsfresh.extract_features(chunk_data_dict_tsfresh,
                                                                                           column_id='NUMBER',
                                                                                           column_kind=None,
                                                                                           column_value="value_smoothed",
                                                                                           disable_progressbar=True).reset_index(
                                        drop=True)

                                    extracted_features_smoothed = extracted_features_smoothed.add_suffix('_smoothed')
                                    extracted_features = pd.concat([extracted_features, extracted_features_smoothed],
                                                                   axis=1)

                                extracted_features = extracted_features.add_suffix('_chunk')
                                extracted_features = extracted_features.sort_index(axis=1)

                                if include_all:
                                    allsofar_data_dict_tsfresh = copy.deepcopy(allsofar_data_dict)
                                    for column_chunk in allsofar_data_dict_tsfresh.keys():
                                        allsofar_data_dict_tsfresh[column_chunk]['value'] = allsofar_data_dict_tsfresh[column_chunk]['value'].fillna(
                                            np.nanmedian(chunk_data_dict_tsfresh[column_chunk]['value']))
                                    extracted_features_all = tsfresh.extract_features(allsofar_data_dict_tsfresh,
                                                                                      column_id='NUMBER',
                                                                                      column_kind=None,
                                                                                      column_value="value",
                                                                                      disable_progressbar=True).reset_index(
                                        drop=True)

                                    if smoothing:
                                        for column_chunk in allsofar_data_dict_tsfresh.keys():
                                            allsofar_data_dict_tsfresh[column_chunk]['value_smoothed'] = allsofar_data_dict_tsfresh[column_chunk]['value_smoothed'].fillna(
                                                np.nanmedian(chunk_data_dict_tsfresh[column_chunk]['value_smoothed']))
                                        extracted_features_smoothed_all = tsfresh.extract_features(allsofar_data_dict_tsfresh,
                                                                                                   column_id='NUMBER',
                                                                                                   column_kind=None,
                                                                                                   column_value="value_smoothed",
                                                                                                   disable_progressbar=True).reset_index(
                                            drop=True)

                                        extracted_features_smoothed_all = extracted_features_smoothed_all.add_suffix(
                                            '_smoothed')
                                        extracted_features_all = pd.concat(
                                            [extracted_features_all, extracted_features_smoothed_all], axis=1)

                                    extracted_features_all = extracted_features_all.add_suffix('_all')
                                    extracted_features_all = extracted_features_all.sort_index(axis=1)

                                    extracted_features = pd.concat([extracted_features, extracted_features_all], axis=1)
                            else:
                                extracted_features = None

                        else:
                            extracted_features = None

                        if generate_medical_features:
                            medical_features = self.extract_medical_features(data_dict=chunk_data_dict,
                                                                             insult_limits=self.insult_limits,
                                                                             age=patient_age,
                                                                             last_insult=last_insult,
                                                                             chunk_end_time=chunk_end_time,
                                                                             calculate_stats=True,
                                                                             insult_limit_threshold_time=5,
                                                                             insult_limit_stabilisation_time=5,
                                                                             smoothing=False)
                            if smoothing:
                                medical_features_smoothed = self.extract_medical_features(data_dict=chunk_data_dict,
                                                                                          insult_limits=self.insult_limits,
                                                                                          age=patient_age,
                                                                                          last_insult=last_insult,
                                                                                          chunk_end_time=chunk_end_time,
                                                                                          calculate_stats=True,
                                                                                          insult_limit_threshold_time=5,
                                                                                          insult_limit_stabilisation_time=5,
                                                                                          smoothing=True)
                                if medical_features_smoothed is not None:
                                    medical_features_smoothed = medical_features_smoothed.add_suffix('_smoothed')
                                    medical_features = pd.concat([medical_features, medical_features_smoothed],
                                                                 axis=1)

                            if medical_features is not None:
                                medical_features = medical_features.add_suffix('_chunk')
                                medical_features = medical_features.sort_index(axis=1)

                            if include_all:
                                medical_features_all = self.extract_medical_features(data_dict=allsofar_data_dict,
                                                                                     insult_limits=self.insult_limits,
                                                                                     age=patient_age,
                                                                                     last_insult=last_insult,
                                                                                     chunk_end_time=chunk_end_time,
                                                                                     calculate_stats=True,
                                                                                     insult_limit_threshold_time=5,
                                                                                     insult_limit_stabilisation_time=5,
                                                                                     smoothing=False)

                                if smoothing:
                                    medical_features_smoothed_all = self.extract_medical_features(
                                        data_dict=allsofar_data_dict,
                                        insult_limits=self.insult_limits,
                                        age=patient_age,
                                        last_insult=last_insult,
                                        chunk_end_time=chunk_end_time,
                                        calculate_stats=True,
                                        insult_limit_threshold_time=5,
                                        insult_limit_stabilisation_time=5,
                                        smoothing=True)

                                    if medical_features_smoothed_all is not None:
                                        medical_features_smoothed_all = medical_features_smoothed_all.add_suffix(
                                            '_smoothed')
                                        medical_features_all = pd.concat(
                                            [medical_features_all, medical_features_smoothed_all],
                                            axis=1)

                                if medical_features is not None:
                                    medical_features_all = medical_features_all.add_suffix('_all')
                                    medical_features_all = medical_features_all.sort_index(axis=1)

                                    medical_features = pd.concat([medical_features, medical_features_all], axis=1)

                        else:
                            medical_features = None

                        # Combine all the data:

                        data_sets = [extracted_features, medical_features, active_measurements_chunk,
                                     active_measurements_allsofar]

                        data_auto_extracted.append(self.combine_all_chunk_data(datasets=data_sets,
                                                                               chunk_idx=chunk_count,
                                                                               chunk_size=time_chunk_size,
                                                                               patient_id=patient_id))

                        data_sets = [data_targets_static_dict, data_targets_dynamic_dict]
                        data_targets.append(self.combine_all_chunk_data(datasets=data_sets,
                                                                        chunk_idx=chunk_count,
                                                                        chunk_size=time_chunk_size,
                                                                        patient_id=patient_id))

                        # Increment the chunk counter

                    else:
                        extracted_features = None
                        medical_features = None
                        active_measurements_chunk = {}
                        active_measurements_allsofar = None

                        for feature_column in feature_columns:
                            active_measurements_chunk[feature_column] = 0

                        data_sets = [extracted_features, medical_features, active_measurements_chunk,
                                     active_measurements_allsofar]

                        data_targets_dynamic_dict = {}
                        los_dynamic = calculate_LOS_patient(patient_data, start_index=previous_idx, unit='d')
                        los_dynamic_round = round(los_dynamic)

                        data_targets_dynamic_dict['los_dynamic'] = los_dynamic
                        data_targets_dynamic_dict['los_dynamic_round'] = los_dynamic_round

                        data_targets_dynamic_dict['los_dynamic_1day'] = calculate_los_binary(los_dynamic, threshold=1)
                        data_targets_dynamic_dict['los_dynamic_2day'] = calculate_los_binary(los_dynamic, threshold=2)
                        data_targets_dynamic_dict['los_dynamic_3day'] = calculate_los_binary(los_dynamic, threshold=3)
                        data_targets_dynamic_dict['los_dynamic_4day'] = calculate_los_binary(los_dynamic, threshold=4)
                        data_targets_dynamic_dict['los_dynamic_5day'] = calculate_los_binary(los_dynamic, threshold=5)
                        data_targets_dynamic_dict['los_dynamic_6day'] = calculate_los_binary(los_dynamic, threshold=6)
                        data_targets_dynamic_dict['los_dynamic_7day'] = calculate_los_binary(los_dynamic, threshold=7)
                        data_targets_dynamic_dict['los_dynamic_8day'] = calculate_los_binary(los_dynamic, threshold=8)
                        data_targets_dynamic_dict['los_dynamic_9day'] = calculate_los_binary(los_dynamic, threshold=9)
                        data_targets_dynamic_dict['los_dynamic_10day'] = calculate_los_binary(los_dynamic, threshold=10)

                        data_auto_extracted.append(self.combine_all_chunk_data(datasets=data_sets,
                                                                               chunk_idx=chunk_count,
                                                                               chunk_size=time_chunk_size,
                                                                               patient_id=patient_id))

                        data_sets = [data_targets_static_dict, data_targets_dynamic_dict]
                        data_targets.append(self.combine_all_chunk_data(datasets=data_sets,
                                                                        chunk_idx=chunk_count,
                                                                        chunk_size=time_chunk_size,
                                                                        patient_id=patient_id))

                    chunk_count += 1

                data_auto_extracted = pd.concat(data_auto_extracted, axis=0)
                data_targets = pd.concat(data_targets, axis=0)


                if patient_id in list(data_auto_extracted['NUMBER'].unique()):
                    in_final_data = True
                else:
                    in_final_data = False

                if save:
                    output_path = path.join(save_path, 'data_auto_extracted.csv')
                    if os.path.isfile(output_path):
                        all_data = pd.read_csv(output_path)
                        all_data = pd.concat([all_data, data_auto_extracted], axis=0)
                        all_data.to_csv(output_path, index=False)
                    else:
                        data_auto_extracted.to_csv(output_path, index=False)

                    output_path = path.join(save_path, 'targets.csv')
                    if os.path.isfile(output_path):
                        all_data = pd.read_csv(output_path)
                        all_data = pd.concat([all_data, data_targets], axis=0)
                        all_data.to_csv(output_path, index=False)
                    else:
                        data_targets.to_csv(output_path, index=False)

            n_patient += 1

    def combine_all_chunk_data(self, datasets, chunk_idx, chunk_size, patient_id):

        dataframe_list = []

        for dataset in datasets:
            if isinstance(dataset, dict):
                dataframe_list.append(pd.DataFrame(dataset, index=[0]))
            elif isinstance(dataset, pd.DataFrame):
                dataframe_list.append(dataset.reset_index(drop=True))

        data_final = pd.concat(dataframe_list, axis=1).reset_index(drop=True)
        data_final['NUMBER'] = patient_id
        data_final['chunk_idx'] = chunk_idx
        data_final['chunk_size'] = chunk_size

        return data_final

    def determine_active_features(self, features_chunk, features_all, suffix=None):

        active_measurements = {}

        for feature in features_all:
            if feature in features_chunk:
                if suffix is not None:
                    active_measurements[feature + '_' + suffix] = 1
                else:
                    active_measurements[feature] = 1
            else:
                if suffix is not None:
                    active_measurements[feature + '_' + suffix] = 0
                else:
                    active_measurements[feature] = 0

        return active_measurements

    def get_chunk_features(self, data_chunk, feature_columns):
        """

        @param data_chunk:
        @param feature_columns:
        @return:
        """
        # Find out which measurements contain readings in the chunk
        feature_columns_chunk = feature_columns.copy()

        removal_columns = []
        for column in feature_columns_chunk:

            # Check if the measurements only contain null values
            if data_chunk[column].isnull().all():
                removal_columns.append(column)

            else:
                # Check if the measurements are only zeros
                if data_chunk[column].max() == 0 and data_chunk[column].min() == 0:
                    removal_columns.append(column)

                # Check again for only null measurements
                if data_chunk[column].dropna().shape[0] <= 1:
                    removal_columns.append(column)

                # Remove measurements only containing the same values
                if data_chunk[column].max() == data_chunk[column].min():
                    removal_columns.append(column)

        # Remove the unused measurements.
        for column in removal_columns:
            if column in feature_columns_chunk:
                feature_columns_chunk.remove(column)

        return feature_columns_chunk

    def impute_chunk(self, data_chunk, feature_columns, imputation_method='ffill', number=None):

        for column in feature_columns:
            initial_index = data_chunk[column].first_valid_index()
            final_index = data_chunk[column].last_valid_index()

            if imputation_method in ['ffill', 'bfill']:
                data_chunk.loc[initial_index:final_index, column] = data_chunk.loc[initial_index:final_index,
                                                                    column].fillna(method=imputation_method)

            elif imputation_method == 'median':
                data_chunk.loc[initial_index:final_index, column] = data_chunk.loc[initial_index:final_index,
                                                                    column].fillna(
                    np.nanmedian(data_chunk.loc[initial_index:final_index,
                                 column]))
                # data_chunk.loc[data_chunk.index, feature_columns] = data_chunk[feature_columns].fillna(np.nanmedian(data_chunk[feature_columns]))
            elif imputation_method == 'mean':
                data_chunk.loc[initial_index:final_index, column] = data_chunk.loc[initial_index:final_index,
                                                                    column].fillna(
                    np.nanmean(data_chunk.loc[initial_index:final_index,
                               column]))
                # data_chunk.loc[data_chunk.index, feature_columns] = data_chunk[feature_columns].fillna(np.nanmean(data_chunk[feature_columns]))
            else:
                if number is None:
                    number = 0
                data_chunk.loc[initial_index:final_index, column] = data_chunk.loc[initial_index:final_index,
                                                                    column].fillna(number)

        return data_chunk

    def calculate_data_dicts(self, data_chunk, data_chunk_columns, smoothing):
        """

        @param data_chunk:
        @param data_chunk_columns:
        @param smoothing:
        @return:
        """
        # Create the lowess smoother for when smoothing is required
        sos = butter(4, 0.05, output='sos')
        # y = sosfiltfilt(sos, x)

        data_dict = {}

        # For each measurement create a new dataframe containing the raw timeseries and the smoothed time series.
        # This is repeated for each of the measurements with and without NA values removed.
        for column in data_chunk_columns:
            # Specify the columns of the dataframe that need extracting
            column_timeseries = ['Time Stamp', 'NUMBER'] + [column]
            data_timeseries = data_chunk[column_timeseries]
            data_timeseries = data_timeseries.rename({column: 'value'}, axis=1)
            data_timeseries.index = pd.DatetimeIndex(data_timeseries['Time Stamp'])
            data_dict[column] = data_timeseries.copy()
            data_dict[column] = data_dict[column][~data_dict[column].index.duplicated(keep='first')]
            if smoothing:
                data_temp = data_dict[column]['value'].copy()
                index = data_temp[data_temp.isna() == False].index
                try:
                    filtered = sosfiltfilt(sos, data_temp.fillna(method='ffill').fillna(method='bfill'))
                    # print('Filtered', filtered)
                    data_dict[column]['value_smoothed'] = filtered
                except:
                    data_dict[column]['value_smoothed'] = 0
            if data_dict[column].shape[0] <= 1:
                del data_dict[column]

        return data_dict

    def extract_medical_features(self,
                                 data_dict,
                                 insult_limits,
                                 age,
                                 last_insult,
                                 chunk_end_time,
                                 calculate_stats=True,
                                 calculate_multivariate=True,
                                 insult_limit_threshold_time=5,
                                 insult_limit_stabilisation_time=5,
                                 smoothing=False):

        results_univariate = []
        results_stats = []
        results_final = []

        if len(data_dict.keys()) > 0:
            for i, column in enumerate(data_dict.keys()):
                columns = []
                results = []
                for insult_limits_type in ['high', 'low']:

                    insult_limit_threshold = self.determine_insult_limits(insult_limits=insult_limits,
                                                                          insult_limit_type=insult_limits_type,
                                                                          variable=column,
                                                                          age=age)

                    if insult_limit_threshold is not None:
                        results_temp = self.analyse_insults(
                            data=data_dict[column].fillna(method='ffill').fillna(method='bfill'),
                            insult_limit_threshold=insult_limit_threshold,
                            insult_limit_threshold_time=insult_limit_threshold_time,
                            insult_limit_stabilisation_time=insult_limit_stabilisation_time,
                            insult_limit_type=insult_limits_type,
                            smoothing=smoothing)

                        if results_temp[-1] is not None:
                            last_insult[column][insult_limits_type] = results_temp[-1]

                        hours_since_last_insult = (chunk_end_time - last_insult[column][
                            insult_limits_type]).total_seconds() / 3600

                        results += list(results_temp)[:-1]
                        results.append(hours_since_last_insult)

                        columns.append(column + '_total_insult_count_' + '_' + insult_limits_type)
                        columns.append(
                            column + '_total_insult_time' + '_' + '_' + insult_limits_type)
                        columns.append(column + '_insult_ratio_' + '_' + insult_limits_type)
                        columns.append(
                            column + '_insult_per_data_point_' + '_' + insult_limits_type)
                        columns.append(
                            column + '_total_pressure_time_index_' + '_' + insult_limits_type)
                        columns.append(
                            column + '_hours_since_last_insult' + '_' + insult_limits_type)

                results_univariate.append(pd.DataFrame([results], columns=columns))

                if calculate_stats:
                    if smoothing:
                        target_column = 'value_smoothed'
                    else:
                        target_column = 'value'
                    columns_stats = [column + '_n', column + '_nperc', column + '_mean', column + '_median',
                                     column + '_std', column + '_IQR']
                    column_n = data_dict[column][target_column].dropna().shape[0]
                    column_n_perc = data_dict[column][target_column].dropna().shape[0] / \
                                    data_dict[column]['value'].shape[0]
                    column_mean = np.nanmean(data_dict[column][target_column])
                    column_std = np.nanstd(data_dict[column][target_column])
                    column_median = np.nanmedian(data_dict[column][target_column])
                    column_IQR = np.nanpercentile(data_dict[column][target_column], 75) - np.nanpercentile(
                        data_dict[column][target_column], 25)
                    x = np.arange(0, data_dict[column][target_column].shape[0])

                    column_stats = pd.DataFrame([[column_n,
                                                  column_n_perc,
                                                  column_mean,
                                                  column_median,
                                                  column_std,
                                                  column_IQR]], columns=columns_stats)

                    for poly_order in range(1, 6):
                        coefficients = list(polynomial.polyfit(x, data_dict[column][target_column].fillna(
                            method='ffill').fillna(method='bfill'), poly_order, full=False))
                        coefficient_columns = []
                        for coeff_n, coeff in enumerate(coefficients):
                            coefficient_columns.append(f'{column}_poly_fit_{poly_order}_{coeff_n}')
                        column_poly_fit = pd.DataFrame([coefficients], columns=coefficient_columns)
                        column_stats = pd.concat([column_stats, column_poly_fit], axis=1)

                    results_stats.append(column_stats)

            if calculate_multivariate:
                results_multivariate = self.calculate_multivariate_features(data_dict=data_dict,
                                                                            chunk_end_time=chunk_end_time,
                                                                            smoothing=smoothing)
                results_final.append(results_multivariate)

            if len(results_univariate) > 0:
                results_univariate = pd.concat(results_univariate, axis=1)
                results_final.append(results_univariate)

            if len(results_stats) > 0:
                results_stats = pd.concat(results_stats, axis=1)
                results_final.append(results_stats)

            if len(results_final) > 0:
                results_final = pd.concat(results_final, axis=1)
            else:
                results_final = None

        else:
            results_final = None

        return results_final

    def determine_insult_limits(self,
                                insult_limits,
                                insult_limit_type,
                                variable,
                                age):

        target = variable.lower() + '_' + insult_limit_type.lower()

        if age > 15:
            age = 15

        if target in insult_limits.columns:
            insult_limit = insult_limits[insult_limits['age'] == age][target].values[0]
        else:
            insult_limit = None

        return insult_limit

    def analyse_insults(self,
                        data,
                        insult_limit_threshold,
                        insult_limit_threshold_time,
                        insult_limit_stabilisation_time,
                        insult_limit_type='high',
                        smoothing=False):

        data = data.reset_index(drop=True)

        target_column = 'value'

        if smoothing:
            target_column += '_smoothed'

        # data = pd.DataFrame(data, columns=['value'])
        if insult_limit_type == 'high':
            insult_bool = data[target_column] >= insult_limit_threshold
        else:
            insult_bool = data[target_column] <= insult_limit_threshold

        flag_thresh = False  # Flag to count how many time points the threshold has been breached for
        flag_stab = False  # Flag to count how many time points the normality has been reached for
        flag_insult = False  # Flag for if an insult is currently occuring
        time_last_insult = None
        count_stab = 0

        total_insult_count = 0
        total_insult_time = 0
        total_pressure_time_index = 0

        insult_start_idx = 0

        for i in range(insult_bool.shape[0]):
            if not flag_insult:
                if insult_bool.iloc[i]:
                    if flag_thresh:
                        count_thresh += 1
                        if count_thresh >= insult_limit_threshold_time:
                            flag_insult = True
                            total_insult_count += 1
                            total_insult_time += count_thresh
                    else:
                        # Detect that an insult has occured and log it
                        count_thresh = 1
                        insult_start_idx = i
                        flag_thresh = True
                        # insult_list_binary_long[-1] = 1
                else:
                    flag_thresh = False
                    insult_start_idx = i
            elif flag_insult:
                time_last_insult = data['Time Stamp'].iloc[i]
                if i != insult_bool.shape[0]:
                    if not insult_bool.iloc[i]:
                        flag_thresh = False
                        count_thresh = 0
                        if flag_stab is True:
                            count_stab += 1
                            if count_stab >= insult_limit_stabilisation_time:
                                # Final length of insult is recorded
                                flag_insult = False
                                insult_end_idx = i - count_stab
                                if insult_limit_type == 'high':
                                    total_pressure_time_index += np.sum(
                                        data.loc[insult_start_idx:insult_end_idx,
                                        target_column] - insult_limit_threshold) * (
                                                                         60 / 60)
                                else:
                                    total_pressure_time_index += np.sum(
                                        insult_limit_threshold - data.loc[insult_start_idx:insult_end_idx,
                                                                 target_column]) * (
                                                                         60 / 60)

                                count_stab = 0
                        else:
                            flag_stab = True
                            count_stab = 1
                    else:
                        total_insult_time += count_stab
                        flag_stab = False
                        count_stab = 0
                        total_insult_time += 1
                else:

                    # Options:
                    #     - Finish under an insult:
                    #           - Finish with insult_bool == True:
                    #                 - Finish with the stabilisation flag == True
                    #                 - Finish with the stabilisation flag == False
                    #           - Finish with insult_bool == False:
                    #                 - Finish with the stabilisation flag == True
                    #                 - Finish with the stabilisation flag == False
                    if insult_bool.iloc[i]:
                        total_insult_time += count_stab
                        total_insult_time += 1
                        insult_end_idx = i
                    else:
                        if flag_stab:
                            count_stab += 1
                            if count_stab >= insult_limit_stabilisation_time:
                                # Final length of insult is recorded
                                insult_end_idx = i - count_stab
                        else:
                            total_insult_time += count_stab
                            total_insult_time += 1
                            insult_end_idx = i

                    if insult_limit_type == 'high':
                        total_pressure_time_index += np.sum(
                            data.loc[insult_start_idx:insult_end_idx, target_column] - insult_limit_threshold) * (
                                                             60 / 60)
                    else:
                        total_pressure_time_index += np.sum(
                            insult_limit_threshold - data.loc[insult_start_idx:insult_end_idx, target_column]) * (
                                                             60 / 60)

        insult_ratio = total_insult_time / insult_bool.shape[0]
        insult_per_data_point = total_insult_count / insult_bool.shape[0]

        return total_insult_count, total_insult_time, insult_ratio, insult_per_data_point, total_pressure_time_index, time_last_insult

    def determine_insult_limits(self,
                                insult_limits,
                                insult_limit_type,
                                variable,
                                age):

        target = variable.lower() + '_' + insult_limit_type.lower()

        if age > 15:
            age = 15

        if target in insult_limits.columns:
            # print(age)
            insult_limit = insult_limits[insult_limits['age'] == age][target].values[0]
        else:
            insult_limit = None

        return insult_limit

    def calculate_multivariate_features(self, data_dict, chunk_end_time, smoothing=True):
        flag_failed = False

        flag_CPP = False
        flag_ICP = False
        flag_BPm = False

        cut_off = 0.2

        target_column = 'value'

        if smoothing:
            target_column += '_smoothed'

        if 'BPm' in data_dict.keys() and 'CPP' in data_dict.keys() and 'ICPm' in data_dict.keys():
            data_CPP = data_dict['CPP']
            data_ICP = data_dict['ICPm']
            data_BPm = data_dict['BPm']

            if data_CPP.dropna().shape[0] / data_CPP.shape[0] >= cut_off:
                flag_CPP = True
            if data_ICP.dropna().shape[0] / data_ICP.shape[0] >= cut_off:
                flag_ICP = True
            if data_BPm.dropna().shape[0] / data_BPm.shape[0] >= cut_off:
                flag_BPm = True

        # print(f'CPP={flag_CPP}, ICPm={flag_ICP}, BPm={flag_BPm},')

        if flag_CPP and flag_ICP and flag_BPm:
            patient_data_chunk = data_BPm.copy().set_index('Time Stamp')
            data_CPP = data_CPP[target_column].copy().reindex(data_CPP['Time Stamp'])
            data_ICP = data_ICP[target_column].copy().reindex(data_ICP['Time Stamp'])
            data_BPm = data_BPm[target_column].copy().reindex(data_BPm['Time Stamp'])
            idx_CPP = set(data_CPP[data_CPP.isna() == False].index)
            idx_ICP = set(data_ICP[data_ICP.isna() == False].index)
            idx_BPm = set(data_BPm[data_BPm.isna() == False].index)
            idx = idx_CPP.intersection(idx_ICP)
            idx = list(idx.intersection(idx_BPm))
            idx.sort()
            #
            # print(idx)

            if len(idx) > 0:
                data_CPP = data_CPP.loc[idx].values
                data_ICP = data_ICP.loc[idx].values
                data_BPm = data_BPm.loc[idx].values
                pressures = pd.DataFrame(data=np.hstack((data_CPP.reshape((-1, 1)),
                                                         data_ICP.reshape((-1, 1)),
                                                         data_BPm.reshape((-1, 1)))), index=idx,
                                         columns=['CPP', 'ICPm', 'BPm'])

                pressures['Type 1'] = False
                pressures['Type 2'] = False
                pressures['Type 3'] = False

                pressures.loc[pressures[(pressures['BPm'] >= pressures['CPP']) & (
                            pressures['CPP'] >= pressures['ICPm'])].index, 'Type 1'] = True
                pressures.loc[pressures[(pressures['BPm'] >= pressures['ICPm']) & (
                            pressures['ICPm'] >= pressures['CPP'])].index, 'Type 2'] = True
                pressures.loc[pressures[(pressures['ICPm'] >= pressures['BPm']) & (
                            pressures['BPm'] >= pressures['CPP'])].index, 'Type 3'] = True

                time_type_1 = pressures[pressures['Type 1'] == True].shape[0]
                time_type_2 = pressures[pressures['Type 2'] == True].shape[0]
                time_type_3 = pressures[pressures['Type 3'] == True].shape[0]
                perc_type_1 = pressures[pressures['Type 1'] == True].shape[0] / pressures.shape[0]
                perc_type_2 = pressures[pressures['Type 2'] == True].shape[0] / pressures.shape[0]
                perc_type_3 = pressures[pressures['Type 3'] == True].shape[0] / pressures.shape[0]

                if pressures[pressures['Type 1'] == True].shape[0] > 0:
                    # print(chunk_end_time, pressures[pressures['Type 1'] == True].index[-1])
                    time_from_last_type_1 = (chunk_end_time - pressures[pressures['Type 1'] == True].index[-1]).total_seconds()/3600
                else:
                    time_from_last_type_1 = (chunk_end_time - idx[0]).total_seconds()/3600

                if pressures[pressures['Type 2'] == True].shape[0] > 0:
                    time_from_last_type_2 = (chunk_end_time - pressures[pressures['Type 2'] == True].index[-1]).total_seconds()/3600
                else:
                    time_from_last_type_2 = (chunk_end_time - idx[0]).total_seconds()/3600

                if pressures[pressures['Type 3'] == True].shape[0] > 0:
                    time_from_last_type_3 = (chunk_end_time - pressures[pressures['Type 3'] == True].index[-1]).total_seconds()/3600
                else:
                    time_from_last_type_3 = (chunk_end_time - idx[0]).total_seconds()/3600

                df_temp = pd.DataFrame(pressures['Type 1'].values,
                                       columns=['boolean'])  # create a new dataframe using the boolean column
                df_temp['count'] = df_temp['boolean'].groupby(df_temp['boolean'].diff().ne(0).cumsum()).sum().replace(0,
                                                                                                                      np.nan).dropna().reset_index(
                    drop=True)
                counts_type_1 = df_temp['count'].dropna().shape[0]

                df_temp = pd.DataFrame(pressures['Type 2'].values,
                                       columns=['boolean'])  # create a new dataframe using the boolean column
                df_temp['count'] = df_temp['boolean'].groupby(df_temp['boolean'].diff().ne(0).cumsum()).sum().replace(0,
                                                                                                                      np.nan).dropna().reset_index(
                    drop=True)
                counts_type_2 = df_temp['count'].dropna().shape[0]

                df_temp = pd.DataFrame(pressures['Type 3'].values,
                                       columns=['boolean'])  # create a new dataframe using the boolean column
                df_temp['count'] = df_temp['boolean'].groupby(df_temp['boolean'].diff().ne(0).cumsum()).sum().replace(0,
                                                                                                                      np.nan).dropna().reset_index(
                    drop=True)
                counts_type_3 = df_temp['count'].dropna().shape[0]

                if pressures.loc[pressures.index[0], 'Type 1']:
                    start_type_1 = 1
                else:
                    start_type_1 = 0

                if pressures.loc[pressures.index[0], 'Type 2']:
                    start_type_2 = 1
                else:
                    start_type_2 = 0

                if pressures.loc[pressures.index[0], 'Type 3']:
                    start_type_3 = 1
                else:
                    start_type_3 = 0

                if pressures.loc[pressures.index[-1], 'Type 1']:
                    end_type_1 = 1
                else:
                    end_type_1 = 0

                if pressures.loc[pressures.index[-1], 'Type 2']:
                    end_type_2 = 1
                else:
                    end_type_2 = 0

                if pressures.loc[pressures.index[-1], 'Type 3']:
                    end_type_3 = 1
                else:
                    end_type_3 = 0

                global_data = [time_type_1, time_type_2, time_type_3, perc_type_1, perc_type_2, perc_type_3,
                               time_from_last_type_1, time_from_last_type_2, time_from_last_type_3, counts_type_1,
                               counts_type_2, counts_type_3]

                global_data = global_data + [start_type_1, start_type_2, start_type_3, end_type_1, end_type_2,
                                             end_type_3]

                columns = ['time_type_1', 'time_type_2', 'time_type_3', 'perc_type_1', 'perc_type_2', 'perc_type_3',
                           'time_from_last_type_1', 'time_from_last_type_2', 'time_from_last_type_3', 'counts_type_1',
                           'counts_type_2', 'counts_type_3']

                columns = columns + ['start_type_1', 'start_type_2', 'start_type_3', 'end_type_1', 'end_type_2',
                                     'end_type_3']

                global_data = pd.DataFrame([global_data], columns=columns)

            else:
                flag_failed = True

        else:
            flag_failed = True

        if flag_failed:
            global_data = None

        return global_data

    def is_unique(self, s):
        a = s.to_numpy()  # s.values (pandas<0.24)
        return (a[0] == a).all()
