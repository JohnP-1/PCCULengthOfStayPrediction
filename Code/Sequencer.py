import pandas as pd
import numpy as np
from helper_functions import *
from sequence_functions import *
from time import time


class Sequencer:

    def __init__(self, demographic_data, limits, limit_diff):
        self.limits = None
        self.limit_diff = limit_diff
        self.limit_labels = None
        self.limits2labels = {}
        self.labels2limits = {}
        self.counter_labels = 1
        self.update_limits(limits=limits)

        self.columns = {}
        self.means = {}
        self.stds = {}

        self.sequences = {}

        self.datasets = {'train': None,
                         'validation': None,
                         'test': None}

        self.physiological_limits = pd.read_csv('')
        self.demographic_data = demographic_data

    def update_limits(self, limits):

        self.limits = limits
        sorted(self.limits)
        self.update_labels()

    def update_labels(self):

        if np.nan not in self.limits2labels.keys():
            self.limits2labels[np.nan] = self.counter_labels
            self.labels2limits[self.counter_labels] = np.nan
            self.counter_labels += 1

        for limit in self.limits:
            if limit not in self.limits2labels.keys():
                self.limits2labels[limit] = self.counter_labels
                self.labels2limits[self.counter_labels] = limit
                self.counter_labels += 1

    def create_bivariate_data(self, data, columns, train):
        """ Function used to create the bivariate feature DataFrame. The bivariate features consist of the:
                1. Relative comparison between two features, i.e. Measurement x >= Measurement y
                2. Measurement x - Measurement y
                3. Relative comparison between two normalised features, i.e. z-score x >= z-score y
                4. z-score x - z-score y
            These features will then be discretised at a later point before analysis.
        """

        t = time()
        # First create a dataframe with no measurements, these will be added later
        static_columns = list(data.columns)
        for column in columns:
            if column in static_columns:
                static_columns.remove(column)
        data_bivariate = data[static_columns].copy()

        column_cominations_included = []
        bivariate_column_names = []

        for column_1 in columns:
            for column_2 in columns:
                if column_1 != column_2 and set([column_1, column_2]) not in column_cominations_included:
                    column_cominations_included.append(set([column_1, column_2]))
                    data_bivariate[column_1 + '_' + column_2 + '_difference'] = data[column_1] - data[column_2]
                    bivariate_column_names.append(column_1 + '_' + column_2 + '_difference')
                    data_bivariate[column_1 + '_' + column_2 + '_relative'] = 1
                    bivariate_column_names.append(column_1 + '_' + column_2 + '_relative')
                    data_bivariate.loc[data_bivariate[data_bivariate[column_1 + '_' + column_2 + '_difference'] < 0].index, column_1 + '_' + column_2 + '_relative'] = 2
                    data_bivariate.loc[data_bivariate[data_bivariate[column_1 + '_' + column_2 + '_difference'] >= 0].index, column_1 + '_' + column_2 + '_relative'] = 3

                    z_scores = self.calculate_z_scores(data=data[[column_1, column_2]],
                                                       z_score_mean=self.means['univariate'][[column_1, column_2]],
                                                       z_score_std=self.stds['univariate'][[column_1, column_2]])

                    data_bivariate[column_1 + '_' + column_2 + '_difference_z-score'] = z_scores[column_1] - z_scores[column_2]
                    bivariate_column_names.append(column_1 + '_' + column_2 + '_difference_z-score')
                    data_bivariate[column_1 + '_' + column_2 + '_relative_z-score'] = 1
                    bivariate_column_names.append(column_1 + '_' + column_2 + '_relative_z-score')
                    data_bivariate.loc[data_bivariate[data_bivariate[column_1 + '_' + column_2 + '_difference_z-score'] < 0].index, column_1 + '_' + column_2 + '_relative_z-score'] = 2
                    data_bivariate.loc[data_bivariate[data_bivariate[column_1 + '_' + column_2 + '_difference_z-score'] >= 0].index, column_1 + '_' + column_2 + '_relative_z-score'] = 3

        if train:
            self.calculate_normalisers(data=data_bivariate[bivariate_column_names], label='bivariate')

        # data_bivariate.to_csv('test_bivariate.csv')
        print(f'Bivariate processing completed! Runtime: {time()-t:.4f} sec')
        return data_bivariate

    def create_trivariate_data(self, data, columns, train):
        """ Function used to create the trivariate DataFrame. The trivare features consist of:
                1. Relative positions of measurements x, y and z
                2. Relative positions of the z-scores of the z-scores of x, y and z.
            These features will then be discretised at a later point before analysis.

        """

        t = time()
        # First create a dataframe with no measurements, these will be added later
        static_columns = list(data.columns)
        for column in columns:
            if column in static_columns:
                static_columns.remove(column)
        data_trivariate = data[static_columns].copy()

        column_cominations_included = []
        trivariate_column_names = []

        for column_1 in columns:
            for column_2 in columns:
                for column_3 in columns:
                    if column_1 != column_2 and column_1 != column_3 and column_2 != column_3 and set([column_1, column_2, column_3]) not in column_cominations_included:
                        column_cominations_included.append(set([column_1, column_2, column_3]))

                        # First do the comparison between the absolute measurements
                        comparison_cols12 = data[column_1] - data[column_2]
                        comparison_cols13 = data[column_1] - data[column_3]
                        comparison_cols23 = data[column_2] - data[column_3]

                        data_trivariate[column_1 + '_' + column_2 + '_' + column_3 + '_relative'] = 1
                        data_trivariate.loc[data_trivariate[(comparison_cols12>=0) & (comparison_cols23>=0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative'] = 2
                        data_trivariate.loc[data_trivariate[(comparison_cols13>=0) & (comparison_cols23<=0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative'] = 3
                        data_trivariate.loc[data_trivariate[(comparison_cols23>=0) & (comparison_cols13<=0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative'] = 4
                        data_trivariate.loc[data_trivariate[(comparison_cols12<=0) & (comparison_cols13>=0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative'] = 5
                        data_trivariate.loc[data_trivariate[(comparison_cols13<=0) & (comparison_cols12>=0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative'] = 6
                        data_trivariate.loc[data_trivariate[(comparison_cols23<=0) & (comparison_cols12<=0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative'] = 7

                        z_scores = self.calculate_z_scores(data=data[[column_1, column_2, column_3]],
                                                           z_score_mean=self.means['univariate'][[column_1, column_2, column_3]],
                                                           z_score_std=self.stds['univariate'][[column_1, column_2, column_3]])

                        # Second do the comparison between the normalised measurements
                        comparison_cols12 = z_scores[column_1] - z_scores[column_2]
                        comparison_cols13 = z_scores[column_1] - z_scores[column_3]
                        comparison_cols23 = z_scores[column_2] - z_scores[column_3]

                        data_trivariate[column_1 + '_' + column_2 + '_' + column_3 + '_relative_z-score'] = 1
                        data_trivariate.loc[data_trivariate[(comparison_cols12 >= 0) & (
                                    comparison_cols23 >= 0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative_z-score'] = 2
                        data_trivariate.loc[data_trivariate[(comparison_cols13 >= 0) & (
                                    comparison_cols23 <= 0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative_z-score'] = 3
                        data_trivariate.loc[data_trivariate[(comparison_cols23 >= 0) & (
                                    comparison_cols13 <= 0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative_z-score'] = 4
                        data_trivariate.loc[data_trivariate[(comparison_cols12 <= 0) & (
                                    comparison_cols13 >= 0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative_z-score'] = 5
                        data_trivariate.loc[data_trivariate[(comparison_cols13 <= 0) & (
                                    comparison_cols12 >= 0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative_z-score'] = 6
                        data_trivariate.loc[data_trivariate[(comparison_cols23 <= 0) & (
                                    comparison_cols12 <= 0)].index, column_1 + '_' + column_2 + '_' + column_3 + '_relative_z-score'] = 7

        if train:
            self.calculate_normalisers(data=data_trivariate[trivariate_column_names], label='trivariate')
        # data_trivariate.to_csv('test_trivariate.csv')

        print(f'Trivariate processing completed! Runtime: {time() - t:.4f} sec')

        return data_trivariate

    def create_sequence_dataframe(self,
                                  data,
                                  patient_ids,
                                  columns,
                                  los_cuttoff,
                                  n_chunks_analysis,
                                  time_column,
                                  time_chunk_size,
                                  cutoff_frac,
                                  frequency,
                                  train=True):

        sequence_dataframe = []

        # Calculate the univariate normalisers used in the normalisation stage. Note this is only done in train mode to
        # avoid overfitting.
        if train:
            self.calculate_normalisers(data=data[columns],
                                       label='univariate')

        # Create the required DataFrames for the analysis:
        data_univariate = data.copy()
        # data_bivariate = self.create_bivariate_data(data=data, columns=columns, train=train)
        # data_trivariate = self.create_trivariate_data(data=data, columns=columns, train=train)
        data_bivariate = data.copy()
        data_trivariate = data.copy()
        #
        static_columns = list(data_univariate.columns)
        for column in columns:
            if column in static_columns:
                static_columns.remove(column)

        columns_univariate = columns

        columns_bivariate = list(data_bivariate.columns)
        for column in static_columns:
            if column in columns_bivariate:
                columns_bivariate.remove(column)

        columns_trivariate = list(data_trivariate.columns)
        for column in static_columns:
            if column in columns_trivariate:
                columns_trivariate.remove(column)

        data_all = data_univariate.copy()
        final_columns = data_all.columns
        (final_columns.remove(column) for column in static_columns)

        for count, patient_id in enumerate(patient_ids):
            # print(f'Working on patient {count+1} of {len(patient_ids)}')
            patient_data = data_all[data_all['NUMBER'] == patient_id].sort_values(['Time Stamp'])
            # patient_data = data[data['NUMBER'] == patient_id].sort_values(['Time Stamp'])

            entry = self.create_sequence_entry(patient_data=patient_data,
                                               static_columns=static_columns,
                                               columns_univariate=columns_univariate,
                                               columns_bivariate=columns_bivariate,
                                               columns_trivariate=columns_trivariate,
                                               los_cuttoff=los_cuttoff,
                                               n_chunks_analysis=n_chunks_analysis,
                                               time_column=time_column,
                                               time_chunk_size=time_chunk_size,
                                               cutoff_frac=cutoff_frac,
                                               frequency=frequency,
                                               train=train)

            sequence_dataframe.append(entry)

        if len(sequence_dataframe) > 0:
            sequence_dataframe = pd.concat(sequence_dataframe, axis=0).reset_index(drop=True)
        else:
            sequence_dataframe = None
        # sequence_dataframe.to_csv('sequence_dataframe.csv')
        return sequence_dataframe


    def create_sequence_entry(self,
                              patient_data,
                              static_columns,
                              columns_univariate,
                              columns_bivariate,
                              columns_trivariate,
                              los_cuttoff,
                              n_chunks_analysis,
                              time_column,
                              time_chunk_size,
                              cutoff_frac,
                              frequency,
                              train):

        pattern_dataframe = []

        patient_id = patient_data['NUMBER'].iloc[0]
        patient_los = (patient_data['Time Stamp'].iloc[-1] - patient_data['Time Stamp'].iloc[0]).total_seconds()/3600
        patient_age = self.demographic_data[self.demographic_data['NUMBER']==patient_id]['AGEYR'].values[0]

        if patient_los >= los_cuttoff:
            patient_los_binary = 1
        else:
            patient_los_binary = 0

        patient_data_chunks = chunk_data_idx(data=patient_data,
                                             time_column=time_column,
                                             chunk_size=time_chunk_size,
                                             cutoff_frac=cutoff_frac,
                                             frequency=frequency)

        # Cycle through all the chunks to use in the analysis
        for i in range(n_chunks_analysis):
            if i < len(patient_data_chunks):
                patient_data_chunk = patient_data.loc[patient_data_chunks[i], :]
                # print(patient_data_chunk)
                # If there is any data in the chunk, any chunks with less than half the data will already
                # have been cut.

                if patient_data_chunk.shape[0] > 1:
                    # First calculate the univariate discretised features
                    univariate_discretised = self.univariate_series2sequence_zscore(data=patient_data_chunk[columns_univariate])
                    bivariate_discretised = None
                    trivariate_discretised = None
                    insult_list_binary = None
                    insult_list_binary_long = None
                    insult_list_pressure_time_index = None
                    insult_list_multi = None
                    # bivariate_discretised = self.bivariate_series2sequence_zscore(data=patient_data_chunk[columns_bivariate])
                    # trivariate_discretised = patient_data_chunk[columns_trivariate]

                else:
                    univariate_discretised = None
                    bivariate_discretised = None
                    trivariate_discretised = None
                    insult_list_binary = None
                    insult_list_binary_long = None
                    insult_list_pressure_time_index = None
                    insult_list_multi = None
                    measurement_list = None

                if univariate_discretised is not None:
                    for column in univariate_discretised:
                        pattern_dataframe_entry = {}
                        pattern_dataframe_entry['event_sequence'] = [univariate_discretised[column].tolist()]
                        pattern_dataframe_entry['label'] = patient_los_binary
                        pattern_dataframe_entry['patient_id'] = patient_data['NUMBER'].iloc[0]
                        pattern_dataframe_entry['Measurement'] = column

                        pattern_dataframe.append(pd.DataFrame.from_dict(pattern_dataframe_entry))

                if insult_list_binary is not None:
                    for i, sequence in enumerate(insult_list_binary):
                        if len(sequence) > 0:
                            pattern_dataframe_entry = {}
                            pattern_dataframe_entry['event_sequence'] = [sequence]
                            pattern_dataframe_entry['label'] = patient_los_binary
                            pattern_dataframe_entry['patient_id'] = patient_data['NUMBER'].iloc[0]
                            pattern_dataframe_entry['Measurement'] = measurement_list[i] + '_binary'

                            pattern_dataframe.append(pd.DataFrame.from_dict(pattern_dataframe_entry))

                if insult_list_binary_long is not None:
                    for i, sequence in enumerate(insult_list_binary_long):
                        if len(sequence) > 0:
                            pattern_dataframe_entry = {}
                            pattern_dataframe_entry['event_sequence'] = [sequence]
                            pattern_dataframe_entry['label'] = patient_los_binary
                            pattern_dataframe_entry['patient_id'] = patient_data['NUMBER'].iloc[0]
                            pattern_dataframe_entry['Measurement'] = measurement_list[i] + '_binarylong'

                            pattern_dataframe.append(pd.DataFrame.from_dict(pattern_dataframe_entry))

                if insult_list_pressure_time_index is not None:
                    for i, sequence in enumerate(insult_list_pressure_time_index):
                        if len(sequence) > 0:
                            pattern_dataframe_entry = {}
                            pattern_dataframe_entry['event_sequence'] = [sequence]
                            pattern_dataframe_entry['label'] = patient_los_binary
                            pattern_dataframe_entry['patient_id'] = patient_data['NUMBER'].iloc[0]
                            pattern_dataframe_entry['Measurement'] = measurement_list[i] + '_PTI'

                            pattern_dataframe.append(pd.DataFrame.from_dict(pattern_dataframe_entry))

                if insult_list_multi is not None:
                    if len(insult_list_multi) > 0:
                        pattern_dataframe_entry = {}
                        pattern_dataframe_entry['event_sequence'] = [insult_list_multi]
                        pattern_dataframe_entry['label'] = patient_los_binary
                        pattern_dataframe_entry['patient_id'] = patient_data['NUMBER'].iloc[0]
                        pattern_dataframe_entry['Measurement'] = measurement_list[i] + '_multi_type'

                        pattern_dataframe.append(pd.DataFrame.from_dict(pattern_dataframe_entry))

                if bivariate_discretised is not None:
                    for column in bivariate_discretised:
                        pattern_dataframe_entry = {}
                        pattern_dataframe_entry['event_sequence'] = [bivariate_discretised[column].tolist()]
                        pattern_dataframe_entry['label'] = patient_los_binary
                        pattern_dataframe_entry['patient_id'] = patient_data['NUMBER'].iloc[0]
                        pattern_dataframe_entry['Measurement'] = column

                        pattern_dataframe.append(pd.DataFrame.from_dict(pattern_dataframe_entry))

                if trivariate_discretised is not None:
                    for column in trivariate_discretised:
                        pattern_dataframe_entry = {}
                        pattern_dataframe_entry['event_sequence'] = [trivariate_discretised[column].tolist()]
                        pattern_dataframe_entry['label'] = patient_los_binary
                        pattern_dataframe_entry['patient_id'] = patient_data['NUMBER'].iloc[0]
                        pattern_dataframe_entry['Measurement'] = column

                        pattern_dataframe.append(pd.DataFrame.from_dict(pattern_dataframe_entry))

        if len(pattern_dataframe) > 0:
            pattern_dataframe = pd.concat(pattern_dataframe, axis=0).reset_index(drop=True)

        else:
            pattern_dataframe = pd.DataFrame([], columns=['event_sequence', 'label', 'patient_id', 'Measurement'])

        return pattern_dataframe

    def calculate_normalisers(self, data, label):

        self.columns[label] = data.columns
        self.means[label] = data.mean(axis=0, skipna=True)
        self.stds[label] = data.std(axis=0, skipna=True)

    def univariate_series2sequence_zscore(self, data):
        """Convert a dataframe of measurements to a dataframe of discretised z_scores based on each column"""

        z_scores = self.calculate_z_scores(data=data,
                                           z_score_mean=self.means['univariate'],
                                           z_score_std=self.stds['univariate'])

        # Discretise based on the specified limits
        z_scores_discretised = self.discretise(data=z_scores)

        # Label according to labelling function
        z_scores_discretised = self.convert2labels(data=z_scores_discretised)

        return z_scores_discretised

    def discritisePTI(self,
                      sequence_df,
                      train=True):

        all_data_lists = {}

        for i in range(sequence_df.shape[0]):
            measurement = sequence_df.loc[i, 'Measurement'].split('_')
            if measurement[-1] == 'PTI':
                label = measurement[0] + '_' + measurement[1]
                if label not in all_data_lists.keys():
                    all_data_lists[label] = sequence_df.loc[i, 'event_sequence'].copy()
                else:
                    all_data_lists[label] += sequence_df.loc[i, 'event_sequence'].copy()

        if train:
            self.means['PTI'] = []
            self.stds['PTI'] = []
            self.columns['PTI'] = []
            for label in all_data_lists.keys():
                mean = np.nanmean(all_data_lists[label])
                std = np.nanstd(all_data_lists[label])
                self.means['PTI'].append(mean)
                self.stds['PTI'].append(std)
                self.columns['PTI'].append(label)

            self.means['PTI'] = np.array(self.means['PTI'])
            self.stds['PTI'] = np.array(self.stds['PTI'])

        for i in range(sequence_df.shape[0]):
            measurement = sequence_df.loc[i, 'Measurement'].split('_')
            if measurement[-1] == 'PTI':


                # print(sequence_df)

                label = measurement[0] + '_' + measurement[1]
                sequence = sequence_df.loc[i, 'event_sequence']

                sequence = pd.DataFrame(sequence, columns=['sequence'])
                # print(sequence)

                idx = self.columns['PTI'].index(label)

                # print(label)
                # print(sequence)

                z_scores = self.calculate_z_scores(data=sequence,
                                                   z_score_mean=[self.means['PTI'][idx]],
                                                   z_score_std=[self.stds['PTI'][idx]])


                # print(z_scores)

                z_scores_discretised = self.discretise(data=z_scores)
                z_scores_discretised = self.convert2labels(data=z_scores_discretised)
                z_scores_discretised = z_scores_discretised['sequence'].to_list()
                sequence_df.at[i, 'event_sequence'] = z_scores_discretised

        return sequence_df

    def univariate_series2sequence_limits(self, data, age):

        insult_list_binary = []
        insult_list_binary_long = []
        insult_list_pressure_time_index = []
        measurment_list = []

        for i, column in enumerate(data.columns):
            for insult_limits_type in ['high', 'low']:
                insult_limit_threshold = self.determine_insult_limits(insult_limits=self.physiological_limits,
                                                                      insult_limit_type=insult_limits_type,
                                                                      variable=column,
                                                                      age=age)

                # print(column, insult_limits_type, insult_limit_threshold)
                if insult_limit_threshold is not None:
                    binary_column, binary_long_column, PTI_column = self.series2insultsequence(data=data[column],
                                                                                               insult_limit_threshold=insult_limit_threshold,
                                                                                               insult_limit_threshold_time=5,
                                                                                               insult_limit_stabilisation_time=5,
                                                                                               insult_limit_type=insult_limits_type)
                    insult_list_binary.append(binary_column)
                    insult_list_binary_long.append(binary_long_column)
                    insult_list_pressure_time_index.append(PTI_column)
                    measurment_list.append(column + '_' + insult_limits_type)

        return insult_list_binary, insult_list_binary_long, insult_list_pressure_time_index, measurment_list

    def bivariate_series2sequence_zscore(self, data):
        """Convert a dataframe of measurements to a dataframe of discretised z_scores based on each column. Note
        that based on how the bivariate dataframe is constructed, only columns based on the difference are actually
        discretised.
        """
        z_scores = data.copy()

        columns_discretise = []

        for column in data.columns:
            if 'difference' in column.split('_'):
                columns_discretise.append(column)

        z_scores[columns_discretise] = self.calculate_z_scores(data=data[columns_discretise],
                                           z_score_mean=self.means['bivariate'],
                                           z_score_std=self.stds['bivariate'])

        # Discretise based on the specified limits
        z_scores_discretised = z_scores.copy()
        z_scores_discretised[columns_discretise] = self.discretise(data=z_scores[columns_discretise])

        # Label according to labelling function
        z_scores_discretised[columns_discretise] = self.convert2labels(data=z_scores_discretised[columns_discretise])

        return z_scores_discretised

    def convert2labels(self, data):

        data_labelled = data.copy()

        for limit in self.limits2labels.keys():
            for column in data_labelled.columns:
                data_labelled.loc[data[data[column] == limit].index, column] = self.limits2labels[limit]

        data_labelled = data_labelled.fillna(self.limits2labels[np.nan])

        return data_labelled

    def discretise(self, data):

        data_discretised = data.copy()

        for i in range(data_discretised.shape[1]):
            limit = self.limits[0]
            data_discretised.loc[data[data.iloc[:, i] < limit - self.limit_diff].index, data.columns[i]] = limit
            for j, limit in enumerate(self.limits):
                # print('entered')
                limit_low = self.limits[j] - self.limit_diff
                limit_high = self.limits[j] + self.limit_diff
                data_discretised.loc[data[(data.iloc[:, i] >= limit_low) & (
                            data.iloc[:, i] < limit_high)].index, data.columns[i]] = limit
            limit = self.limits[-1]
            data_discretised.loc[
                data[data.iloc[:, i] >= limit + self.limit_diff].index, data.columns[i]] = limit

        return data_discretised

    def calculate_z_scores(self, data, z_score_mean, z_score_std):

        z_scores = data.copy()

        for i in range(data.shape[1]):
            if z_score_std[i] != 0:
                z_scores[z_scores.columns[i]] = (data.iloc[:, i] - z_score_mean[i]) / z_score_std[i]
                # z_scores.iloc[:, i] = (data.iloc[:, i] - z_score_mean[i]) / z_score_std[i]
            else:
                z_scores[z_scores.columns[i]] = 0
                # z_scores.iloc[:, i] = 0

        return z_scores

    def mine_dichotomic_patterns(self,
                                 sequence_df,
                                 column,
                                 min_frequency_pos,
                                 min_frequency_neg,
                                 min_span,
                                 max_span,
                                 batch_size=10000,
                                 n_jobs=2):

        args = {}
        args['min_frequency_pos'] = min_frequency_pos
        args['min_frequency_neg'] = min_frequency_neg
        args['max_span'] = max_span
        args['batch_size'] = batch_size
        args['n_jobs'] = n_jobs

        sequence_df = sequence_df[sequence_df['Measurement']==column]

        # Input lists
        sequences = sequence_df['event_sequence'].values.tolist()

        # Get sequences having positive labels, and associated attributes.
        sequences_pos = sequence_df[sequence_df['label']==1]['event_sequence'].values.tolist()
        seq2pat_pos = Seq2Pat(sequences_pos, batch_size=batch_size, n_jobs=n_jobs)

        # Get sequences having positive labels, and associated attributes.
        sequences_neg = sequence_df[sequence_df['label']==0]['event_sequence'].values.tolist()
        seq2pat_neg = Seq2Pat(sequences_neg, batch_size=batch_size, n_jobs=n_jobs)

        t = time()

        # Run DPM on positive and negative patterns and return a dict of pattern aggregations
        aggregation_to_patterns = dichotomic_pattern_mining(seq2pat_pos, seq2pat_neg,
                                                            args['min_frequency_pos'],
                                                            args['min_frequency_neg'])

        # aggregation_to_patterns['unique_negative'] = self.filter_results(aggregation_to_patterns['unique_negative'],
        #                                                              min_length=min_span,
        #                                                              max_length=max_span,
        #                                                              remove_nan=False)
        #
        # aggregation_to_patterns['unique_positive'] = self.filter_results(aggregation_to_patterns['unique_positive'],
        #                                                                  min_length=min_span,
        #                                                                  max_length=max_span,
        #                                                                  remove_nan=False)

        print(f'DPM finished for column {column}! Runtime: {time()-t:.4f} sec')
        for aggregation, patterns in aggregation_to_patterns.items():
            print("Aggregation: ", aggregation, " with number of patterns: ", len(patterns))
        print('\n')

        return aggregation_to_patterns

    def filter_results(self, results, min_length=1, max_length=120, remove_nan=False):

        filtered_results = []

        for item in results:
            if len(item) >= min_length and len(item) <= max_length:
                if not remove_nan:
                    filtered_results.append(item)
                else:
                    if self.limits2labels[np.nan] not in item:
                        filtered_results.append(item)

        return filtered_results

    def series2insultsequence(self,
                              data,
                              insult_limit_threshold,
                              insult_limit_threshold_time,
                              insult_limit_stabilisation_time,
                              insult_limit_type='high'):

        data = data.to_frame()
        data_column = data.columns[0]
        flag_debug = False
        if data.columns[0] == 'BPs' and insult_limit_type == 'low':
            flag_debug = True
        data.columns = ['value']
        data = data.reset_index(drop=True)
        # data = pd.DataFrame(data, columns=['value'])
        if insult_limit_type == 'high':
            insult_bool = data['value'] >= insult_limit_threshold
        else:
            insult_bool = data['value'] <= insult_limit_threshold


        flag_thresh = False     #Flag to cound how many time points the threshold has been breached for
        flag_stab = False       #Flag to cound how many time points the normality has been reached for
        flag_insult = False     #Flag for if an insult is currently occuring
        count_stab = 0

        total_insult_count = 0
        total_insult_time = 0

        insult_list_binary = [1]
        insult_list_binary_long = []
        insult_list_pressure_time_index = [1]
        insult_start_idx = 0

        for i in range(insult_bool.shape[0]):
            insult_list_binary_long.append(1)
            if not flag_insult:
                temp_value = insult_bool.iloc[i]
                if insult_bool.iloc[i]:
                    if flag_thresh:
                        count_thresh += 1
                        if count_thresh >= insult_limit_threshold_time:
                            if flag_debug:
                                pass
                            flag_insult = True
                            total_insult_count += 1
                            total_insult_time += count_thresh
                            # An insult has occured, change the
                            insult_list_binary_long[-count_thresh:] = [2] * count_thresh
                            insult_list_binary.append(2)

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
                insult_list_binary_long[-1] = 1
                # temp_value = insult_bool.iloc[i]
                if not insult_bool.iloc[i]:
                    flag_thresh = False
                    count_thresh = 0
                    if flag_stab is True:
                        count_stab += 1
                        if count_stab >= insult_limit_stabilisation_time:
                            # Final length of insult is recorded
                            flag_insult = False
                            insult_end_idx = i - count_stab
                            insult_list_binary_long[-count_stab:] = [1]*count_stab
                            insult_list_binary.append(1)
                            if insult_limit_type == 'high':
                                pressure_time_index = np.sum(data.loc[insult_start_idx:insult_end_idx, 'value'] - insult_limit_threshold) * (60/60)
                            else:
                                pressure_time_index = np.sum(insult_limit_threshold - data.loc[insult_start_idx:insult_end_idx, 'value']) * (60/60)

                            insult_list_pressure_time_index.append(pressure_time_index)
                            insult_list_pressure_time_index.append(1)
                            count_stab = 0
                    else:
                        flag_stab = True
                        count_stab = 1
                else:
                    total_insult_time += count_stab
                    flag_stab = False
                    count_stab = 0
                    total_insult_time += 1

        return insult_list_binary, insult_list_binary_long, insult_list_pressure_time_index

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

    def calculate_multivariate_features(self, data_CPP, data_ICP, data_BPm, smoothing=True):
        flag_failed = False

        flag_CPP = False
        flag_ICP = False
        flag_BPm = False

        cut_off = 0.2

        if data_CPP.dropna().shape[0] / data_CPP.shape[0] >= cut_off:
            flag_CPP = True

        if data_ICP.dropna().shape[0] / data_ICP.shape[0] >= cut_off:
            flag_ICP = True

        if data_BPm.dropna().shape[0] / data_BPm.shape[0] >= cut_off:
            flag_BPm = True

        if flag_CPP and flag_ICP and flag_BPm:

            idx_CPP = set(data_CPP[data_CPP.isna() == False].index)
            idx_ICP = set(data_ICP[data_ICP.isna() == False].index)
            idx_BPm = set(data_BPm[data_BPm.isna() == False].index)
            idx = idx_CPP.intersection(idx_ICP)
            idx = list(idx.intersection(idx_BPm))

            if len(idx) > 0:
                data_CPP = data_CPP.loc[idx].values
                data_ICP = data_ICP.loc[idx].values
                data_BPm = data_BPm.loc[idx].values

                x = list(range(len(data_CPP)))

                if smoothing:
                    lowess = sm.nonparametric.lowess
                    frac = 0.01

                    data_CPP = lowess(data_CPP, x, frac=frac)[:, 1]
                    data_ICP = lowess(data_ICP, x, frac=frac)[:, 1]
                    data_BPm = lowess(data_BPm, x, frac=frac)[:, 1]

                pressures = pd.DataFrame(data=np.hstack((data_CPP.reshape((-1, 1)),
                                                         data_ICP.reshape((-1, 1)),
                                                         data_BPm.reshape((-1, 1)))), index=idx,
                                         columns=['CPP', 'ICPm', 'BPm'])

                pressures['label'] = 1

                pressures.loc[pressures[(pressures['BPm'] > pressures['CPP']) & (pressures['CPP'] > pressures['ICPm'])].index, 'label'] = 2
                pressures.loc[pressures[(pressures['BPm'] > pressures['ICPm']) & (pressures['ICPm'] > pressures['CPP'])].index, 'label'] = 3
                pressures.loc[pressures[(pressures['ICPm'] > pressures['BPm']) & (pressures['BPm'] > pressures['CPP'])].index, 'label'] = 4
                sequence = pressures['label'].to_list()
                sequence = [k for k, g in itertools.groupby(sequence)]

            else:
                flag_failed = True

        else:
            flag_failed = True

        if flag_failed:
            sequence = [1]

        return sequence



