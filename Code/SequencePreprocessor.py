import pandas as pd
import numpy as np
from helper_functions import *
from sequence_functions import *
from time import time
from scipy.signal import sosfiltfilt, butter
from itertools import combinations
import matplotlib.pyplot as plt


class SequencePreprocessor:

    def __init__(self):
        '''
        This object is used to prepare the data for dicotomic pattern mining
        '''

        self.means = {}
        self.stds = {}
        self.feature_columns = []

        self.z_score_labels = None
        self.z_score_limits = None
        self.nan_label = None

    def process_data(self,
                     data,
                     static_columns,
                     columns,
                     raw,
                     smoothed,
                     first_order_difference,
                     feature_difference,
                     change_indirection,
                     max_time,
                     time_col,
                     stats_type,
                     truncate,
                     max_z_score,
                     min_z_score,
                     z_score_step,
                     limit_diff,
                     encode_nans=True,
                     fit=False,
                     verbose=False):

        feature_matrix = self.calculate_feature_columns(data=data,
                                                        static_columns=static_columns,
                                                        columns=columns,
                                                        raw=raw,
                                                        smoothed=smoothed,
                                                        first_order_difference=first_order_difference,
                                                        feature_difference=feature_difference,
                                                        change_indirection=change_indirection,
                                                        verbose=verbose,
                                                        fit=fit)

        data_z_scores = self.calculate_zscores(data=feature_matrix,
                                               max_time=max_time,
                                               time_col=time_col,
                                               stats_type=stats_type,
                                               truncate=truncate,
                                               fit=fit,
                                               verbose=verbose)

        sequence_data = self.discretize_zscore(data_z_scores=data_z_scores,
                                               max_z_score=max_z_score,
                                               min_z_score=min_z_score,
                                               step=z_score_step,
                                               limit_diff=limit_diff,
                                               encode_nans=encode_nans,
                                               verbose=verbose)

        return sequence_data

    def truncate_data(self,
                      data,
                      max_time,
                      time_col='HOURS'):

        data = data[data[time_col] <= max_time]

        return data

    def calculate_feature_columns(self,
                                  data,
                                  static_columns,
                                  columns,
                                  raw=True,
                                  smoothed=True,
                                  first_order_difference=True,
                                  feature_difference=True,
                                  change_indirection=True,
                                  verbose=False,
                                  fit=True):

        '''

        @param data:
        @param static_columns:
        @param columns:
        @param raw:
        @param smoothed:
        @param first_order_difference:
        @param feature_difference:
        @param change_indirection:
        @return:
        '''

        start_time = time()

        data = data.sort_values(['NUMBER', 'Time Stamp Norm']).reset_index(drop=True)
        patient_ids = data['NUMBER'].unique()

        feature_matrix = []
        feature_matrix.append(data[static_columns])

        if raw:
            feature_matrix.append(data[columns])
            if fit:
                self.feature_columns += columns

        if smoothed or first_order_difference or change_indirection:
            smoothed_data = []
            differenced_data = []
            changed_directiond_data = []
            for patient_id in patient_ids:
                if smoothed:
                    sos = butter(4, 0.05, output='sos')
                    filtered = pd.DataFrame(
                        sosfiltfilt(sos, data[data['NUMBER'] == patient_id][columns].ffill().bfill(), axis=0),
                        columns=columns, index=data[data['NUMBER'] == patient_id].index)
                    smoothed_data.append(filtered.add_suffix('_smoothed'))
                if first_order_difference:
                    differenced_data.append(
                        data[data['NUMBER'] == patient_id][columns].ffill().bfill().diff().fillna(0))
                if change_indirection:
                    changed_directiond_data.append(
                        data[data['NUMBER'] == patient_id][columns].ffill().bfill().diff().fillna(0))

            if smoothed:
                smoothed_data = pd.concat(smoothed_data, axis=0)
                feature_matrix.append(smoothed_data)
                if fit:
                    self.feature_columns += list(smoothed_data.columns)
            if first_order_difference:
                differenced_data = pd.concat(differenced_data, axis=0)
                differenced_data = differenced_data.add_suffix('_1st_order_differenced')
                feature_matrix.append(differenced_data)
                if fit:
                    self.feature_columns += list(differenced_data.columns)
            if change_indirection:
                changed_directiond_data = pd.concat(changed_directiond_data, axis=0)
                changed_directiond_data[changed_directiond_data > 0] = 1
                changed_directiond_data[changed_directiond_data < 0] = -1
                changed_directiond_data = changed_directiond_data.add_suffix('_direction')
                feature_matrix.append(changed_directiond_data)
                if fit:
                    self.feature_columns += list(changed_directiond_data.columns)

        if feature_difference:
            pairwise_combinations = list(combinations(columns, 2))
            feature_differenced_data = []
            for pair in pairwise_combinations:
                feature_differenced_data.append(pd.DataFrame(data[pair[0]].values - data[pair[1]].values,
                                                             columns=['_'.join(pair)],
                                                             index=data.index))

            feature_differenced_data = pd.concat(feature_differenced_data, axis=1)
            feature_matrix.append(feature_differenced_data)
            # print(sorted(list(feature_differenced_data.columns)))
            if fit:
                self.feature_columns += list(feature_differenced_data.columns)

        feature_matrix = pd.concat(feature_matrix, axis=1)

        if verbose:
            print(f'Completed generating the feature matrix in {time() - start_time:.2f}s')
        return feature_matrix

    def calculate_z_score_limits(self,
                                 max_z_score,
                                 min_z_score,
                                 step,
                                 limit_diff,
                                 encode_nans,
                                 verbose=False):

        z_score_limits = np.array(
            list(range(int(min_z_score / step), int(max_z_score / step) + 1, int(1 / limit_diff)))) * step

        z_score_labels = []
        for i in range(len(z_score_limits) - 1):
            z_score_labels.append(((z_score_limits[i + 1] - z_score_limits[i]) / 2) + z_score_limits[i])

        z_score_limits = np.insert(z_score_limits, 0, -1000000., axis=0)
        z_score_limits = np.insert(z_score_limits, z_score_limits.shape[0], 1000000., axis=0)
        z_score_labels = [z_score_labels[0] - step] + z_score_labels + [z_score_labels[-1] + step]
        z_score_labels = list(z_score_labels + np.abs(z_score_labels[0]) + 1)

        self.z_score_limits = z_score_limits
        self.z_score_labels = z_score_labels

        if encode_nans:
            self.nan_label = z_score_labels[-1] + 1

        return z_score_limits, z_score_labels

    def discretize_zscore(self,
                          data_z_scores,
                          max_z_score,
                          min_z_score,
                          step,
                          limit_diff,
                          encode_nans,
                          verbose=False):

        z_score_limits, z_score_labels = self.calculate_z_score_limits(max_z_score=max_z_score,
                                                                       min_z_score=min_z_score,
                                                                       step=step,
                                                                       limit_diff=limit_diff,
                                                                       encode_nans=encode_nans,
                                                                       verbose=verbose)

        data_z_scores_discretised = data_z_scores.copy()
        for i, label in enumerate(z_score_labels):
            for column in self.feature_columns:
                if i != len(z_score_labels) - 1:
                    idxs = data_z_scores[(data_z_scores[column] >= z_score_limits[i]) & (
                                data_z_scores[column] < z_score_limits[i + 1])].index
                    data_z_scores_discretised.loc[idxs, column] = label
                else:
                    idxs = data_z_scores[data_z_scores[column] >= z_score_limits[i]].index
                    data_z_scores_discretised.loc[idxs, column] = label

        if encode_nans:
            data_z_scores_discretised = data_z_scores_discretised.fillna(self.nan_label)

        return data_z_scores_discretised

    def calculate_zscores(self,
                          data,
                          max_time,
                          time_col='HOURS',
                          stats_type='truncated',
                          truncate=None,
                          fit=True,
                          verbose=False):

        start_time = time()

        if truncate:
            data_truncated = self.truncate_data(data=data,
                                                max_time=max_time,
                                                time_col=time_col)
        else:
            data_truncated = data.copy()

        data_z_scores = data_truncated.copy()

        for column in self.feature_columns:
            if stats_type == 'all':
                if fit:
                    self.means[column] = np.nanmean(data[column])
                    self.stds[column] = np.nanstd(data[column])
                data_z_scores[column] = (data[column] - self.means[column]) / self.stds[column]
            elif stats_type == 'truncated':
                if fit:
                    self.means[column] = np.nanmean(data_truncated[column])
                    self.stds[column] = np.nanstd(data_truncated[column])
                data_z_scores[column] = (data_truncated[column] - self.means[column]) / self.stds[column]

        if verbose:
            print(f'Completed generating the z_score_matrix in {time() - start_time:.2f}s')

        return data_z_scores.reset_index(drop=True)

    def create_sequence_dataframe(self,
                                  sequence_data,
                                  targets):

        sequence_dataframe = []

        patient_ids = sequence_data['NUMBER'].unique()

        for count, patient_id in enumerate(patient_ids):
            patient_data = sequence_data[sequence_data['NUMBER'] == patient_id].sort_values(['Time Stamp'])
            label = targets.loc[patient_id, 'LOS_binary']
            entry = self.create_sequence_entry(data=patient_data,
                                               label=label,
                                               feature_columns=self.feature_columns)

            sequence_dataframe.append(entry)

        if len(sequence_dataframe) > 0:
            sequence_dataframe = pd.concat(sequence_dataframe, axis=0).reset_index(drop=True)
        else:
            sequence_dataframe = None

        sequence_dataframe = sequence_dataframe.set_index('NUMBER')
        return sequence_dataframe


    def create_sequence_entry(self,
                              data,
                              label,
                              feature_columns):

        pattern_dataframe = []

        patient_id = data['NUMBER'].iloc[0]

        for column in feature_columns:
            pattern_dataframe_entry = {}
            pattern_dataframe_entry['event_sequence'] = [data[column].tolist()]
            pattern_dataframe_entry['label'] = label
            pattern_dataframe_entry['NUMBER'] = patient_id
            pattern_dataframe_entry['Measurement'] = column
            pattern_dataframe.append(pd.DataFrame.from_dict(pattern_dataframe_entry))

        if len(pattern_dataframe) > 0:
            pattern_dataframe = pd.concat(pattern_dataframe, axis=0).reset_index(drop=True)

        else:
            pattern_dataframe = pd.DataFrame([], columns=['event_sequence', 'label', 'NUMBER', 'Measurement'])

        return pattern_dataframe
