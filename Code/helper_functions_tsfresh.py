import umap
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
import DataLoader as DL
import networkx as nx
import pickle
from os import path
import datetime
from bisect import bisect_left
import matplotlib.pyplot as plt
import os
import statsmodels.api as sm
import time
from Dataset import Dataset
import tsfresh
from itertools import combinations
from scipy import stats
import pyinform
import statsmodels.api as sm
import random
import collections
import itertools
import seaborn as sns
import warnings
import textwrap

import torch


pd.options.mode.chained_assignment = None  # default='warn'

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, precision_recall_curve, average_precision_score

from helper_functions import *


def calculate_LOS_patient(data_patient, unit='s'):
    # print(data_patient)
    los = data_patient['Time Stamp'].iloc[-1] - data_patient['Time Stamp'].iloc[0]

    if unit == 's':
        los = los.total_seconds()
    elif unit == 'm':
        los = los.total_seconds() / 60
    elif unit == 'h':
        los = los.total_seconds() / 3600
    elif unit == 'd':
        los = los.total_seconds() / (3600 * 24)

    return los

def calculate_LOS_all_df(data, unit):
    numbers = []
    los_s = []

    target_ids = data['NUMBER'].unique()

    for target_id in target_ids:
        data_patient = data[data['NUMBER']==target_id]
        if data_patient is not None:
            numbers.append(target_id)
            los_s.append(calculate_LOS_patient(data_patient, unit=unit))

    data_los = pd.DataFrame(zip(numbers, los_s), columns=['NUMBER', 'LOS'])
    data_los = data_los.set_index(['NUMBER'])

    return data_los

def calculate_LOS_all_binary_df(data, unit, criterion, los_cutoff=None):

    data_los = calculate_LOS_all_df(data, unit)
    data_los['LOS_binary'] = 0
    data_los.loc[data_los[data_los['LOS']>=criterion].index, 'LOS_binary'] = 1
    if los_cutoff is not None:
        data_los = data_los[data_los['LOS'] >= los_cutoff]

    return data_los


def calculate_LOS_all(demographic_data, data_path_pysiology, unit):
    numbers = []
    los_s = []

    target_ids = demographic_data['NUMBER'].unique()

    for target_id in target_ids:
        data_patient = DL.load_individual_data(target_id=target_id, filepath=data_path_pysiology)
        if data_patient is not None:
            numbers.append(target_id)
            los_s.append(calculate_LOS_patient(data_patient, unit=unit))

    data_los = pd.DataFrame(zip(numbers, los_s), columns=['NUMBER', 'LOS'])
    demographic_data = pd.merge(demographic_data, data_los, on='NUMBER')

    return demographic_data

def calculate_LOS_all_binary(demographic_data, data_path_pysiology, unit, criterion, drop=True):

    demographic_data = calculate_LOS_all(demographic_data=demographic_data,
                                         data_path_pysiology=data_path_pysiology,
                                         unit=unit)

    demographic_data['LOS_binary'] = 0
    demographic_data.loc[demographic_data[demographic_data['LOS']>=criterion].index, 'LOS_binary'] = 1
    if drop:
        demographic_data = demographic_data.drop('LOS', axis=1)

    return demographic_data


def assign_center(demographic_data):
    demographic_data['CENTRE'] = ''

    # print(demographic_data)

    # patient_ids = demographic_data.index.unique()
    patient_ids = demographic_data['NUMBER'].unique()
    for patient_id in patient_ids:
        centre_code = patient_id[0]
        idx = demographic_data[demographic_data['NUMBER']==patient_id].index
        if centre_code == 'A':
            demographic_data.loc[idx, 'CENTRE'] = 'Edinburgh'
        elif centre_code == 'B':
            demographic_data.loc[idx, 'CENTRE'] = 'Glasgow'
        elif centre_code == 'C':
            demographic_data.loc[idx, 'CENTRE'] = 'Birmingham'
        elif centre_code == 'D':
            demographic_data.loc[idx, 'CENTRE'] = 'Riga'
        elif centre_code == 'E':
            demographic_data.loc[idx, 'CENTRE'] = 'Oxford'
        elif centre_code == 'F':
            demographic_data.loc[idx, 'CENTRE'] = 'Newcastle'
        elif centre_code == 'G':
            demographic_data.loc[idx, 'CENTRE'] = 'Liverpool'
        elif centre_code == 'H':
            demographic_data.loc[idx, 'CENTRE'] = 'Barcelona'
        elif centre_code == 'I':
            demographic_data.loc[idx, 'CENTRE'] = 'Nottingham'
        elif centre_code == 'J':
            demographic_data.loc[idx, 'CENTRE'] = 'Leuven'
        elif centre_code == 'K':
            demographic_data.loc[idx, 'CENTRE'] = 'Iasi'
        elif centre_code == 'L':
            demographic_data.loc[idx, 'CENTRE'] = 'Bristol'
        elif centre_code == 'M':
            demographic_data.loc[idx, 'CENTRE'] = 'London-StGeorge'
        elif centre_code == 'N':
            demographic_data.loc[idx, 'CENTRE'] = 'Manchester'
        elif centre_code == 'O':
            demographic_data.loc[idx, 'CENTRE'] = 'Bucharest'
        elif centre_code == 'P':
            demographic_data.loc[idx, 'CENTRE'] = 'Genova'
        elif centre_code == 'Q':
            demographic_data.loc[idx, 'CENTRE'] = 'Tubingen'
        elif centre_code == 'R':
            demographic_data.loc[idx, 'CENTRE'] = 'Uppsala'
        else:
            # print(demographic_data.loc[i, 'NUMBER'])
            demographic_data.loc[idx, 'CENTRE'] = 'Undefined'

    return demographic_data


def chunk_data_idx(data, time_column, chunk_size=1, cutoff_frac=0.5, frequency=1):
    """

    @param data: Input dataframe
    @param time_column: Time column to use for chunking, this should be numeric (i.e. cummulative hours) and not datetimes
    @param chunk_size: The size of the chunk in the same units as the time_column
    @param cutoff_frac: The fraction of data required in a chunk for it to be considered valid
    @param frequency:
    @return:
    """
    chunks_idx = []
    chunking_finished = False

    # Start time of the chunk in a specified time unit (probably hours)
    start_time = 0
    # Calculate the end time as the start time + the chunk size as long as they are in the same units
    end_time = start_time + chunk_size

    n_idx_chunk = frequency * chunk_size
    # Calculate the number of samples which are required for the chunk to be valid
    n_idx_cutoff = int(n_idx_chunk * cutoff_frac)

    # iterate until chunking has completed
    while not chunking_finished:
        #Check if the start time is less than the last time in the data
        if start_time < data.loc[data.index[-1], time_column]:
            #Select the chunk as the data from the start and before the end time
            current_chunk = data[(data[time_column] >= start_time) & (data[time_column] < end_time)]
            #If the length of the chunk is greater than the cutoff then include it, else exclude it
            if current_chunk.shape[0] >= n_idx_cutoff:
                chunks_idx.append(current_chunk.index)
            else:
                chunks_idx.append([])
            # update the start time of the new chunk to be the end time of the previous chunk
            start_time = end_time
            end_time = start_time + chunk_size
        # Reached the end of chunking
        else:
            chunking_finished = True

    return chunks_idx


def z_scores_chunked(data, chunks_idx, target_columns, time_column, physiology_group_stats):
    z_scores = {}

    data_sofar = pd.DataFrame([], columns=data.columns)

    data_mean = {}
    data_std = {}

    for chunk_i, chunk_idx in enumerate(chunks_idx):

        z_scores_measurements = {}
        if len(chunk_idx) > 0:
            y = data.loc[data.index[-1], 'HOURS'] - data.loc[chunk_idx[-1], 'HOURS']
        else:
            y = np.nan

        data_sofar = pd.concat([data_sofar, data.loc[chunk_idx, :].drop_duplicates()])
        data_subset = data.loc[chunk_idx, data.columns].drop_duplicates()

        for target_column in target_columns:

            # data_column = data_temp.copy().dropna(subset=target_column)

            if data_subset.loc[:, target_column].shape[0] > 3:

                if target_column not in data_mean.keys():
                    data_mean_val = np.mean(data_subset.loc[:, target_column])
                    if not np.isnan(data_mean_val):
                        data_mean[target_column] = [data_mean_val]
                    data_std[target_column] = [1]
                else:
                    data_mean_val = np.mean(data_subset.loc[:, target_column])
                    if not np.isnan(data_mean_val):
                        data_mean[target_column].append(data_mean_val)
                    data_std_val = np.std(data_subset.loc[:, target_column])
                    if not np.isnan(data_std_val):
                        data_std[target_column].append(data_std_val)

                spl_current = UnivariateSpline(data_subset.loc[:, time_column],
                                               data_subset.loc[:, target_column])

                # spl_all = UnivariateSpline(data_sofar.loc[:, time_column],
                #                            data_sofar.loc[:, target_column])

                spl_values = spl_current(data_subset.loc[:, time_column])
                # spl_all_values = spl_all(data_sofar.loc[:, time_column])

                residuals = data_subset.loc[:, target_column].values - spl_values

                data_values = data_subset.loc[:, target_column].values

                mu_window = np.mean(data_subset.loc[:, target_column])
                std_window = np.std(data_subset.loc[:, target_column])
                if std_window == 0:
                    std_window = 1

                mu_all = np.mean(data_sofar.loc[:, target_column])
                std_all = np.std(data_sofar.loc[:, target_column])
                if std_all == 0:
                    std_all = 1

                mu_residuals = np.mean(residuals)
                std_residuals = np.std(residuals)
                if std_residuals == 0:
                    std_residuals = 1

                z_score_current = (data_values - mu_window) / std_window
                z_score_current_spline = (spl_values - mu_window) / std_window
                z_score_all = (data_values - mu_all) / std_all
                z_score_all_spline = (spl_values - mu_all) / std_all
                z_score_patient = (data_values - physiology_group_stats['mean'][target_column].values[0]) / \
                                  physiology_group_stats['std'][target_column].values[0]
                z_score_patient_spline = (spl_values - physiology_group_stats['mean'][target_column].values[0]) / \
                                         physiology_group_stats['std'][target_column].values[0]
                z_score_residuals = (residuals - mu_residuals) / std_residuals

                if target_column in data_mean.keys():
                    if data_std[target_column][-1] == 0:
                        data_std[target_column][-1] = 1
                    if data_std[target_column][-1] == 0:
                        data_std[target_column][-1] = 1
                    z_score_mean = (data_mean[target_column][-1] - np.mean(data_mean[target_column])) / \
                                   data_std[target_column][-1]
                    z_score_mean_patient = (data_mean[target_column][-1] -
                                            physiology_group_stats['mean'][target_column].values[0]) / \
                                           physiology_group_stats['std'][target_column].values[0]
                else:
                    z_score_mean = np.nan
                    z_score_mean_patient = np.nan

                z_scores_features = {}
                z_scores_features['current'] = pd.Series(data=z_score_current, index=data_subset.loc[:, time_column])
                z_scores_features['current_spline'] = pd.Series(data=z_score_current_spline,
                                                                index=data_subset.loc[:, time_column])
                z_scores_features['all'] = pd.Series(data=z_score_all, index=data_subset.loc[:, time_column])
                z_scores_features['all_spline'] = pd.Series(data=z_score_all_spline,
                                                            index=data_subset.loc[:, time_column])
                z_scores_features['patient'] = pd.Series(data=z_score_patient, index=data_subset.loc[:, time_column])
                z_scores_features['patient_spline'] = pd.Series(data=z_score_patient_spline,
                                                                index=data_subset.loc[:, time_column])
                z_scores_features['residuals'] = pd.Series(data=z_score_residuals,
                                                           index=data_subset.loc[:, time_column])
                z_scores_features['mean'] = z_score_mean
                z_scores_features['mean_patient'] = z_score_mean_patient
                # z_scores_features['mean'] = pd.Series(data=z_score_mean, index=data_subset.loc[:, time_column])
                # z_scores_features['mean_patient'] = pd.Series(data=z_score_mean_patient, index=data_subset.loc[:, time_column])

            else:
                z_scores_features = {}
                z_scores_features['current'] = None
                z_scores_features['current_spline'] = None
                z_scores_features['all'] = None
                z_scores_features['all_spline'] = None
                z_scores_features['patient'] = None
                z_scores_features['patient_spline'] = None
                z_scores_features['residuals'] = None
                z_scores_features['mean'] = 0
                z_scores_features['mean_patient'] = 0

            z_scores_measurements[target_column] = z_scores_features

        z_scores[chunk_i] = z_scores_measurements
        z_scores[chunk_i]['y'] = y

    return z_scores


def z_scores_all(data, target_columns, time_column, physiology_group_stats, chunk_size=1):
    chunks_idx = chunk_data_idx(data, time_column=time_column, chunk_size=chunk_size)

    final_chunked_data = z_scores_chunked(data=data,
                                          chunks_idx=chunks_idx,
                                          target_columns=target_columns,
                                          time_column=time_column,
                                          physiology_group_stats=physiology_group_stats)

    return final_chunked_data


def graph_update(graph, data_series, label, label_range):
    current_label = 'START'
    graph.add_node(current_label, value=0, max=0, min=0, range=0)
    graph.add_node('END', value=0, max=0, min=0, range=0)
    # current_label = None
    edges = set()
    edge_counts = {}

    nodes = set()
    nodes_values = {}
    nodes_max = {}
    nodes_min = {}
    nodes_range = {}

    if data_series is not None:

        for i in range(data_series.shape[0]):

            count = 0
            label_found = False

            if not pd.isna(data_series.iloc[i]):
                while not label_found and count < len(label_range):

                    if data_series.iloc[i] < label_range[count]:
                        new_label = label + '_' + str(label_range[count])
                        value = label_range[count]
                        label_found = True
                    else:
                        count += 1

                if not label_found:
                    new_label = label + '_' + str(label_range[-1])
                    value = label_range[-1]

                if new_label not in nodes:
                    nodes.add(new_label)
                    nodes_values[new_label] = value
                    nodes_max[new_label] = value
                    nodes_min[new_label] = value
                    nodes_range[new_label] = nodes_max[new_label] - nodes_min[new_label]
                else:
                    if data_series.iloc[i] > nodes_max[new_label]:
                        nodes_max[new_label] = data_series.iloc[i]
                        nodes_range[new_label] = nodes_max[new_label] - nodes_min[new_label]
                    if data_series.iloc[i] < nodes_min[new_label]:
                        nodes_min[new_label] = data_series.iloc[i]
                        nodes_range[new_label] = nodes_max[new_label] - nodes_min[new_label]

                edge = (current_label, new_label)
                edges.add(edge)
                if edge not in edge_counts.keys():
                    edge_counts[edge] = 1
                else:
                    edge_counts[edge] += 1
                current_label = new_label

        for node in nodes:
            graph.add_node(node, value=nodes_values[node], max=nodes_max[node], min=nodes_min[node],
                           range=nodes_range[node])

        for edge in edges:
            graph.add_edge(edge[0], edge[1], count=edge_counts[edge])

    graph.add_edge(current_label, 'END', count=1)

    return graph


def graph_full(graph, final_chunked_data, i):
    # graph.add_node('START')
    # graph.add_node('END')

    for target in final_chunked_data.keys():
        # print('Target', target)

        if target != 'y':
            label = target + '_current'
            label_range = [-2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5]

            # Add all nodes to the graph even if there are no edges
            graph = graph_update(graph, final_chunked_data[target]['current'], label, label_range)

            label = target + '_current_spline'
            label_range = [-2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5]
            graph = graph_update(graph, final_chunked_data[target]['current_spline'], label, label_range)

            label = target + '_all'
            label_range = [-2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5]
            graph = graph_update(graph, final_chunked_data[target]['all'], label, label_range)

            label = target + '_all_spline'
            label_range = [-2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5]
            graph = graph_update(graph, final_chunked_data[target]['all_spline'], label, label_range)

            label = target + '_patient'
            label_range = [-2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5]
            graph = graph_update(graph, final_chunked_data[target]['patient'], label, label_range)

            label = target + '_patient_spline'
            label_range = [-2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5]
            graph = graph_update(graph, final_chunked_data[target]['patient_spline'], label, label_range)

            label = target + '_residuals'
            label_range = [-2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5]
            graph = graph_update(graph, final_chunked_data[target]['residuals'], label, label_range)

            # Need to give this the correct data
            graph.add_node(target + '_mean', value=final_chunked_data[target]['mean'], max=0, min=0,
                           range=0)

            graph.add_edge('START', target + '_mean', count=1)
            graph.add_edge(target + '_mean', 'END', count=1)

            graph.add_node(target + '_mean_patient', value=final_chunked_data[target]['mean_patient'], max=0, min=0,
                           range=0)

            graph.add_edge('START', target + '_mean_patient', count=1)
            graph.add_edge(target + '_mean_patient', 'END', count=1)

    y = final_chunked_data['y']

    return graph, y


def graph_all_patient(data,
                      data_statistics,
                      demographic_data,
                      patient_id,
                      target_columns,
                      time_column,
                      chunk_size):
    patient_data = data[data['NUMBER'] == patient_id].sort_values('Time Stamp')
    demographic_data_patient = demographic_data[demographic_data['NUMBER'] == patient_id]

    demographic_columns = ['AGEYR', 'SEX_Female', 'SEX_Male', 'EYE_1.0', 'EYE_2.0', 'EYE_3.0', 'EYE_4.0', 'VERBAL_1.0',
                           'VERBAL_2.0', 'VERBAL_3.0', 'VERBAL_4.0', 'VERBAL_5.0', 'VERBAL_6.0', 'MOTOR_1.0',
                           'MOTOR_2.0', 'MOTOR_3.0', 'MOTOR_4.0', 'MOTOR_5.0', 'MOTOR_6.0', 'GCS_3.0', 'GCS_4.0',
                           'GCS_5.0', 'GCS_6.0', 'GCS_7.0', 'GCS_8.0', 'GCS_9.0', 'GCS_10.0', 'GCS_11.0', 'GCS_12.0',
                           'GCS_13.0', 'GCS_14.0', 'GCS_15.0', 'PUPIL_REACT_Both equal and reacting',
                           'PUPIL_REACT_Neither reacting', 'PUPIL_REACT_One reacting',
                           'PUPIL_REACT_Unequal and reacting', 'PUPIL_REACT_both equal and reacting',
                           'PUPIL_REACT_local factors affecting assessment', 'AGECAT_0-4 years', 'AGECAT_5-12 years',
                           'AGECAT_>=14 years']

    demographic_data_patient = demographic_data_patient.loc[:, demographic_columns].values

    graphs = []
    graph_ids = []
    y_list = []

    z_scores = z_scores_all(patient_data,
                            target_columns,
                            time_column,
                            physiology_group_stats=data_statistics,
                            chunk_size=chunk_size)

    for i, key in enumerate(z_scores.keys()):
        graph = nx.DiGraph(patient_id=patient_id, demographic_data=demographic_data_patient)
        graph, y = graph_full(graph, final_chunked_data=z_scores[key], i=i)
        graph_id = patient_id + '_' + str(i)

        graphs.append(graph)
        graph_ids.append(graph_id)
        y_list.append(y)

    return graphs, graph_ids, y_list, z_scores


def file_save(data, filename, file_path):
    filename = path.join(file_path, filename)
    with open(filename, 'wb') as f:
        pickle.dump(data, f)


def file_open(filename, file_path):
    filename = path.join(file_path, filename)
    with open(filename, 'rb') as f:
        data = pickle.load(f)

    return data


def calculate_physiological_stats(demographic_data, physiological_data, target_columns):
    unique_ids = list(demographic_data['NUMBER'].unique())
    physiological_data = physiological_data[physiological_data['NUMBER'].isin(unique_ids)]

    statistics = {}
    mean_list = []
    std_list = []

    for column in target_columns:
        mean_list.append(np.mean(physiological_data[column]))
        std_list.append(np.std(physiological_data[column]))

    statistics['mean'] = pd.DataFrame([mean_list], columns=target_columns)
    statistics['std'] = pd.DataFrame([std_list], columns=target_columns)

    return statistics


def assign_age_category(data):
    data['AGECAT'] = ''
    data['AGECODE'] = 0

    data.loc[data[data['AGEYR'] < 5].index, 'AGECAT'] = '0-4 years'
    data.loc[data[(data['AGEYR'] >= 5) & (data['AGEYR'] < 13)].index, 'AGECAT'] = '5-12 years'
    data.loc[data[data['AGEYR'] >= 13].index, 'AGECAT'] = '>=13 years'

    data.loc[data[data['AGEYR'] < 5].index, 'AGECODE'] = 0
    data.loc[data[(data['AGEYR'] >= 5) & (data['AGEYR'] < 13)].index, 'AGECODE'] = 1
    data.loc[data[data['AGEYR'] >= 13].index, 'AGECODE'] = 2

    return data


def assign_gcs_category(data):
    data['GCSCAT'] = ''
    data['GCSCODE'] = 0

    data.loc[data[data['GCS'] < 9].index, 'GCSCAT'] = 'GCS <= 8'
    data.loc[data[(data['GCS'] >= 9) & (data['GCS'] < 13)].index, 'GCSCAT'] = 'GCS 9-12'
    data.loc[data[data['GCS'] >= 13].index, 'GCSCAT'] = 'GCS >= 13'

    data.loc[data[data['GCS'] < 9].index, 'GCSCODE'] = 0
    data.loc[data[(data['GCS'] >= 9) & (data['GCS'] < 13)].index, 'GCSCODE'] = 1
    data.loc[data[data['GCS'] >= 13].index, 'GCSCODE'] = 2

    return data

def add_time_from_injury(data, physiology_data, min=0, max=300):

    patient_ids_demographic = list(data['NUMBER'].unique())
    patient_ids_phys = list(physiology_data['NUMBER'].unique())
    patient_ids_demographic.sort()
    patient_ids_phys.sort()

    data['TimeToHospital'] = np.nan
    data['TimeToHospitalHours'] = np.nan

    patient_ids = set(patient_ids_demographic).intersection(set(patient_ids_phys))
    for patient_id in patient_ids:
        # print(patient_id)
        # print(data[physiology_data['NUMBER']==patient_id])
        starttime = physiology_data[physiology_data['NUMBER']==patient_id]['Time Stamp'].iloc[0]
        injurytime = data[data['NUMBER']==patient_id]['DateOfInjury'].iloc[0]
        data.loc[data[data['NUMBER']==patient_id].index, 'TimeToHospital'] = pd.Timestamp(starttime) - pd.Timestamp(injurytime)
        data.loc[data[data['NUMBER']==patient_id].index, 'TimeToHospitalHours'] = (pd.Timestamp(starttime) - pd.Timestamp(injurytime)).total_seconds()/60/60

    data.loc[data[data['TimeToHospitalHours'] < min].index, 'TimeToHospitalHours'] = min
    data.loc[data[data['TimeToHospitalHours'] > max].index, 'TimeToHospitalHours'] = max
    return data

def find_path_demogrphics():
    folder_path = path.join(path.dirname(path.dirname(__file__)), 'Data', 'DEMOGRAPHICS')

    return folder_path


def find_path_data():
    folder_path = path.join(path.dirname(path.dirname(__file__)), 'Data')

    return folder_path


def find_path_processed():
    folder_path = path.join(path.dirname(path.dirname(__file__)), 'Processed')

    return folder_path


def find_path_experiments():
    folder_path = path.join(path.dirname(path.dirname(__file__)), 'Experiments')

    return folder_path


def find_path_physiology():
    folder_path = path.join(path.dirname(path.dirname(__file__)), 'Data', 'MINUTE_BY_MINUTE', 'All_processed')

    return folder_path

def find_path_physiology_cleaned():
    folder_path = path.join(path.dirname(path.dirname(__file__)), 'Data', 'MINUTE_BY_MINUTE', 'All_cleaned')

    return folder_path


def find_path_processed():
    folder_path = path.join(path.dirname(path.dirname(__file__)), 'Processed')

    return folder_path


def save_physiology(data):

    for patient_id in data['NUMBER'].unique():
        patient_data = data[data['NUMBER']==patient_id]

        patient_data.to_csv(path.join(find_path_physiology_cleaned(), patient_id +'.csv'), index=False)


def clean_physiology(data, imputation_method='ffill'):
    data_cleaned = []

    for patient in data['NUMBER'].unique():
        data_patient = data[data['NUMBER'] == patient]
        for column in data_patient.columns:
            initial_index = data_patient[column].first_valid_index()
            final_index = data_patient[column].last_valid_index()
            data_patient.loc[initial_index:final_index, column] = data_patient.loc[initial_index:final_index,
                                                                  column].fillna(method=imputation_method)
        data_cleaned.append(data_patient)

    data = pd.concat(data_cleaned, axis=0).reset_index(drop=True)

    return data


def demographic_onehot(demographic_data, onehot_columns):
    demographic_data_onehot = demographic_data.copy()
    demographic_data_onehot = pd.get_dummies(demographic_data_onehot, columns=onehot_columns)

    return demographic_data_onehot


def calculate_time_until_discharge(data_physiology_patient, rounding=False):
    if rounding:
        los = calculate_LOS_patient(data_physiology_patient, unit='s')
        data_physiology_patient['TUD_s'] = np.round(los - data_physiology_patient.loc[:, 'SECONDS'], decimals=0)
        los = calculate_LOS_patient(data_physiology_patient, unit='m')
        data_physiology_patient['TUD_m'] = np.round(los - data_physiology_patient.loc[:, 'MINUTES'], decimals=0)
        los = calculate_LOS_patient(data_physiology_patient, unit='h')
        data_physiology_patient['TUD_h'] = np.round(los - data_physiology_patient.loc[:, 'HOURS'], decimals=0)
        los = calculate_LOS_patient(data_physiology_patient, unit='d')
        data_physiology_patient['TUD_d'] = np.round(los - data_physiology_patient.loc[:, 'DAYS'], decimals=0)
    else:
        los = calculate_LOS_patient(data_physiology_patient, unit='s')
        data_physiology_patient['TUD_s'] = los - data_physiology_patient.loc[:, 'SECONDS']
        los = calculate_LOS_patient(data_physiology_patient, unit='m')
        data_physiology_patient['TUD_m'] = los - data_physiology_patient.loc[:, 'MINUTES']
        los = calculate_LOS_patient(data_physiology_patient, unit='h')
        data_physiology_patient['TUD_h'] = los - data_physiology_patient.loc[:, 'HOURS']
        los = calculate_LOS_patient(data_physiology_patient, unit='d')
        data_physiology_patient['TUD_d'] = los - data_physiology_patient.loc[:, 'DAYS']

    return data_physiology_patient


def calculate_time_until_discharge_all(data_physiology, rounding=True):
    patient_ids = data_physiology['NUMBER'].unique()
    final_data = []

    for patient_id in patient_ids:
        data_physiology_patient = data_physiology[data_physiology['NUMBER'] == patient_id]
        columns = list(data_physiology_patient.columns)
        columns.remove('Time Stamp')
        columns.remove('Time Stamp Norm')
        columns.remove('NUMBER')
        data_physiology_patient = calculate_time_until_discharge(data_physiology_patient, rounding=True).sort_values(
            'Time Stamp')
        # data_physiology_patient.to_csv(os.path.join(find_path_processed(), 'patient_data.csv'))
        # data_physiology_patient[columns] = data_physiology_patient[columns].fillna(value=0)
        final_data.append(data_physiology_patient)

    final_data = pd.concat(final_data, axis=0).reset_index(drop=True)

    return final_data


def aggregate_chunk(data_chunk, aggregation_columns, static_columns, aggregation_type='mean'):
    if aggregation_type == 'mean':
        data_agg_center = np.mean(data_chunk.loc[:, aggregation_columns], axis=0)
    if aggregation_type == 'median':
        data_agg_center = np.median(data_chunk.loc[:, aggregation_columns], axis=0)

    data_agg_spread = np.std(data_chunk.loc[:, aggregation_columns], axis=0)
    data_agg_range = np.max(data_chunk.loc[:, aggregation_columns], axis=0) - np.min(
        data_chunk.loc[:, aggregation_columns], axis=0)

    center_columns = []
    spread_columns = []
    range_columns = []
    for column in aggregation_columns:
        center_columns.append(column + '_center')
        spread_columns.append(column + '_spread')
        range_columns.append(column + '_range')

    data_agg_center = pd.DataFrame(data_agg_center.reshape((1, -1)), columns=center_columns)
    data_agg_spread = pd.DataFrame(data_agg_spread.values.reshape((1, -1)), columns=spread_columns)
    data_agg_range = pd.DataFrame(data_agg_range.values.reshape((1, -1)), columns=range_columns)

    data_static = data_chunk.loc[data_chunk.index[-1], static_columns].reset_index(drop=True)
    data_static = pd.DataFrame(data_static.values.reshape((1, -1)), columns=static_columns)
    data_agg = pd.concat([data_agg_center, data_agg_spread, data_agg_range, data_static], axis=1).reset_index(drop=True)

    return data_agg


def aggregate_panel_data(data, aggregation_columns, static_columns, aggregation_type='mean', time_column='HOURS',
                         chunk_size=1):
    chunks_idxs = chunk_data_idx(data, time_column=time_column, chunk_size=chunk_size)
    data_chunked = []

    for chunk_idx in chunks_idxs:
        if len(chunk_idx > 0):
            data_chunked.append(
                aggregate_chunk(data.loc[chunk_idx, :], aggregation_columns, static_columns, aggregation_type))
        else:
            pass

    final_data = pd.concat(data_chunked, axis=0).sort_values(time_column).reset_index(drop=True)

    return final_data


def aggregate_panel_data_all(data, aggregation_columns, static_columns, aggregation_type='mean', time_column='HOURS',
                             chunk_size=1):
    patient_ids = data['NUMBER'].unique()

    final_data = []

    for patient_id in patient_ids:
        patient_data = data[data['NUMBER'] == patient_id]
        final_data.append(
            aggregate_panel_data(patient_data, aggregation_columns, static_columns, aggregation_type=aggregation_type,
                                 time_column=time_column, chunk_size=chunk_size))

    final_data = pd.concat(final_data, axis=0).reset_index(drop=True)

    return final_data


def apply_alarm(data, target_column, limit, limit_type):
    alarm_column = target_column + '_' + limit_type
    alarm_column_limit = target_column + '_' + limit_type + '_limit'

    if alarm_column not in data.columns:
        data[alarm_column] = 0
    if alarm_column_limit not in data.columns:
        data[alarm_column_limit] = limit

    if limit_type == 'upper':
        data.loc[data[data[target_column] >= limit].index, alarm_column] = 1
    elif limit_type == 'lower':
        data.loc[data[data[target_column] <= limit].index, alarm_column] = 1

    return data


def apply_all_alarms(data, alarms):
    for target_column in alarms.keys():
        limit_upper = alarms[target_column]['limit_upper']
        limit_lower = alarms[target_column]['limit_lower']

        if limit_upper is not None:
            data = apply_alarm(data=data, target_column=target_column, limit=limit_upper, limit_type='upper')

        if limit_lower is not None:
            data = apply_alarm(data=data, target_column=target_column, limit=limit_lower, limit_type='lower')

    return data


def process_data_all_refactored(data_physiology,
                                data_demographic,
                                data_demographic_onehot,
                                physiology_limits,
                                feature_columns,
                                generate_features=True,
                                time_column='DAYS',
                                time_chunk_size=1,
                                binary_classification_split=4,
                                fill_na_features=True,
                                include_all=True,
                                smoothing=False,
                                save=True,
                                data_path_processed=None,
                                save_freq=10):


    ##### Parameters #####
    max_days = 10

    lowess = sm.nonparametric.lowess
    frac = 0.01


    # Create a folder and set the new path for the data to be saved in
    # First check if the folder exists

    if generate_features:
        folder_name = f'data_chunked_{time_chunk_size}{time_column}'
    else:
        folder_name = f'data_chunked_{time_chunk_size}{time_column}_raw'
    folder_path = path.join(data_path_processed, folder_name)

    if not path.exists(folder_path):
        os.mkdir(folder_path)

    # Get the patient_ids
    patient_ids = data_physiology['NUMBER'].unique()

    time_total = 0
    processed_rows = 0
    total_rows = data_physiology.shape[0]

    graphs_data = {}
    panel_data = {}

    # for every patient:
    for n_patient, patient_id in enumerate(patient_ids):

        #start a timer for the patient
        time_start = time.time()

        patient_age = data_demographic[data_demographic['NUMBER'] == patient_id]['AGEYR'].values[0]

        if patient_age < 1:
            patient_age = 1

        if patient_age > 15:
            patient_age = 15

        # filter the patient data
        patient_data = data_physiology[data_physiology['NUMBER'] == patient_id]

        # 1. Split data into chunks - A chunk should be invalid if half of the data is missing! This needs implementing
        patient_data_chunks = chunk_data_idx(patient_data, time_column=time_column, chunk_size=time_chunk_size)

        patient_data_demographic_onehot = data_demographic_onehot[data_demographic_onehot['NUMBER'] == patient_id].reset_index(drop=True)

        patient_data_demographic_onehot = patient_data_demographic_onehot.drop(['NUMBER'], axis=1)

        los_static = calculate_LOS_patient(patient_data, start_index=patient_data_chunks[0][0], unit='d')
        los_static_round = round(los_static)

        if los_static >= binary_classification_split:
            los_binary_static = 1
        else:
            los_binary_static = 0

        patient_data_chunked['patients']['los_static'] = los_static
        patient_data_chunked['patients']['los_static_round'] = los_static_round
        patient_data_chunked['patients']['los_binary_static'] = los_binary_static

        patient_data_chunked['patients']['los_static_1day'] = calculate_los_binary(los_static, threshold=1)
        patient_data_chunked['patients']['los_static_2day'] = calculate_los_binary(los_static, threshold=2)
        patient_data_chunked['patients']['los_static_3day'] = calculate_los_binary(los_static, threshold=3)
        patient_data_chunked['patients']['los_static_4day'] = calculate_los_binary(los_static, threshold=4)
        patient_data_chunked['patients']['los_static_5day'] = calculate_los_binary(los_static, threshold=5)
        patient_data_chunked['patients']['los_static_6day'] = calculate_los_binary(los_static, threshold=6)
        patient_data_chunked['patients']['los_static_7day'] = calculate_los_binary(los_static, threshold=7)
        patient_data_chunked['patients']['los_static_8day'] = calculate_los_binary(los_static, threshold=8)
        patient_data_chunked['patients']['los_static_9day'] = calculate_los_binary(los_static, threshold=9)
        patient_data_chunked['patients']['los_static_10day'] = calculate_los_binary(los_static, threshold=10)




def process_data_all(data_physiology,
                     data_demographic,
                     data_demographic_onehot,
                     physiology_limits,
                     feature_columns,
                     generate_features=True,
                     time_column='DAYS',
                     time_chunk_size=1,
                     binary_classification_split=4,
                     fill_na_features=True,
                     include_all=True,
                     smoothing=False,
                     save=True,
                     data_path_processed=None,
                     save_freq=10):
    '''
    For every patient in the dataset
    2. Split the data into chunks (based on the time_chunk_size)
    2. Check if missing data needs to imputed, initially do this with a ffil method
    3. Compute the time series features for each chunk over each column
    4. Convert this into a  panel dataset. Join this with the demographic data.
    5. Create a dataset of the first N hours and convert this into a features dataset.
    5. Convert this into a graph dataset.
    6. Create two output datasets:
        a) Dynamic consisting of time until discharge at each point (min, hour, day)
        b) Initial LOS based on first Nhr
    7 Link the output datasets and the graph based datasets
    :param data_physiology:
    :param data_demographic:
    :param data_demographic_onehot:
    :param aggregate_columns:
    :param time_column:
    :param aggregation_type:
    :param time_chunk_size:
    :return:
    '''

    # Create a folder and set the new path for the data to be saved in
    # First check if the folder exists

    if generate_features:
        folder_name = f'data_chunked_{time_chunk_size}{time_column}'
    else:
        folder_name = f'data_chunked_{time_chunk_size}{time_column}_raw'
    folder_path = path.join(data_path_processed, folder_name)

    if not path.exists(folder_path):
        os.mkdir(folder_path)

    # For every patient
    patient_ids = data_physiology['NUMBER'].unique()

    time_total = 0
    processed_rows = 0
    total_rows = data_physiology.shape[0]

    max_days = 10

    lowess = sm.nonparametric.lowess
    frac = 0.01

    for n_patient, patient_id in enumerate(patient_ids):

        patient_age = data_demographic[data_demographic['NUMBER'] == patient_id]['AGEYR'].values[0]

        if patient_age < 1:
            patient_age = 1

        if patient_age > 15:
            patient_age = 15

        patient_data_chunked = {}
        patient_data_chunked['patients'] = {}
        patient_data_chunked['graphs'] = {}
        patient_data_chunked['panel_data'] = []
        patient_data_chunked['demographic_data'] = data_demographic
        patient_data_chunked['demographic_data_onehot'] = data_demographic_onehot
        patient_data_chunked['Dataset'] = Dataset()
        patient_data_chunked['time_column'] = time_column
        patient_data_chunked['time_chunk_size'] = time_chunk_size
        patient_data_chunked['binary_classification_split'] = binary_classification_split
        patient_data_chunked['fill_na_features'] = fill_na_features

        panel_data_list = []

        time_start = time.time()

        patient_data = data_physiology[data_physiology['NUMBER'] == patient_id]

        # 1. Split data into chunks
        patient_data_chunks = chunk_data_idx(patient_data, time_column=time_column, chunk_size=time_chunk_size)

        patient_data_demographic_onehot = data_demographic_onehot[
            data_demographic_onehot['NUMBER'] == patient_id].reset_index(drop=True)

        patient_data_demographic_onehot = patient_data_demographic_onehot.drop(['NUMBER'], axis=1)

        los_static = calculate_LOS_patient(patient_data, start_index=patient_data_chunks[0][0], unit='d')
        los_static_round = round(los_static)

        if los_static >= binary_classification_split:
            los_binary_static = 1
        else:
            los_binary_static = 0

        patient_data_chunked['patients']['los_static'] = los_static
        patient_data_chunked['patients']['los_static_round'] = los_static_round
        patient_data_chunked['patients']['los_binary_static'] = los_binary_static

        patient_data_chunked['patients']['los_static_1day'] = calculate_los_binary(los_static, threshold=1)
        patient_data_chunked['patients']['los_static_2day'] = calculate_los_binary(los_static, threshold=2)
        patient_data_chunked['patients']['los_static_3day'] = calculate_los_binary(los_static, threshold=3)
        patient_data_chunked['patients']['los_static_4day'] = calculate_los_binary(los_static, threshold=4)
        patient_data_chunked['patients']['los_static_5day'] = calculate_los_binary(los_static, threshold=5)
        patient_data_chunked['patients']['los_static_6day'] = calculate_los_binary(los_static, threshold=6)
        patient_data_chunked['patients']['los_static_7day'] = calculate_los_binary(los_static, threshold=7)
        patient_data_chunked['patients']['los_static_8day'] = calculate_los_binary(los_static, threshold=8)
        patient_data_chunked['patients']['los_static_9day'] = calculate_los_binary(los_static, threshold=9)
        patient_data_chunked['patients']['los_static_10day'] = calculate_los_binary(los_static, threshold=10)

        for i, chunk_idx in enumerate(patient_data_chunks):

            print(f'Processing patient ID {patient_id} and chunk {i + 1} of {len(patient_data_chunks)}')
            time_val = (i + 1) * time_chunk_size
            graph_id = patient_id + '_' + str(i)

            patient_data_chunked['patients'][i] = {}
            patient_data_chunked['patients'][i]['graph_id'] = graph_id  # Graph id

            # Collect the data for the patient data chunk
            patient_data_chunk = patient_data.loc[chunk_idx, :]

            # Collect the data for the all the patient data until the end of the current chunk.
            if len(chunk_idx) > 0:
                patient_data_allsofar = patient_data.loc[:chunk_idx[-1], :]
            else:
                patient_data_allsofar = pd.DataFrame()

            # Find out which measurements contain readings in the chunk
            feature_columns_chunk = feature_columns.copy()

            removal_columns = []
            for column in feature_columns_chunk:

                # Check if the measurements only contain null values
                if patient_data_chunk[column].isnull().all():
                    removal_columns.append(column)

                else:
                    # Check if the measurements are only zeros
                    if patient_data_chunk[column].max() == 0 and patient_data_chunk[column].min() == 0:
                        removal_columns.append(column)

                    # Check again for only null measurements
                    if patient_data_chunk[column].dropna().shape[0] <= 1:
                        removal_columns.append(column)

            # Remove the unused measurements.
            for column in removal_columns:
                if column in feature_columns_chunk:
                    feature_columns_chunk.remove(column)

            # Create two dictionaries to contain the measurements, one with NA values removed and one with them kept.
            # Would it be better to use only one dictionary and ffill / bfill the NA values or look at a better imputation
            # strategy?
            patient_data_dict = {}
            patient_data_dict_withna = {}

            # For each measurement create a new dataframe containing the raw timeseries and the smoothed time series.
            # This is repeated for each of the measurements with and without NA values removed.
            for column in feature_columns_chunk:
                # Specify the columns of the dataframe that need extracting
                column_timeseries = ['Time Stamp', 'NUMBER'] + [column]
                # Extract the
                data_timeseries = patient_data_chunk[column_timeseries]
                data_timeseries = data_timeseries.rename({column: 'value'}, axis=1)
                data_timeseries.index = pd.DatetimeIndex(data_timeseries['Time Stamp'])
                patient_data_dict_withna[column] = data_timeseries
                patient_data_dict[column] = data_timeseries.dropna()
                if smoothing:
                    time_index = list(range(patient_data_dict_withna[column].shape[0]))
                    data_temp = patient_data_dict_withna[column]['value'].copy()
                    data_temp = data_temp.fillna(method='ffill').fillna(method='bfill')
                    patient_data_dict_withna[column]['value'] = lowess(data_temp, time_index, frac=frac)[:, 1]
                    time_index = list(range(patient_data_dict[column].shape[0]))
                    data_temp = patient_data_dict[column]['value'].copy()
                    patient_data_dict[column]['value'] = lowess(data_temp, time_index, frac=frac)[:, 1]

            if include_all:
                patient_data_dict_full = {}
                patient_data_dict_full_withna = {}

                for column in feature_columns_chunk:
                    column_timeseries = ['Time Stamp', 'NUMBER'] + [column]
                    data_timeseries = patient_data_allsofar[column_timeseries]
                    data_timeseries = data_timeseries.rename({column: 'value'}, axis=1)
                    data_timeseries.index = pd.DatetimeIndex(data_timeseries['Time Stamp'])
                    patient_data_dict_full_withna[column] = data_timeseries
                    patient_data_dict_full[column] = data_timeseries.dropna()
                    if smoothing:
                        time_index = list(range(patient_data_dict_full_withna[column].shape[0]))
                        data_temp = patient_data_dict_full_withna[column]['value'].copy()
                        data_temp = data_temp.fillna(method='ffill').fillna(method='bfill')
                        patient_data_dict_full_withna[column] = lowess(data_temp, time_index, frac=frac)[:, 1]
                        time_index = list(range(patient_data_dict_full[column].shape[0]))
                        data_temp = patient_data_dict_full[column]['value'].copy()
                        patient_data_dict_full[column]['value'] = lowess(data_temp, time_index, frac=frac)[:, 1]

            patient_data_chunked['patients'][i]['feature_columns'] = feature_columns_chunk

            # feature_columns_all = feature_columns_chunk + ['Time Stamp', 'NUMBER']

            if len(patient_data_dict.keys()) > 0:

                # For each feature binary encode whether the measurement is active
                # This is currently not used!!!!
                binary_encoded_features = []
                binary_encoded_feature_names = []
                for column in feature_columns_chunk:
                    binary_encoded_feature_names.append(column + '_measurement_active')
                    if column in patient_data_dict_withna.keys():
                        # print(column, patient_data_dict[column].to_numpy().shape)
                        if np.count_nonzero(patient_data_dict_withna[column]['value'].to_numpy()) > 0:
                            binary_encoded_features.append(1)
                        else:
                            binary_encoded_features.append(0)
                    else:
                        binary_encoded_features.append(0)

                if generate_features:
                    extracted_features = tsfresh.extract_features(patient_data_dict,
                                                                  column_id='NUMBER',
                                                                  column_kind=None,
                                                                  column_value="value",
                                                                  disable_progressbar=True).reset_index(drop=True)

                    extracted_features = extracted_features.add_suffix('_chunk')
                    extracted_features = extracted_features.sort_index(axis=1)

                    if include_all:
                        extracted_features_all = tsfresh.extract_features(patient_data_dict_full,
                                                                          column_id='NUMBER',
                                                                          column_kind=None,
                                                                          column_value="value",
                                                                          disable_progressbar=False,
                                                                          show_warnings=True,
                                                                          n_jobs=0).reset_index(drop=True)

                        extracted_features_all = extracted_features_all.add_suffix('_all')
                        extracted_features_all = extracted_features_all.sort_index(axis=1)

                        extracted_features = pd.concat([extracted_features, extracted_features_all], axis=1)

                else:
                    extracted_features = None
                # start_time_temp = time.time()

                if extracted_features is not None:
                    extracted_features['graph_id'] = graph_id
                else:
                    extracted_features = pd.DataFrame([graph_id], columns=['graph_id'])
                extracted_features['time_index'] = time_val
                extracted_features['order_index'] = i
                extracted_features['NUMBER'] = patient_id

                los_dynamic = calculate_LOS_patient(patient_data, start_index=chunk_idx[-1], unit='d')
                los_dynamic_round = round(los_dynamic)

                if los_dynamic >= binary_classification_split:
                    los_binary_los_dynamic = 1
                else:
                    los_binary_los_dynamic = 0

                extracted_features['los_static'] = los_static
                extracted_features['los_static_round'] = los_static_round
                extracted_features['los_binary_static'] = los_binary_static

                extracted_features['los_static_1day'] = calculate_los_binary(los_static, threshold=1)
                extracted_features['los_static_2day'] = calculate_los_binary(los_static, threshold=2)
                extracted_features['los_static_3day'] = calculate_los_binary(los_static, threshold=3)
                extracted_features['los_static_4day'] = calculate_los_binary(los_static, threshold=4)
                extracted_features['los_static_5day'] = calculate_los_binary(los_static, threshold=5)
                extracted_features['los_static_6day'] = calculate_los_binary(los_static, threshold=6)
                extracted_features['los_static_7day'] = calculate_los_binary(los_static, threshold=7)
                extracted_features['los_static_8day'] = calculate_los_binary(los_static, threshold=8)
                extracted_features['los_static_9day'] = calculate_los_binary(los_static, threshold=9)
                extracted_features['los_static_10day'] = calculate_los_binary(los_static, threshold=10)

                extracted_features['los_dynamic'] = los_dynamic
                extracted_features['los_dynamic_round'] = los_dynamic_round
                extracted_features['los_binary_los_dynamic'] = los_binary_los_dynamic

                extracted_features['los_dynamic_1day'] = calculate_los_binary(los_dynamic, threshold=1)
                extracted_features['los_dynamic_2day'] = calculate_los_binary(los_dynamic, threshold=2)
                extracted_features['los_dynamic_3day'] = calculate_los_binary(los_dynamic, threshold=3)
                extracted_features['los_dynamic_4day'] = calculate_los_binary(los_dynamic, threshold=4)
                extracted_features['los_dynamic_5day'] = calculate_los_binary(los_dynamic, threshold=5)
                extracted_features['los_dynamic_6day'] = calculate_los_binary(los_dynamic, threshold=6)
                extracted_features['los_dynamic_7day'] = calculate_los_binary(los_dynamic, threshold=7)
                extracted_features['los_dynamic_8day'] = calculate_los_binary(los_dynamic, threshold=8)
                extracted_features['los_dynamic_9day'] = calculate_los_binary(los_dynamic, threshold=9)
                extracted_features['los_dynamic_10day'] = calculate_los_binary(los_dynamic, threshold=10)

                if fill_na_features:
                    extracted_features = extracted_features.fillna(0)

                # start_time_temp = time.time()
                manual_node_features = []
                manual_node_features_all = []
                levels = ['low', 'high']
                for column in feature_columns_chunk:
                    for k, level in enumerate(levels):
                        if k == 0:
                            calculate_stats = True
                        else:
                            calculate_stats = False

                        manual_node_feature_results = calculate_node_features(node=column,
                                                                              data_dict=patient_data_dict,
                                                                              insult_limits=physiology_limits,
                                                                              insult_limit_type=level,
                                                                              age=patient_age,
                                                                              calculate_stats=calculate_stats,
                                                                              insult_limit_threshold_time=5,
                                                                              insult_limit_stabilisation_time=5)

                        manual_node_features.append(manual_node_feature_results.add_suffix('_chunk'))

                        if include_all:
                            manual_node_feature_results_all = calculate_node_features(node=column,
                                                                                      data_dict=patient_data_dict_full,
                                                                                      insult_limits=physiology_limits,
                                                                                      insult_limit_type=level,
                                                                                      age=patient_age,
                                                                                      calculate_stats=calculate_stats,
                                                                                      insult_limit_threshold_time=5,
                                                                                      insult_limit_stabilisation_time=5)

                            manual_node_features_all.append(manual_node_feature_results_all.add_suffix('all'))

                manual_node_features = pd.concat(manual_node_features, axis=1)
                extracted_features = pd.concat([extracted_features, manual_node_features], axis=1)

                if include_all:
                    manual_node_features_all = pd.concat(manual_node_features_all, axis=1)
                    extracted_features = pd.concat([extracted_features, manual_node_features_all], axis=1)

                G = nx.Graph()

                for column in feature_columns_chunk:
                    extracted_features_columns = [col for col in extracted_features.columns if column in col]
                    # print(extracted_features_columns)
                    G.add_node(column, data=extracted_features[extracted_features_columns].values)

                edges = combinations(feature_columns_chunk, 2)
                edge_features_all = []
                for edge in edges:
                    edge_features = calculate_edge_features(edge, patient_data_dict_withna).add_suffix('_chunk')
                    if include_all:
                        edge_features = pd.concat([edge_features, calculate_edge_features(edge,
                                                                                          patient_data_dict_full_withna).add_suffix(
                            '_all')], axis=1).reset_index(drop=True)

                    edge_features_all.append(edge_features)
                    G.add_edge(edge[0], edge[1], data=edge_features)

                if len(edge_features_all) > 0:
                    edge_features_all = pd.concat(edge_features_all, axis=1).reset_index(drop=True)
                    # print(extracted_features.shape, edge_features_all.shape)
                    extracted_features_all = pd.concat([extracted_features, edge_features_all], axis=1).reset_index(
                        drop=True)
                else:
                    extracted_features_all = extracted_features.copy()

                if smoothing:
                    # Need to disable smoothing so it doesn't happen twice
                    global_features = calculate_global_features(patient_data_dict_withna, smoothing=False)
                else:
                    global_features = calculate_global_features(patient_data_dict_withna, smoothing=True)

                global_features = global_features.add_suffix('_chunk')
                global_features = pd.concat([global_features, patient_data_demographic_onehot], axis=1).reset_index(
                    drop=True)

                if include_all:
                    global_features_all = calculate_global_features(patient_data_dict_full_withna)
                    global_features_all = global_features_all.add_suffix('_all')

                    global_features = pd.concat([global_features, global_features_all], axis=1).reset_index(drop=True)

                extracted_features_all = pd.concat([extracted_features_all, global_features], axis=1).reset_index(
                    drop=True)

                panel_data_list.append(extracted_features_all)

                G.graph['los_static'] = los_static
                G.graph['los_static_round'] = los_static_round
                G.graph['los_binary_static'] = los_binary_static

                G.graph['los_static_1day'] = calculate_los_binary(los_static, threshold=1)
                G.graph['los_static_2day'] = calculate_los_binary(los_static, threshold=2)
                G.graph['los_static_3day'] = calculate_los_binary(los_static, threshold=3)
                G.graph['los_static_4day'] = calculate_los_binary(los_static, threshold=4)
                G.graph['los_static_5day'] = calculate_los_binary(los_static, threshold=5)
                G.graph['los_static_6day'] = calculate_los_binary(los_static, threshold=6)
                G.graph['los_static_7day'] = calculate_los_binary(los_static, threshold=7)
                G.graph['los_static_8day'] = calculate_los_binary(los_static, threshold=8)
                G.graph['los_static_9day'] = calculate_los_binary(los_static, threshold=9)
                G.graph['los_static_10day'] = calculate_los_binary(los_static, threshold=10)

                G.graph['los_dynamic'] = los_dynamic
                G.graph['los_dynamic_round'] = los_dynamic_round
                G.graph['los_binary_los_dynamic'] = los_binary_los_dynamic

                G.graph['los_dynamic_1day'] = calculate_los_binary(los_dynamic, threshold=1)
                G.graph['los_dynamic_2day'] = calculate_los_binary(los_dynamic, threshold=2)
                G.graph['los_dynamic_3day'] = calculate_los_binary(los_dynamic, threshold=3)
                G.graph['los_dynamic_4day'] = calculate_los_binary(los_dynamic, threshold=4)
                G.graph['los_dynamic_5day'] = calculate_los_binary(los_dynamic, threshold=5)
                G.graph['los_dynamic_6day'] = calculate_los_binary(los_dynamic, threshold=6)
                G.graph['los_dynamic_7day'] = calculate_los_binary(los_dynamic, threshold=7)
                G.graph['los_dynamic_8day'] = calculate_los_binary(los_dynamic, threshold=8)
                G.graph['los_dynamic_9day'] = calculate_los_binary(los_dynamic, threshold=9)
                G.graph['los_dynamic_10day'] = calculate_los_binary(los_dynamic, threshold=10)

                patient_data_chunked['patients'][i]['graph_id'] = graph_id
                patient_data_chunked['patients'][i]['graph'] = G
                patient_data_chunked['patients'][i]['data_chunk'] = list(patient_data_chunk.index)
                patient_data_chunked['graphs'][graph_id] = G

                patient_data_chunked['patients'][i]['index'] = i
                patient_data_chunked['patients'][i]['time_index'] = time_val

                patient_data_chunked['patients'][i]['data'] = extracted_features
                patient_data_chunked['panel_data'].append(extracted_features_all)

                y = np.zeros((1, 26))
                y[0, 0] = los_static
                y[0, 1] = los_static_round
                y[0, 2] = los_binary_static
                y[0, 3] = los_dynamic
                y[0, 4] = los_dynamic_round
                y[0, 5] = los_binary_los_dynamic
                y[0, 6] = G.graph['los_static_1day']
                y[0, 7] = G.graph['los_static_2day']
                y[0, 8] = G.graph['los_static_3day']
                y[0, 9] = G.graph['los_static_4day']
                y[0, 10] = G.graph['los_static_5day']
                y[0, 11] = G.graph['los_static_6day']
                y[0, 12] = G.graph['los_static_7day']
                y[0, 13] = G.graph['los_static_8day']
                y[0, 14] = G.graph['los_static_9day']
                y[0, 15] = G.graph['los_static_10day']

                y[0, 16] = G.graph['los_dynamic_1day']
                y[0, 17] = G.graph['los_dynamic_2day']
                y[0, 18] = G.graph['los_dynamic_3day']
                y[0, 19] = G.graph['los_dynamic_4day']
                y[0, 20] = G.graph['los_dynamic_5day']
                y[0, 21] = G.graph['los_dynamic_6day']
                y[0, 22] = G.graph['los_dynamic_7day']
                y[0, 23] = G.graph['los_dynamic_8day']
                y[0, 24] = G.graph['los_dynamic_9day']
                y[0, 25] = G.graph['los_dynamic_10day']

                # start_time_temp = time.time()
                # Add the graph to the dataset
                patient_data_chunked['Dataset'].add_graph(graph=G,
                                                          graph_id=graph_id,
                                                          patient_id=patient_id,
                                                          global_data=global_features.values,
                                                          y=y)

                # print(f'Finished adding graph to Dataset {time.time()-start_time_temp:.0f}s')

        time_end = time.time() - time_start
        time_total = time_total + time_end
        processed_rows = processed_rows + patient_data.shape[0]
        rows_remaining = total_rows - processed_rows
        time_per_row = time_total / processed_rows
        time_remaining = time_per_row * rows_remaining

        print(
            f'Completed patient {n_patient + 1} of {len(patient_ids)} in {time_end:.0f}s, est. remaining time = {time_remaining / 60:.0f}min')

        if save:
            patient_data_chunked['panel_data'] = pd.concat(patient_data_chunked['panel_data'], axis=0).reset_index(
                drop=True)
            file_save(patient_data_chunked, file_path=folder_path, filename=f'{patient_id}.pkl')
            panel_data = pd.concat(panel_data_list, axis=0).reset_index(drop=True)
            panel_data.to_csv(os.path.join(folder_path, f'{patient_id}_panel_data.csv'), index=False)

    # if save:
    #     patient_data_chunked['panel_data'] = pd.concat(patient_data_chunked['panel_data'], axis=0).reset_index(
    #         drop=True)
    #     extracted_features_all = pd.concat(panel_data_list, axis=0).reset_index(drop=True)
    #     extracted_features_all.to_csv(os.path.join(folder_path, f'panel_data_part{dataset_part}.csv'), index=False)
    #     file_save(patient_data_chunked, file_path=folder_path, filename=f'complete_data_part{dataset_part}.pkl')


def encode_LOS(los, max_days=10):
    los_encoded = np.zeros(max_days)
    los = int(np.ceil(los))
    los_encoded[:los] = 1

    return los_encoded


def calculate_global_features(data_dict, smoothing=True):
    flag_failed = False

    if 'BPm' in data_dict.keys() and 'CPP' in data_dict.keys() and 'ICPm' in data_dict.keys():
        patient_data_chunk = data_dict['BPm'].copy().reset_index(drop=True)
        data_CPP = data_dict['CPP']['value'].copy().reset_index(drop=True)
        data_ICP = data_dict['ICPm']['value'].copy().reset_index(drop=True)
        data_BPm = data_dict['BPm']['value'].copy().reset_index(drop=True)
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

            pressures['Type 1'] = False
            pressures['Type 2'] = False
            pressures['Type 3'] = False

            pressures.loc[pressures[
                (pressures['BPm'] > pressures['CPP']) & (pressures['CPP'] > pressures['ICPm'])].index, 'Type 1'] = True
            pressures.loc[pressures[
                (pressures['BPm'] > pressures['ICPm']) & (pressures['ICPm'] > pressures['CPP'])].index, 'Type 2'] = True
            pressures.loc[pressures[
                (pressures['ICPm'] > pressures['BPm']) & (pressures['BPm'] > pressures['CPP'])].index, 'Type 3'] = True

            time_type_1 = pressures[pressures['Type 1'] == True].shape[0]
            time_type_2 = pressures[pressures['Type 2'] == True].shape[0]
            time_type_3 = pressures[pressures['Type 3'] == True].shape[0]
            perc_type_1 = pressures[pressures['Type 1'] == True].shape[0] / pressures.shape[0]
            perc_type_2 = pressures[pressures['Type 2'] == True].shape[0] / pressures.shape[0]
            perc_type_3 = pressures[pressures['Type 3'] == True].shape[0] / pressures.shape[0]

            if pressures[pressures['Type 1'] == True].shape[0] > 0:
                time_from_last_type_1 = patient_data_chunk.index[-1] - pressures[pressures['Type 1'] == True].index[-1]
            else:
                time_from_last_type_1 = patient_data_chunk.shape[0]

            if pressures[pressures['Type 2'] == True].shape[0] > 0:
                time_from_last_type_2 = patient_data_chunk.index[-1] - pressures[pressures['Type 2'] == True].index[-1]
            else:
                time_from_last_type_2 = patient_data_chunk.shape[0]

            if pressures[pressures['Type 3'] == True].shape[0] > 0:
                time_from_last_type_3 = patient_data_chunk.index[-1] - pressures[pressures['Type 3'] == True].index[-1]
            else:
                time_from_last_type_3 = patient_data_chunk.shape[0]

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

            global_data = global_data + [start_type_1, start_type_2, start_type_3, end_type_1, end_type_2, end_type_3]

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
        global_data = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        global_data = global_data + [0, 0, 0, 0, 0, 0]

        columns = ['time_type_1', 'time_type_2', 'time_type_3', 'perc_type_1', 'perc_type_2', 'perc_type_3',
                   'time_from_last_type_1', 'time_from_last_type_2', 'time_from_last_type_3', 'counts_type_1',
                   'counts_type_2', 'counts_type_3']
        columns = columns + ['start_type_1', 'start_type_2', 'start_type_3', 'end_type_1', 'end_type_2', 'end_type_3']

        global_data = pd.DataFrame([global_data], columns=columns)

    return global_data


def calculate_edge_features(edge, data_dict):
    '''
    Function used to calculate feature based on similarity of the two edge nodes. To calculate:
    Pearsons correlation coefficient
    mean, median and std paired difference
    mean, median, std Feature A > mean, median, std Feature B
    number of cross over points of feature A and Feature B

    :param edge:
    :param data_dict:
    :return:
    '''

    node_names = edge[0] + '_' + edge[1]
    columns = [f'{node_names}_correlation_coeff']
    results = []

    ### First calculate the features where missing data will be filled using a zero
    data_edge_0 = data_dict[edge[0]]['value'].fillna(0).values
    data_edge_1 = data_dict[edge[1]]['value'].fillna(0).values

    # print(edge[0], data_edge_0.shape, edge[1], data_edge_1.shape)
    if (np.max(data_edge_0) - np.min(data_edge_0)) != 0 and (np.max(data_edge_1) - np.min(data_edge_1)) != 0:
        results.append(stats.pearsonr(data_edge_0, data_edge_1)[0])
    else:
        results.append(0)

    ### Second calculate the features where missing data will be removed
    data_edge_0 = data_dict[edge[0]]['value']
    data_edge_1 = data_dict[edge[1]]['value']
    idx_edge_0 = set(data_edge_0[data_edge_0.isna() == False].index)
    idx_edge_1 = set(data_edge_1[data_edge_1.isna() == False].index)
    idx = list(idx_edge_0.intersection(idx_edge_1))
    if len(idx) > 0:
        data_edge_0 = data_edge_0.loc[idx].values
        data_edge_1 = data_edge_1.loc[idx].values
        columns.append(f'{node_names}_mean_paired_difference')
        results.append(np.mean(data_edge_0 - data_edge_1))
        columns.append(f'{node_names}_median_paired_difference')
        results.append(np.median(data_edge_0 - data_edge_1))
        columns.append(f'{node_names}_std_paired_difference')
        results.append(np.std(data_edge_0 - data_edge_1))
        results = pd.DataFrame([results], columns=columns)
    else:
        columns.append(f'{node_names}_mean_paired_difference')
        results.append(0)
        columns.append(f'{node_names}_median_paired_difference')
        results.append(0)
        columns.append(f'{node_names}_std_paired_difference')
        results.append(0)
        results = pd.DataFrame([results], columns=columns)

    # print(results)
    # print(results.shape)

    return results


def calculate_node_features(node,
                            data_dict,
                            insult_limits,
                            insult_limit_type,
                            age,
                            calculate_stats=True,
                            insult_limit_threshold_time=5,
                            insult_limit_stabilisation_time=5):
    columns = []

    insult_limit_threshold = determine_insult_limits(insult_limits=insult_limits,
                                                     insult_limit_type=insult_limit_type,
                                                     variable=node,
                                                     age=age)

    if insult_limit_threshold is not None:

        results = analyse_insults(data=data_dict[node],
                                  insult_limit_threshold=insult_limit_threshold,
                                  insult_limit_threshold_time=insult_limit_threshold_time,
                                  insult_limit_stabilisation_time=insult_limit_stabilisation_time,
                                  insult_limit_type=insult_limit_type)

        results = list(results)

    else:
        results = [0, 0, 0, 0, 0]

    columns.append(node + '_total_insult_count_' + str(insult_limit_threshold) + '_' + insult_limit_type)
    columns.append(node + '_total_insult_time' + '_' + str(insult_limit_threshold) + '_' + insult_limit_type)
    columns.append(node + '_insult_ratio_' + str(insult_limit_threshold) + '_' + insult_limit_type)
    columns.append(node + '_insult_per_data_point_' + str(insult_limit_threshold) + '_' + insult_limit_type)
    columns.append(node + '_total_pressure_time_index_' + str(insult_limit_threshold) + '_' + insult_limit_type)

    if calculate_stats:
        results.append(np.mean(data_dict[node]['value']))
        results.append(np.std(data_dict[node]['value']))

        columns.append(node + '_mean')
        columns.append(node + '_std')

    results = pd.DataFrame([results], columns=columns)

    # print(results)

    return results


def determine_insult_limits(insult_limits, insult_limit_type, variable, age):
    target = variable.lower() + '_' + insult_limit_type.lower()
    if age > 15:
        age = 15

    if target in insult_limits.columns:
        insult_limit = insult_limits[insult_limits['age'] == age][target].values[0]
    else:
        insult_limit = None

    return insult_limit


def analyse_insults(data,
                    insult_limit_threshold,
                    insult_limit_threshold_time,
                    insult_limit_stabilisation_time,
                    insult_limit_type='high'):
    if insult_limit_type == 'high':
        insult_bool = data['value'] >= insult_limit_threshold
    else:
        insult_bool = data['value'] <= insult_limit_threshold

    data = data.reset_index(drop=True)
    flag_thresh = False
    flag_stab = False
    flag_insult = False
    count_stab = 0

    total_insult_count = 0
    total_insult_time = 0
    total_pressure_time_index = 0

    for i in range(insult_bool.shape[0]):

        if not flag_insult:

            temp_value = insult_bool.iloc[i]
            if insult_bool.iloc[i]:
                if flag_thresh:
                    count_thresh += 1
                    if count_thresh >= insult_limit_threshold_time:
                        flag_insult = True
                        total_insult_count += 1
                        total_insult_time += count_thresh

                else:
                    count_thresh = 1
                    insult_start_idx = i
                    flag_thresh = True
            else:
                flag_thresh = False
                insult_start_idx = i
        elif flag_insult:
            temp_value = insult_bool.iloc[i]
            if not insult_bool.iloc[i]:
                flag_thresh = False
                count_thresh = 0
                if flag_stab is True:
                    count_stab += 1
                    if count_stab >= insult_limit_stabilisation_time:
                        flag_insult = False
                        insult_end_idx = i - count_stab
                        if insult_limit_type == 'high':
                            # print(data.loc[insult_start_idx:insult_end_idx, 'value'])
                            total_pressure_time_index += np.sum(
                                data.loc[insult_start_idx:insult_end_idx, 'value'] - insult_limit_threshold) * (60 / 60)
                        else:
                            total_pressure_time_index += np.sum(
                                insult_limit_threshold - data.loc[insult_start_idx:insult_end_idx, 'value']) * (60 / 60)

                else:
                    flag_stab = True
                    count_stab = 1
            else:
                total_insult_time += count_stab
                flag_stab = False
                count_stab = 0
                total_insult_time += 1

    insult_ratio = total_insult_time / insult_bool.shape[0]
    insult_per_data_point = total_insult_count / insult_bool.shape[0]

    return total_insult_count, total_insult_time, insult_ratio, insult_per_data_point, total_pressure_time_index


def compile_paneldata_from_file(folderpath, filename, save=True):
    files = os.listdir(folderpath)

    graph_data = []
    panel_data = []

    all_patient_graphs = Dataset()

    for file in files:
        if file[-4:] == '.pkl':
            graph_data.append(file_open(file, folderpath))

        if file[-4:] == '.csv':
            panel_data.append(pd.read_csv(path.join(folderpath, file)))

    all_patient_graphs.combine_datasets(graph_data)
    panel_data = pd.concat(panel_data, axis=0)
    panel_data = panel_data.dropna(subset=['NUMBER'], axis=0).reset_index(drop=True)
    panel_data = panel_data.fillna(0)

    # print(panel_data.columns)
    idx_cols = []
    columns_sort = ['NUMBER', 'order_index']

    for column in columns_sort:
        idx_cols.append(columnname2columnidx(column, panel_data))

    panel_data_cols2sort = panel_data.iloc[:, idx_cols]
    idx_sorted = panel_data_cols2sort.sort_values(columns_sort).index

    panel_data_sorted = panel_data.iloc[idx_sorted, :]

    if save:
        save_path = path.join(find_path_processed(), filename)
        # save_path = path.join('', filename)
        # save_path = path.join('', filename)
        panel_data_sorted.to_csv(save_path, index=False)

    return panel_data_sorted


def columnname2columnidx(column_name, dataframe):
    columns = list(dataframe.columns)

    try:
        idx = columns.index(column_name)
    except:
        print(f'{column_name} not found')
        idx = None

    return idx


def process_static_paneldata(data, time_thresh):
    return data[data['time_index'] <= time_thresh]


def split_train_target(data, target_columns, retain_id=False):
    target_columns_all = ['los_static',
                          'los_static_1day',
                          'los_static_2day',
                          'los_static_3day',
                          'los_static_4day',
                          'los_static_5day',
                          'los_static_6day',
                          'los_static_7day',
                          'los_static_8day',
                          'los_static_9day',
                          'los_static_10day',
                          'los_static_round',
                          'los_binary_static',
                          'los_dynamic',
                          'los_dynamic_1day',
                          'los_dynamic_2day',
                          'los_dynamic_3day',
                          'los_dynamic_4day',
                          'los_dynamic_5day',
                          'los_dynamic_6day',
                          'los_dynamic_7day',
                          'los_dynamic_8day',
                          'los_dynamic_9day',
                          'los_dynamic_10day',
                          'los_dynamic_round',
                          'los_binary_los_dynamic']

    target_columns_idx = []
    target_columns_all_idx = []

    remove_columns = ['NUMBER']
    # remove_columns = ['graph_id',
    #                   'time_index',
    #                   'order_index',
    #                   'NUMBER']

    x_columns = list(data.columns)

    x_columns_idx = []

    for column in target_columns_all:
        target_columns_all_idx.append(columnname2columnidx(column, data))
        if column in target_columns:
            target_columns_idx.append(columnname2columnidx(column, data))

    remove_columns_idx = target_columns_all_idx.copy()

    for column in remove_columns:
        remove_columns_idx.append(columnname2columnidx(column, data))
        # x_columns.remove(column)

    for column in x_columns:
        if columnname2columnidx(column, data) not in remove_columns_idx:
            x_columns_idx.append(columnname2columnidx(column, data))

    x_data = data.iloc[:, x_columns_idx]
    y_data = data.iloc[:, target_columns_idx]

    if retain_id:
        col_NUMBER = columnname2columnidx('NUMBER', data)

        x_data = pd.concat([x_data, data.iloc[:, col_NUMBER]], axis=1)
        y_data = pd.concat([y_data, data.iloc[:, col_NUMBER]], axis=1)

    # columns = list(x_data.columns)
    #
    # np.savetxt("columns_x.csv", columns, delimiter=",", fmt='%s')

    return x_data, y_data


def split(data, split=0.8, shuffle=True, seed=42):
    patient_ids = list(data['NUMBER'].unique())
    random.seed(seed)
    np.random.seed(seed)
    n = len(patient_ids)
    n_split = int(np.round(n * split))

    if shuffle:
        random.shuffle(patient_ids)

    patient_ids_split1 = patient_ids[:n_split]
    patient_ids_split2 = patient_ids[n_split:]

    idx_split1 = data[data['NUMBER'].isin(patient_ids_split1)].index
    idx_split2 = data[data['NUMBER'].isin(patient_ids_split2)].index

    return idx_split1, idx_split2


def create_results_file(filepath):
    columns = ['Experiment ID',
               'Algorithm',
               'Parameters',
               'Seed',
               'ID excluded'
               'Train (%)',
               'Validation (%)',
               'Test (%)',
               'Shuffle',
               'f1 score',
               'Precision/PPV',
               'Recall/Sensitivity/TPR',
               'Specificity/Selectivity/TNR',
               'FNR',
               'FPR',
               'LR+',
               'LR-,'
               'TP',
               'TN',
               'FP',
               'FN',
               'AUC',
               'AUC (ROC)',
               'Accuracy',
               'Accuracy (balanced)']


def calculate_precision(ground_truth, predictions):
    tp = calculate_TP(ground_truth, predictions)
    fp = calculate_FP(ground_truth, predictions)

    if tp + fp == 0:
        return 0
    else:
        return tp / (tp + fp)


def calculate_recall(ground_truth, predictions):
    tp = calculate_TP(ground_truth, predictions)
    p = calculate_P(ground_truth)

    if p == 0:
        p = 1

    return tp / p


def calculate_specificity(ground_truth, predictions):
    tn = calculate_TN(ground_truth, predictions)
    n = calculate_N(ground_truth)

    if n == 0:
        n = 1

    return tn / n


def calculate_FNR(ground_truth, predictions):
    fn = calculate_FN(ground_truth, predictions)
    p = calculate_P(ground_truth)

    if p == 0:
        p = 1

    return fn / p


def calculate_FPR(ground_truth, predictions):
    fp = calculate_FP(ground_truth, predictions)
    n = calculate_N(ground_truth)

    if n == 0:
        n = 1

    return fp / n


def calculate_LR_positive(ground_truth, predictions):
    tpr = calculate_recall(ground_truth, predictions)
    fpr = calculate_FPR(ground_truth, predictions)

    if fpr == 0:
        fpr = 1

    return tpr / fpr


def calculate_LR_negative(ground_truth, predictions):
    tnr = calculate_specificity(ground_truth, predictions)
    fnr = calculate_FNR(ground_truth, predictions)

    if tnr == 0:
        tnr = 1

    return fnr / tnr


def calculate_accuracy(ground_truth, predictions):
    tp = calculate_TP(ground_truth, predictions)
    tn = calculate_TN(ground_truth, predictions)
    fp = calculate_FP(ground_truth, predictions)
    fn = calculate_FN(ground_truth, predictions)

    return (tp + tn) / (tp + tn + fp + fn)


def calculate_balancedaccuracy(ground_truth, predictions):
    tpr = calculate_recall(ground_truth, predictions)
    tnr = calculate_specificity(ground_truth, predictions)

    return (tpr + tnr) / 2


def calculate_TP(ground_truth, predictions):
    predictions_positives = predictions[ground_truth == 1]
    tp = predictions_positives[predictions_positives == 1]

    return len(tp)


def calculate_TN(ground_truth, predictions):
    predictions_negatives = predictions[ground_truth == 0]
    tn = predictions_negatives[predictions_negatives == 0]

    return len(tn)


def calculate_FP(ground_truth, predictions):
    predictions_positives = predictions[ground_truth == 0]
    fp = predictions_positives[predictions_positives == 1]

    return len(fp)


def calculate_FN(ground_truth, predictions):
    predictions_negatives = predictions[ground_truth == 1]
    fn = predictions_negatives[predictions_negatives == 0]

    return len(fn)


def calculate_P(ground_truth):
    return len(ground_truth[ground_truth == 1])


def calculate_N(ground_truth):
    return len(ground_truth[ground_truth == 0])


def filter_centre(demographic_data, centers_exclude):
    patient_ids = []

    for i in range(demographic_data.shape[0]):
        if demographic_data.loc[i, 'NUMBER'][0] not in centers_exclude:
            patient_ids.append(demographic_data.loc[i, 'NUMBER'])

    return patient_ids


def create_experiments(parameter_limits, parameter_types, n_experiments=10, seed=10):
    random.seed(seed)
    np.random.seed(seed)

    experiments = []

    for i in range(n_experiments):

        parameters = {}

        for parameter in parameter_limits:

            if parameter_types[parameter] == 'float':
                parameters[parameter] = np.random.uniform(parameter_limits[parameter][0],
                                                          parameter_limits[parameter][1])
            elif parameter_types[parameter] == 'int':
                parameters[parameter] = np.random.randint(parameter_limits[parameter][0],
                                                          parameter_limits[parameter][1])
            elif parameter_types[parameter] == 'list':
                parameters[parameter] = random.choice(parameter_limits[parameter])

        experiments.append(parameters)

    return experiments


def save_experiment(results, file_path, file_name):
    experiment_name = generate_experiment_name()

    results_list = []

    for i, result in enumerate(results):
        result_df = pd.DataFrame(result)
        result_df['experiment_name'] = experiment_name
        result_df['repeat'] = i
        results_list.append(result_df)

    results_df = pd.concat(results_list, axis=0).reset_index(drop=True)

    if check_file_exists(file_path, file_name):
        results_full = pd.read_csv(path.join(file_path, file_name))
        results_full = pd.concat([results_full, results_df], axis=0).reset_index(drop=True)
    else:
        results_full = results_df

    results_full.to_csv(path.join(file_path, file_name), index=False)


def generate_experiment_name():
    time_stamp = time.localtime(time.time())

    year = time_stamp[0]
    month = time_stamp[1]
    day = time_stamp[2]

    time_ms = time.process_time()

    return str(year) + '_' + str(month) + '_' + str(day) + '_' + str(time_ms)


def check_file_exists(file_path, file_name):
    return path.exists(path.join(file_path, file_name))


def generate_seeds(n, seed):
    random.seed(seed)
    np.random.seed(seed)

    seed_list = list(np.random.randint(0, 250000, n + 1))
    seed_test = seed_list[-1]
    seed_list = seed_list[:n]

    return seed_list, seed_test


def create_experiment_results_dict():
    results = {'roc_auc': {'train': [], 'validation': [], 'test': []},
               'f1': {'train': [], 'validation': [], 'test': []},
               'average_precision': {'train': [], 'validation': [], 'test': []},
               'precision': {'train': [], 'validation': [], 'test': []},
               'recall': {'train': [], 'validation': [], 'test': []},
               'specificity': {'train': [], 'validation': [], 'test': []},
               'fnr': {'train': [], 'validation': [], 'test': []},
               'fpr': {'train': [], 'validation': [], 'test': []},
               'lr_positive': {'train': [], 'validation': [], 'test': []},
               'lr_negative': {'train': [], 'validation': [], 'test': []},
               'accuracy': {'train': [], 'validation': [], 'test': []},
               'accuracy_balanced': {'train': [], 'validation': [], 'test': []},
               'tp': {'train': [], 'validation': [], 'test': []},
               'tn': {'train': [], 'validation': [], 'test': []},
               'fp': {'train': [], 'validation': [], 'test': []},
               'fn': {'train': [], 'validation': [], 'test': []},
               'p': {'train': [], 'validation': [], 'test': []},
               'n': {'train': [], 'validation': [], 'test': []}}

    return results


def update_experiment_results_dict(results, scores, metric):
    results[metric]['train'].append(scores[0])
    results[metric]['validation'].append(scores[1])
    results[metric]['test'].append(scores[2])

    return results


def calculate_results_statistics(results):
    results_statistics = {}

    for key in results.keys():
        for key_split in results[key].keys():
            results_statistics[key + '_' + key_split + '_mean'] = np.mean(results[key][key_split])
            results_statistics[key + '_' + key_split + '_std'] = np.std(results[key][key_split])
            results_statistics[key + '_' + key_split + '_ste'] = np.std(results[key][key_split]) / len(
                results[key][key_split])
            results_statistics[key + '_' + key_split + '_n'] = len(results[key][key_split])

    return results_statistics


def cv_experiment(model,
                  parameters,
                  x_data,
                  y_data,
                  x_test,
                  y_test,
                  train_split,
                  n_cv,
                  seed):
    random.seed(seed)
    np.random.seed(seed)

    cv_seeds, _ = generate_seeds(n=n_cv,
                                 seed=seed)

    experiment_results = create_experiment_results_dict()

    for cv_seed in cv_seeds:

        cv_seed = int(cv_seed)
        idx = list(x_data.index)

        idx_train, idx_validation = split(idx, split=train_split, shuffle=True, seed=cv_seed)

        X_train = x_data.loc[idx_train, :]
        X_validation = x_data.loc[idx_validation, :]

        y_train = y_data.loc[idx_train]
        y_validation = y_data.loc[idx_validation]
        y_test = y_test.loc[:]

        n_train = X_train.shape[0]

        # Scale the X data
        scaler = StandardScaler().fit(X_train)

        X_train = scaler.transform(X_train)
        X_validation = scaler.transform(X_validation)
        X_test = scaler.transform(x_test)

        if parameters['feature_compression']:
            if n_train <= parameters['feature_compression_n'] + 2:
                umap_init = 'random'
            else:
                umap_init = 'spectral'

            ## Apply dimensionality reduction to compress the number of features ###
            reducer = umap.UMAP(n_components=parameters['feature_compression_n'],
                                init=umap_init,
                                transform_seed=seed,
                                random_state=seed,
                                n_jobs=1)

            X_train = reducer.fit_transform(X_train)
            X_validation = reducer.transform(X_validation)
            X_test = reducer.transform(X_test)

        if parameters['model_type'] == 'xgboost':
            eval_set = [(X_validation, y_validation)]
            model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        else:
            model.fit(X_train, y_train)

        y_pred_train = model.predict(X_train)
        y_pred_val = model.predict(X_validation)
        y_pred_test = model.predict(X_test)

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(roc_auc_score(y_train,
                                                                                  y_pred_train,
                                                                                  average='weighted'),
                                                                    roc_auc_score(y_validation,
                                                                                  y_pred_val,
                                                                                  average='weighted'),
                                                                    roc_auc_score(y_test,
                                                                                  y_pred_test,
                                                                                  average='weighted')),
                                                            metric='roc_auc')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(f1_score(y_train,
                                                                             y_pred_train,
                                                                             pos_label=1,
                                                                             average='weighted'),
                                                                    f1_score(y_validation,
                                                                             y_pred_val,
                                                                             pos_label=1,
                                                                             average='weighted'),
                                                                    f1_score(y_test,
                                                                             y_pred_test,
                                                                             pos_label=1,
                                                                             average='weighted')),
                                                            metric='f1')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(average_precision_score(y_train,
                                                                                            y_pred_train,
                                                                                            pos_label=1,
                                                                                            average='weighted'),
                                                                    average_precision_score(y_validation,
                                                                                            y_pred_val,
                                                                                            pos_label=1,
                                                                                            average='weighted'),
                                                                    average_precision_score(y_test,
                                                                                            y_pred_test,
                                                                                            pos_label=1,
                                                                                            average='weighted')),
                                                            metric='average_precision')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_precision(y_train, y_pred_train),
                                                                    calculate_precision(y_validation, y_pred_val),
                                                                    calculate_precision(y_test, y_pred_test)),
                                                            metric='precision')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_recall(y_train, y_pred_train),
                                                                    calculate_recall(y_validation, y_pred_val),
                                                                    calculate_recall(y_test, y_pred_test)),
                                                            metric='recall')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_specificity(y_train, y_pred_train),
                                                                    calculate_specificity(y_validation, y_pred_val),
                                                                    calculate_specificity(y_test, y_pred_test)),
                                                            metric='specificity')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_FNR(y_train, y_pred_train),
                                                                    calculate_FNR(y_validation, y_pred_val),
                                                                    calculate_FNR(y_test, y_pred_test)),
                                                            metric='fnr')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_FPR(y_train, y_pred_train),
                                                                    calculate_FPR(y_validation, y_pred_val),
                                                                    calculate_FPR(y_test, y_pred_test)),
                                                            metric='fpr')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_LR_positive(y_train, y_pred_train),
                                                                    calculate_LR_positive(y_validation, y_pred_val),
                                                                    calculate_LR_positive(y_test, y_pred_test)),
                                                            metric='lr_positive')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_LR_negative(y_train, y_pred_train),
                                                                    calculate_LR_negative(y_validation, y_pred_val),
                                                                    calculate_LR_negative(y_test, y_pred_test)),
                                                            metric='lr_negative')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_accuracy(y_train, y_pred_train),
                                                                    calculate_accuracy(y_validation, y_pred_val),
                                                                    calculate_accuracy(y_test, y_pred_test)),
                                                            metric='accuracy')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_balancedaccuracy(y_train, y_pred_train),
                                                                    calculate_balancedaccuracy(y_validation,
                                                                                               y_pred_val),
                                                                    calculate_balancedaccuracy(y_test, y_pred_test)),
                                                            metric='accuracy_balanced')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_TP(y_train, y_pred_train),
                                                                    calculate_TP(y_validation, y_pred_val),
                                                                    calculate_TP(y_test, y_pred_test)),
                                                            metric='tp')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_TN(y_train, y_pred_train),
                                                                    calculate_TN(y_validation, y_pred_val),
                                                                    calculate_TN(y_test, y_pred_test)),
                                                            metric='tn')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_FP(y_train, y_pred_train),
                                                                    calculate_FP(y_validation, y_pred_val),
                                                                    calculate_FP(y_test, y_pred_test)),
                                                            metric='fp')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_FN(y_train, y_pred_train),
                                                                    calculate_FN(y_validation, y_pred_val),
                                                                    calculate_FN(y_test, y_pred_test)),
                                                            metric='fn')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_P(y_train),
                                                                    calculate_P(y_validation),
                                                                    calculate_P(y_test)),
                                                            metric='p')

        experiment_results = update_experiment_results_dict(results=experiment_results,
                                                            scores=(calculate_N(y_train),
                                                                    calculate_N(y_validation),
                                                                    calculate_N(y_test)),
                                                            metric='n')

    experiment_statistics = calculate_results_statistics(results=experiment_results)

    experiment_statistics['cv_seeds'] = [cv_seeds]

    return experiment_statistics, experiment_results


def determine_max_sequence_length(data):
    patient_ids = data['NUMBER'].unique()
    max_sequence_len = 0

    for patient_id in patient_ids:
        if data[data['NUMBER'] == patient_id].shape[0] > max_sequence_len:
            max_sequence_len = data[data['NUMBER'] == patient_id].shape[0]

    return max_sequence_len


def reshape_input(x_data, y_data):
    l = determine_max_sequence_length(x_data)

    patient_ids = x_data['NUMBER'].unique()

    x_data_reshape = torch.zeros((len(patient_ids), l, x_data.shape[1] - 1))
    y_data_reshape = torch.zeros((len(patient_ids), l, y_data.shape[1] - 1))

    # get the column ids of everything but the NUMBER
    x_columns_idx = []
    y_columns_idx = []

    for column in x_data.columns:
        if column != 'NUMBER':
            x_columns_idx.append(columnname2columnidx(column, x_data))

    for column in y_data.columns:
        if column != 'NUMBER':
            y_columns_idx.append(columnname2columnidx(column, y_data))

    for i, patient_id in enumerate(patient_ids):
        temp_x = torch.Tensor(x_data[x_data['NUMBER'] == patient_id].iloc[:, x_columns_idx].values)
        temp_y = torch.Tensor(y_data[y_data['NUMBER'] == patient_id].iloc[:, y_columns_idx].values)

        x_data_reshape[i, :temp_x.shape[0], :temp_x.shape[1]] = temp_x
        y_data_reshape[i, :temp_y.shape[0], :temp_y.shape[1]] = temp_y

    print(x_data_reshape.shape, y_data_reshape.shape)

    return x_data_reshape, y_data_reshape


def calculate_los_binary(los, threshold):
    if los >= threshold:
        los_binary = 1
    else:
        los_binary = 0

    return los_binary


def custom_collate_function(data_in):
    X_data = []
    y_data = []

    for seq in data_in:
        X_data.append(seq[0])
        y_data.append(seq[1])

    X_data = torch.stack(X_data, dim=1)
    y_data = torch.stack(y_data, dim=1)

    return X_data, y_data


def check_timestamps(data_physiology, patient_ids):
    n_corrected = 0

    # first split the data into a dictionary containing each patients data to speed up parsing
    data_physiology_dict = {}

    for patient_id in patient_ids:
        data_physiology_dict[patient_id] = data_physiology[data_physiology['NUMBER'] == patient_id].reset_index(
            drop=True)

        #removes any duplicate measurements in the data, this is done on all measurements
        data_physiology_dict[patient_id] = data_physiology_dict[patient_id].drop_duplicates().reset_index(drop=True)

    patients_ids_timestamp_errors = []

    for patient_id in patient_ids:

        # Check how many duplicate time stamps there are in the data (only done on timestamp)
        count = check_duplicate_timestamps(data_physiology_dict[patient_id])

        if count > 0:
            data_physiology_dict[patient_id] = correct_duplicated_timestamps(data_physiology_dict[patient_id], drop=False)
            n_corrected += 1

    data_physiology_corrected = []

    for patient_id in patient_ids:
        data_physiology_corrected.append(data_physiology_dict[patient_id])

    data_physiology_corrected = pd.concat(data_physiology_corrected, axis=0).reset_index(drop=True)

    return data_physiology_corrected, n_corrected


def check_duplicate_timestamps(patient_data):

    counts = patient_data['Time Stamp'].value_counts()

    if len(counts[counts >= 2]):
        return len(counts[counts >= 2])
    else:
        return 0


def correct_duplicated_timestamps(patient_data, drop=True):

    # Remove anything but first duplicated timestamp data
    if drop:
        patient_data = patient_data.drop_duplicates(subset=['Time Stamp'], keep='first')
    # Attempt to correct the data to give homogoneous time series
    else:
        duplicated_timestamps = patient_data.duplicated(subset=['Time Stamp'], keep=False)
        duplicated_timestamps = duplicated_timestamps[duplicated_timestamps==True]
        duplicated_timestamps_check = duplicated_timestamps.copy()
        duplicated_timestamps_check.values[:] = False

        idx_removal = []

        for i in range(duplicated_timestamps.shape[0]):
            if not duplicated_timestamps_check.iloc[i]:
                idx = duplicated_timestamps.index[i]
                data_correct = True
                timestamp = patient_data.loc[idx, 'Time Stamp']
                data_filt = patient_data[patient_data['Time Stamp']==timestamp]

                # if there are more than three of the same time stamp then abort correction
                if data_filt.shape[0] != 2:
                    data_correct = False

                # print(duplicated_timestamps_check.iloc[i].shape[0])
                if data_filt.shape[0] == 2:
                    # print(data_filt)
                    # print('Correct shape of 2')
                    # if the index are next to each other then don't correct
                    if data_filt.index[1] - data_filt.index[0] <= 1:
                        data_correct = False
                    # if the timestamp are not in the 12hr format
                    if timestamp.time() >= pd.Timestamp(2019, 1, 1, 12, 0, 0).time():
                        data_correct = False

                if data_correct:
                    patient_data.loc[data_filt.index[1], 'Time Stamp'] = patient_data.loc[data_filt.index[1], 'Time Stamp']+ pd.DateOffset(hours=12)
                else:
                    idx_removal += list(data_filt.index)

                duplicated_timestamps_check.loc[data_filt.index] = True

        patient_data = patient_data.drop(idx_removal, axis=0)

    return patient_data


def check_for_duplicates(data_physiology, patient_ids):

    # first split the data into a dictionary to speed up parsing

    data_physiology_dict = {}

    for patient_id in patient_ids:
        data_physiology_dict[patient_id] = data_physiology[data_physiology['NUMBER']==patient_id].reset_index(drop=True)

    patient_ids_duplicated = []

    combinations_all = list(itertools.product(patient_ids, patient_ids))
    combinations = []
    for combination in combinations_all:
        if (combination[0], combination[1]) not in combinations and (combination[1], combination[0]) not in combinations:
            combinations.append((combination[0], combination[1]))

    for i, combination in enumerate(combinations):
        patient_id_1 = combination[0]
        patient_id_2 = combination[1]
        if patient_id_1 != patient_id_2:
            if check_data_equivalent(data_physiology_dict[patient_id_1], data_physiology_dict[patient_id_2]):
                patient_ids_duplicated.append((patient_id_1, patient_id_2))
    return patient_ids_duplicated



def check_data_equivalent(patient_data_1, patient_data_2):

    files_identical = False

    # print(patient_data_1['NUMBER'].iloc[0], patient_data_1.shape, patient_data_2['NUMBER'].iloc[0], patient_data_2.shape)
    if patient_data_1.shape == patient_data_2.shape:
        if patient_data_1['Time Stamp'].equals(patient_data_2['Time Stamp'] ):
            files_identical = True

    return files_identical


def remove_outliers(data, columns):

    data_cleaned = data.copy()

    for column in columns:
        if column == 'ICPm':
            data_cleaned.loc[data_cleaned[data_cleaned[column]>100].index, column] = np.nan
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 0].index, column] = 0
        elif column == 'SaO2':
            data_cleaned.loc[data_cleaned[data_cleaned[column] > 100].index, column] = 100
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 0].index, column] = 0
        elif column == 'RR':
            data_cleaned.loc[data_cleaned[data_cleaned[column] > 2000].index, column] = np.nan
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 0].index, column] = 0
        elif column == 'HRT':
            data_cleaned.loc[data_cleaned[data_cleaned[column] > 220].index, column] = np.nan
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 0].index, column] = np.nan
        elif column == 'BPs':
            data_cleaned.loc[data_cleaned[data_cleaned[column] > 220].index, column] = np.nan
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 0].index, column] = np.nan
        elif column == 'BPd':
            data_cleaned.loc[data_cleaned[data_cleaned[column] > 150].index, column] = np.nan
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 0].index, column] = 0
        elif column == 'BPm':
            data_cleaned.loc[data_cleaned[data_cleaned[column] > 150].index, column] = np.nan
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 0].index, column] = 0
        elif column == 'T1':
            data_cleaned.loc[data_cleaned[data_cleaned[column] > 42].index, column] = np.nan
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 30].index, column] = np.nan
        elif column == 'T2':
            data_cleaned.loc[data_cleaned[data_cleaned[column] > 40].index, column] = np.nan
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 20].index, column] = np.nan
        elif column == 'ETCO2':
            data_cleaned.loc[data_cleaned[data_cleaned[column] > 12].index, column] = np.nan
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 1].index, column] = np.nan
        elif column == 'CPP':
            data_cleaned.loc[data_cleaned[data_cleaned[column] > 125].index, column] = np.nan
            data_cleaned.loc[data_cleaned[data_cleaned[column] < 0].index, column] = np.nan

    return data_cleaned


def check_for_breaks(data_physiology, patient_ids, max_break_length_days=1):

    patient_ids_removed = []

    for patient_id in patient_ids:

        patient_data = data_physiology[data_physiology['NUMBER'] == patient_id].reset_index(drop=True).copy()
        # patient_data['Time Diff'] = patient_data['Time Stamp'] - patient_data['Time Stamp'].shift(periods=1)
        patient_data['Time Diff'] = patient_data['Time Stamp'] - patient_data['Time Stamp'].shift(periods=1)
        patient_data['Time Diff'] = patient_data['Time Diff'].dt.total_seconds().astype(np.float)/60/60/24

        if patient_data[patient_data['Time Diff'] >= max_break_length_days].shape[0] > 0:
            patient_ids_removed.append(patient_id)

    return patient_ids_removed


def check_for_breaks_segment(data_physiology, patient_ids, segment_size=24, max_missing=12):

    patient_ids_removed = []

    for patient_id in patient_ids:
        patient_data = data_physiology[data_physiology['NUMBER'] == patient_id].reset_index(drop=True).copy()
        patient_data = patient_data[patient_data['HOURS'] <= segment_size]
        # patient_data['Time Diff'] = patient_data['Time Stamp'] - patient_data['Time Stamp'].shift(periods=1)
        patient_data['Time Diff'] = patient_data['Time Stamp'] - patient_data['Time Stamp'].shift(periods=1)
        patient_data['Time Diff'] = patient_data['Time Diff'].dt.total_seconds().astype(np.float)/60/60/24

        if patient_data[patient_data['Time Diff'] >= max_missing].shape[0] > 0:
            patient_ids_removed.append(patient_id)

    return patient_ids_removed


def add_missing_timestamps(data_physiology, patient_ids):

    data_final = []

    data_physiology_dict = {}

    for patient_id in patient_ids:
        data_physiology_dict[patient_id] = data_physiology[data_physiology['NUMBER'] == patient_id].sort_values(
            'Time Stamp').reset_index(drop=True)

    for patient_id in patient_ids:
        datetime_start = data_physiology_dict[patient_id]['Time Stamp'].min()
        datetime_end = data_physiology_dict[patient_id]['Time Stamp'].max()
        minutes_difference = (datetime_end - datetime_start).total_seconds()/60

        full_timeseries = pd.date_range(start=datetime_start, end=datetime_end, periods=minutes_difference+1)
        full_timeseries = full_timeseries.to_frame(index=False, name='Time Stamp')

        patient_data_full_blank = full_timeseries.merge(right=data_physiology_dict[patient_id], how='left')
        patient_data_full_blank['Missing'] = False

        # print(patient_data_full_blank['DAYS'].isna())

        patient_data_full_blank.loc[patient_data_full_blank[patient_data_full_blank['DAYS'].isna()].index, 'Missing'] = True


        patient_data_full_blank['Time Stamp Norm'] = patient_data_full_blank['Time Stamp'] - patient_data_full_blank['Time Stamp'].iloc[0]
        patient_data_full_blank['SECONDS'] = patient_data_full_blank['Time Stamp Norm'].dt.total_seconds()
        patient_data_full_blank['MINUTES'] = patient_data_full_blank['SECONDS'] / 60
        patient_data_full_blank['HOURS'] = patient_data_full_blank['SECONDS'] / 3600
        patient_data_full_blank['DAYS'] = patient_data_full_blank['SECONDS'] / (3600 * 24)

        data_final.append(patient_data_full_blank)

    data_final = pd.concat(data_final, axis=0).reset_index(drop=True)

    return data_final


def impute_missing_timestamps(data_physiology, patient_ids, method='ffill'):

    data_final = []

    data_physiology_dict = {}

    # print(data_physiology[data_physiology['Missing']==True])

    for patient_id in patient_ids:
        # print(data_physiology[data_physiology['NUMBER'] == patient_id].sort_values(
        #     'Time Stamp').reset_index(drop=True))
        data_physiology_dict[patient_id] = data_physiology[data_physiology['NUMBER'] == patient_id].sort_values(
            'Time Stamp').reset_index(drop=True)

    for patient_id in patient_ids:
        # print(patient_id)
        patient_data = data_physiology_dict[patient_id]
        # print(patient_id)
        # print(patient_data[patient_data['Missing'] == True])
        for column in patient_data.columns:
            patient_data = impute_missing_timestamp_column(data=patient_data, column=column, method=method)
        data_final.append(patient_data)

    data_final = pd.concat(data_final, axis=0).reset_index(drop=True)

    return data_final


def impute_missing_timestamp_column(data, column, method):

    initial_index = data[column].first_valid_index()
    final_index = data[column].last_valid_index()


    data_impute = data[data['Missing'] == True].copy()

    if method in ['ffill', 'bfill']:
        data_impute.loc[initial_index:final_index, column] = data_impute.loc[initial_index:final_index, column].fillna(method=method)
    elif method in ['mean', 'median']:
        if method == 'mean':
            fill_value = np.mean(data.loc[initial_index:final_index, column].dropna())
        elif method == 'median':
            fill_value = np.median(data.loc[initial_index:final_index, column].dropna())
        else:
            fill_value = 0

        data_impute.loc[initial_index:final_index, column] = data_impute.loc[initial_index:final_index, column].fillna(fill_value)

    else:
        try:
            data_impute.loc[initial_index:final_index, column] = data_impute.loc[initial_index:final_index, column].fillna(method=method)
        except ValueError:
            print('Invalid imputation method selected, please select from mean, median, ffill or bfill')

    data.loc[data_impute.index, column] = data_impute

    return data


def load_pattern_data(data_path):

    data_dict = {'train': [],
                 'validation': [],
                 'test': []}

    files = os.listdir(data_path)
    files = sorted(files)

    for file in files:
        if file != "splits.pickle":
            if file.split('_')[-2] == 'train':
                data_dict['train'].append(pd.read_csv(path.join(data_path, file)))
            elif file.split('_')[-2] == 'validation':
                data_dict['validation'].append(pd.read_csv(path.join(data_path, file)))
            elif file.split('_')[-2] == 'test':
                data_dict['test'].append(pd.read_csv(path.join(data_path, file)))

    return data_dict


def load_sequencers(sequencers_path):

    sequencers_list = []

    files = os.listdir(sequencers_path)

    for file in files:
        with open(path.join(sequencers_path, file), 'rb') as handle:
            sequencer = pickle.load(handle)

        sequencers_list.append(sequencer)

    return sequencers_list


def combine_model_scores(model_scores_1, model_scores_2):

    scores_combined = np.zeros(model_scores_1.shape)

    for i in range(model_scores_1.shape[0]):
        # print(i, model_scores_1[i,:], model_scores_2[i, :])
        if model_scores_1[i, 0] >= 0.5 and model_scores_2[i, 0] >= 0.5:
            if model_scores_1[i, 0] >= model_scores_2[i, 0]:
                # print('Entered rule 1a')
                scores_combined[i, :] = model_scores_1[i, :]
            else:
                # print('Entered rule 1b')
                scores_combined[i, :] = model_scores_2[i, :]
        elif model_scores_1[i, 0] >= 0.5 and model_scores_2[i, 0] < 0.5:
            if model_scores_1[i, 0] >= 1 - model_scores_2[i, 0]:
                # print('Entered rule 2a')
                scores_combined[i, :] = model_scores_1[i, :]
            else:
                # print('Entered rule 2b')
                scores_combined[i, :] = model_scores_2[i, :]
        elif model_scores_1[i, 0] < 0.5 and model_scores_2[i, 0] >= 0.5:
            if 1 - model_scores_1[i, 0] >= model_scores_2[i, 0]:
                # print('Entered rule 3a')
                scores_combined[i, :] = model_scores_1[i, :]
            else:
                # print('Entered rule 3b')
                scores_combined[i, :] = model_scores_2[i, :]
        else:
            if 1 - model_scores_1[i, 0] >= 1 - model_scores_2[i, 0]:
                # print('Entered rule 4a')
                scores_combined[i, :] = model_scores_1[i, :]
            else:
                # print('Entered rule 4b')
                scores_combined[i, :] = model_scores_2[i, :]

    return scores_combined

def scores2labels(model_scores):

    model_preds = np.zeros((model_scores.shape[0]))
    model_preds[model_scores[:, 1] >= 0.5] = 1

    return model_preds


def get_patterndata_path(dataset_name):

    dir_path = path.dirname(path.dirname(os.path.realpath(__file__)))
    dir_path = path.join(dir_path, 'Processed', 'DataSets', 'Pattern', dataset_name)

    return dir_path


def get_patternsequencers_path(dataset_name):

    dir_path = path.dirname(path.dirname(os.path.realpath(__file__)))
    dir_path = path.join(dir_path, 'Processed', 'Sequencers', 'Pattern', dataset_name)

    return dir_path


def get_paneldata_path(dataset_name):

    dir_path = path.dirname(path.dirname(os.path.realpath(__file__)))
    dir_path = path.join(dir_path, 'Processed', 'DataSets', 'Panel', dataset_name)

    return dir_path


def get_medicaldata_path(dataset_name):

    dir_path = path.dirname(path.dirname(os.path.realpath(__file__)))
    dir_path = path.join(dir_path, 'Processed', 'DataSets', 'Medical', dataset_name)

    return dir_path


def create_results_folder_classification_static(dataset_name, chunk_size, target, dataset_type, model_type, problem_type='Static', physiology_columns=None):


    dir_path = path.dirname(path.dirname(os.path.realpath(__file__)))

    dir_path = path.join(dir_path, 'Results', 'Classification')


    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, problem_type)

    # print(dir_path)

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, dataset_name)

    # print(dir_path)

    try:
        os.mkdir(dir_path)
    except:
        pass


    dir_path = path.join(dir_path, dataset_type)

    # print(dir_path)

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, f'prediction_amount_{chunk_size}')

    # print(dir_path)

    try:
        # print('entered')
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, target)

    # print(dir_path)

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, model_type)

    # print(dir_path)

    try:
        os.mkdir(dir_path)
    except:
        pass

    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = f'results_{current_datetime}'

    dir_path = path.join(dir_path, filename)

    # print(dir_path)

    try:
        os.mkdir(dir_path)
    except:
        pass

    if physiology_columns is not None:
        for physiology_column in physiology_columns:
            dir_path_phys = path.join(dir_path, physiology_column)
            try:
                os.mkdir(dir_path_phys)
            except:
                print('Results folder already exists')

    return dir_path

def create_model_folder_classification_static(dataset_name, chunk_size, target, dataset_type, model_type, problem_type='Static', physiology_columns=None):

    dir_path = path.dirname(path.dirname(os.path.realpath(__file__)))

    dir_path = path.join(dir_path, 'Models','Classification')

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, problem_type)

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, dataset_name)

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, dataset_type)

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, f'prediction_amount_{chunk_size}')

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, target)

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, model_type)

    try:
        os.mkdir(dir_path)
    except:
        pass

    current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = f'results_{current_datetime}'

    dir_path = path.join(dir_path, filename)

    try:
        os.mkdir(dir_path)
    except:
        pass

    if physiology_columns is not None:
        for physiology_column in physiology_columns:
            dir_path_phys = path.join(dir_path, physiology_column)
            try:
                os.mkdir(dir_path_phys)
            except:
                pass

    return dir_path

def create_model_folder_classification_static_temp(dataset_name, chunk_size, target, dataset_type, model_type, problem_type='Static', physiology_columns=None):

    dir_path = path.dirname(path.dirname(os.path.realpath(__file__)))

    dir_path = path.join(dir_path, 'Models','Classification')

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, problem_type)

    try:
        os.mkdir(dir_path)
    except:
        pass

    # dir_path = path.join(dir_path, target)
    #
    # try:
    #     os.mkdir(dir_path)
    # except:
    #     pass

    dir_path = path.join(dir_path, dataset_name)

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, dataset_type)

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, f'prediction_amount_{chunk_size}')

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, target)

    try:
        os.mkdir(dir_path)
    except:
        pass

    dir_path = path.join(dir_path, model_type)

    try:
        os.mkdir(dir_path)
    except:
        pass

    filename = f'results_temp'

    dir_path = path.join(dir_path, filename)

    try:
        os.mkdir(dir_path)
    except:
        pass

    if physiology_columns is not None:
        for physiology_column in physiology_columns:
            dir_path_phys = path.join(dir_path, physiology_column)
            try:
                os.mkdir(dir_path_phys)
            except:
                pass

    return dir_path

def perf_measure(y_actual, y_hat):
    TP = 0
    FP = 0
    TN = 0
    FN = 0

    for i in range(len(y_hat)):
        if y_actual[i]==y_hat[i]==1:
           TP += 1
        if y_hat[i]==1 and y_actual[i]!=y_hat[i]:
           FP += 1
        if y_actual[i]==y_hat[i]==0:
           TN += 1
        if y_hat[i]==0 and y_actual[i]!=y_hat[i]:
           FN += 1

    return(TP, FP, TN, FN)

def ConvertPanel2LSTMInput(X_data, y_data, sort=True):

    patient_ids = list(X_data.index.unique())

    if sort:
        patient_ids = sorted(patient_ids)

    # first find the longest sequence
    max_sequence = 0
    for patient_id in patient_ids:

        if X_data[X_data.index==patient_id].shape[0] > max_sequence:
            max_sequence = X_data[X_data.index==patient_id].shape[0]

    X_data_tensor = np.zeros((len(patient_ids), max_sequence, X_data.shape[1]))
    y_data_tensor = np.zeros((len(patient_ids), max_sequence))

    for i, patient_id in enumerate(patient_ids):
        data_temp = X_data[X_data.index==patient_id].values
        data_temp = np.vstack((data_temp, np.zeros((max_sequence - data_temp.shape[0], data_temp.shape[1]))))
        X_data_tensor[i, :, :] = data_temp
        y_data_tensor[i, :] = y_data[y_data.index==patient_id].values[-1]

    return X_data_tensor, y_data_tensor


def truncate_timeseries(data, max_length=24, unit='HOURS'):

    data_filt = []

    for patient_id in data['NUMBER'].unique():
        data_patient = data[data['NUMBER'] == patient_id]
        data_filt.append(data_patient[data_patient[unit] < max_length])

    data_filt = pd.concat(data_filt, axis=0).reset_index(drop=True)

    return data_filt


class NANScaler:

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = X.replace(0, np.nan)
        # X.loc[X[X==0].index, :] = np.nan
        # print(X)
        # X[X == 0] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            self.mean_ = np.nanmean(X, axis=0)
            self.scale_ = np.nanstd(X, axis=0)

        self.mean_[np.isnan(self.mean_)] = 0
        self.scale_[np.isnan(self.scale_)] = 1

    def transform(self, X):
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):

        self.fit(X)
        X = self.transform(X)

        return X


def find_nan_chunks(data, column, n_cutt_off):

    vals = data[column].values
    idxs = data.index.values
    idx0 = np.flatnonzero(np.r_[True, np.diff(np.isnan(vals)) != 0, True])
    count = np.diff(idx0)
    idx = idx0[:-1]
    valid_mask = (count >= n_cutt_off) & np.isnan(vals[idx])
    out_idx = idx[valid_mask]
    out_num = idxs[out_idx]
    out_count = count[valid_mask]
    out = zip(out_num, out_count)

    return out


def take_closest(myList, myNumber):
    """
    Assumes myList is sorted. Returns closest value to myNumber.

    If two numbers are equally close, return the smallest number.
    """
    pos = bisect_left(myList, myNumber)
    if pos == 0:
        return myList[0]
    if pos == len(myList):
        return myList[-1]
    before = myList[pos - 1]
    after = myList[pos]
    if after - myNumber < myNumber - before:
        return after
    else:
        return before

def wrap_labelsx(ax, width, break_long_words=False, fontsize=17, fontweight=3):
    labels = []
    for label in ax.get_xticklabels():
        text = label.get_text()
        labels.append(textwrap.fill(text, width=width,
                                    break_long_words=break_long_words))
        # print(type(textwrap.fill(text, width=width,
        #               break_long_words=break_long_words)))
    ax.set_xticks(ax.get_xticks())
    ax.set_yticks(ax.get_yticks())
    ax.set_xticklabels(labels, rotation=0, fontdict={'fontsize': fontsize, 'fontweight': fontweight})


def wrap_labelsy(ax, width, break_long_words=False, fontsize=17, fontweight=3):
    labels = []
    for label in ax.get_yticklabels():
        text = label.get_text()
        labels.append(textwrap.fill(text, width=width,
                                    break_long_words=break_long_words))
    ax.set_xticks(ax.get_xticks())
    ax.set_yticks(ax.get_yticks())
    ax.set_yticklabels(labels, fontdict={'fontsize': fontsize, 'fontweight': fontweight})


def create_stratified_cvs(data_list, binary_class_list, n_cv=10, seed=10):
    random.seed(seed)
    random.shuffle(data_list)

    data_class_0 = []
    data_class_1 = []
    for i, val in enumerate(binary_class_list):
        if val == 0:
            data_class_0.append(data_list[i])
        else:
            data_class_1.append(data_list[i])

    data_split_0 = chunk_into_n(lst=data_class_0, n=n_cv)
    data_split_1 = chunk_into_n(lst=data_class_1, n=n_cv)

    data_cv = {}

    for cv in range(n_cv):
        train_cvs = list(range(n_cv))
        train_cvs.remove(cv)
        train = []
        for train_cv in train_cvs:
            train += data_split_0[train_cv]
            train += data_split_1[train_cv]
        data_cv[cv] = (train, data_split_0[cv]+data_split_1[cv])

    return data_cv


def create_stratified_sample(data_list, binary_class_list, split_fraction=0.8, seed=10):
    random.seed(seed)
    random.shuffle(data_list)

    data_class_0 = []
    data_class_1 = []
    binary_class_list_0 = []
    binary_class_list_1 = []

    for i, val in enumerate(binary_class_list):
        if val == 0:
            data_class_0.append(data_list[i])
            binary_class_list_0.append(val)
        else:
            data_class_1.append(data_list[i])
            binary_class_list_1.append(val)


    n_class_0 = len(data_class_0)
    n_class_1 = len(data_class_1)

    n_class_0_1 = int(np.floor(n_class_0 * split_fraction))
    n_class_1_1 = int(np.floor(n_class_1 * split_fraction))

    split_1 = data_class_0[:n_class_0_1] + data_class_1[:n_class_1_1]
    split_2 = data_class_0[n_class_0_1:] + data_class_1[n_class_1_1:]

    return (split_1, binary_class_list_0), (split_2, binary_class_list_1)

def chunk_into_n(lst, n):
  size = int(np.ceil(len(lst) / n))
  return list(
    map(lambda x: lst[x * size:x * size + size],
    list(range(n)))
  )

def check_features_targets():
    pass

def check_data_integrity(data_ground_truth, data_check, check_sorting=False, n_checks=1000):

    data_ground_truth = data_ground_truth[data_ground_truth.index.isin(data_check.index)]

    columns_gt = set(data_ground_truth.columns)
    columns_check = set(data_check.columns)
    columns = list(columns_gt.intersection(columns_check))
    n_checks_completed = 0
    correct = 0
    errors = 0

    if data_ground_truth.shape[0] != data_check.shape[0]:
        print('Different number of rows!')

    if check_sorting:
        if not pd.testing.assert_index_equal(data_ground_truth.index, data_check.index):
            if pd.testing.assert_index_equal(data_ground_truth.sort_index().index, data_check.sort_index().index):
                print('Index mismatch, this is NOT due to sorting!')
            else:
                print('Index mismatch, this is due to sorting!')

    idxs = list(data_ground_truth.index)
    while n_checks_completed < n_checks:
        column = random.choice(columns)
        idx = random.choice(idxs)
        if column in data_check.columns:
            ground_truth = data_ground_truth.loc[idx, column]
            check = data_check.loc[idx, column]

            # print(ground_truth, check)

            if not np.isnan(ground_truth):
                if ground_truth == check:
                    correct += 1
                else:
                    errors += 1

                n_checks_completed += 1

    if errors == 0:
        return True, correct, errors
    else:
        return False, correct, errors

def check_dataset_integrity(data_set_1, data_set_2, dataset_type):
    # Check index contain same elements
    # Check index in the same order!

    # print(data_set_1.index, data_set_2.index)

    if data_set_1.shape[0] != data_set_2.shape[0]:
        print('Datasets have different number of rows')

    idx_1 = list(data_set_1.index)
    idx_2 = list(data_set_2.index)

    # print('idx_1', sorted(idx_1))
    # print('idx_2', sorted(idx_2))

    if idx_1 != idx_2:
        if sorted(idx_1) != sorted(idx_2):
            print(f'Index  in {dataset_type}, this is due to sorting!')
        else:
            print(f'Index mismatch in {dataset_type}, this is NOT due to sorting!')

    # if not pd.testing.assert_index_equal(data_set_1.index, data_set_2.index, check_order=False):


def check_dataset_independence(data_set_1, data_set_2):

    idx_1 = set(data_set_1.index)
    idx_2 = set(data_set_2.index)

    if len(idx_1.intersection(idx_2)) > 0:
        print('Datasets have overlapping index!!')

def visualise_calibration(preds_probs, ground_truth):

    bin_ranges = np.linspace(np.min(preds_probs), np.max(preds_probs) ,11)
    bins_pos = [0] * 10
    bins_neg = [0] * 10

    for i in range(preds_probs.shape[0]):
        found_flag = False
        counter = 0
        while not found_flag:
            if preds_probs[i] >= bin_ranges[counter] and preds_probs[i] <= bin_ranges[counter+1]:
                # print(ground_truth)
                if ground_truth['los_static_4day'].iloc[i] == 1:
                    bins_pos[counter] += 1
                else:
                    bins_neg[counter] += 1
                found_flag = True
            counter += 1

    x_data = []
    y_data = []

    for i in range(len(bins_pos)):
        if bins_pos[i] != 0  and bins_neg[i] != 0:
            x_data.append(((bin_ranges[i + 1] - bin_ranges[i]) / 2) + bin_ranges[i])
            y_data.append(bins_pos[i] / (bins_pos[i] + bins_neg[i]))

    plt.plot(x_data, y_data, 'r')
    plt.plot([0, 1], [0, 1], '--k')
    plt.xlabel('Mean Predicted value')
    plt.ylabel('Fraction of Positives')
    plt.grid()
    plt.tight_layout()
    plt.show()