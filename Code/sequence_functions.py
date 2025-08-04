import pandas as pd
import numpy as np
from helper_functions import *
from ast import literal_eval
from sequential.seq2pat import Seq2Pat, Attribute
from sequential.pat2feat import Pat2Feat
from sequential.dpm import dichotomic_pattern_mining, DichotomicAggregation


def univariate_series2sequence_zscore(data, z_score_limits=(-2, -1, 0, 1, 2), limit_diff=0.5):

    """ Convert a series to a series to a discrete sequence based on z_score"""

    z_score_means = np.nanmean(data, axis=0)
    z_score_stds = np.nanstd(data, axis=0)

    z_scores = calculate_z_scores(data=data,
                                  z_score_mean=z_score_means,
                                  z_score_std=z_score_stds)

    z_scores_discretised = discretise_zscore(z_scores=z_scores,
                                             z_score_limits=z_score_limits,
                                             limit_diff=limit_diff)

    return z_scores_discretised

def discretise_zscore(z_scores, z_score_limits=(-2, -1, 0, 1, 2), limit_diff=0.5):

    # assumes that the limits are sorted

    z_scores_discretised = z_scores.copy()


    for i in range(z_scores_discretised.shape[1]):
        limit = z_score_limits[0]
        z_scores_discretised.loc[z_scores[z_scores.iloc[:, i] < limit - limit_diff].index, z_scores.columns[i]] = limit
        for j, limit in enumerate(z_score_limits):
            # print('entered')
            limit_low = z_score_limits[j] - limit_diff
            limit_high = z_score_limits[j] + limit_diff
            z_scores_discretised.loc[z_scores[(z_scores.iloc[:, i] >= limit_low) & (
                        z_scores.iloc[:, i] < limit_high)].index, z_scores.columns[i]] = limit
        limit = z_score_limits[-1]
        z_scores_discretised.loc[
            z_scores[z_scores.iloc[:, i] >= limit + limit_diff].index, z_scores.columns[i]] = limit

    return z_scores_discretised

def calculate_z_scores(data, z_score_mean, z_score_std):

    z_scores = data.copy()

    for i in range(data.shape[1]):
        if z_score_std[i] != 0:
            z_scores.iloc[:, i] = (data.iloc[:, i] - z_score_mean[i]) / z_score_std[i]
        else:
            z_scores.iloc[:, i] = 0

    return z_scores


def create_sequence_dataframe(data,
                              patient_ids,
                              los_cuttoff,
                              n_chunks_analysis,
                              time_column,
                              time_chunk_size,
                              cutoff_frac,
                              frequency):



    sequence_dataframe = []

    for count, patient_id in enumerate(patient_ids):
        print(f'Working on patient {count+1} of {len(patient_ids)}')
        patient_data = data[data['NUMBER'] == patient_id].sort_values(['Time Stamp'])

        entry = create_sequence_entry(patient_data=patient_data,
                                      los_cuttoff=los_cuttoff,
                                      z_score_limits=z_score_limits,
                                      n_chunks_analysis=n_chunks_analysis,
                                      time_column=time_column,
                                      time_chunk_size=time_chunk_size,
                                      cutoff_frac=cutoff_frac,
                                      frequency=frequency)

        sequence_dataframe.append(entry)

    return pd.concat(sequence_dataframe, axis=0).reset_index(drop=True)


def create_sequence_entry(patient_data,
                          los_cuttoff,
                          z_score_limits,
                          n_chunks_analysis,
                          time_column,
                          time_chunk_size,
                          cutoff_frac,
                          frequency):

    # pattern_dataframe_entry = pd.DataFrame([], columns=['event_sequence', 'label'])
    pattern_dataframe = []

    patient_los = (patient_data['Time Stamp'].iloc[-1] - patient_data['Time Stamp'].iloc[0]).total_seconds()/3600

    if patient_los >= los_cuttoff:
        patient_los_binary = 1
    else:
        patient_los_binary = 0

    patient_data_chunks = chunk_data_idx(data=patient_data,
                                         time_column=time_column,
                                         chunk_size=time_chunk_size,
                                         cutoff_frac=cutoff_frac,
                                         frequency=frequency)

    columns = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']

    # print(patient_data_chunks)

    # Cycle through all the chunks to use in the analysis
    for i in range(n_chunks_analysis):
        # print(f'Entered, {i}, {len(patient_data_chunks)}')
        if i < len(patient_data_chunks):
            patient_data_chunk = patient_data.loc[patient_data_chunks[i], columns]
            # If there is any data in the chunk, any chunks with less than half the data will already
            # have been cut.
            if patient_data_chunk.shape[0] > 1:
                z_scores_discretised = univariate_series2sequence_zscore(data=patient_data_chunk,
                                                                         z_score_limits=z_score_limits,
                                                                         limit_diff=0.5)
            else:
                z_scores_discretised = None

    if z_scores_discretised is not None:
        for column in z_scores_discretised:
            pattern_dataframe_entry = {}
            pattern_dataframe_entry['event_sequence'] = [z_scores_discretised[column].tolist()]
            pattern_dataframe_entry['label'] = patient_los_binary
            # pattern_dataframe_entry['value'] = [[1] * len(z_scores_discretised)]
            pattern_dataframe_entry['patient_id'] = patient_data['NUMBER'].iloc[0]
            pattern_dataframe_entry['Measurement'] = column

            pattern_dataframe.append(pd.DataFrame.from_dict(pattern_dataframe_entry))

        pattern_dataframe = pd.concat(pattern_dataframe, axis=0).reset_index(drop=True)

    else:
        pattern_dataframe = pd.DataFrame([], columns=['event_sequence', 'label', 'patient_id', 'Measurement'])

    return pattern_dataframe

def mine_dichotomic_patterns():
    pass

def age_normalise_physiology_min_max(physiology_data,
                                     physiology_columns,
                                     insult_limits,
                                     bins,
                                     bin_labels,
                                     age):

    patient_insult_limits = {}
    for physiology_col in physiology_columns:
        patient_insult_limits[physiology_col] = {}
        for limit_type in ['high', 'low']:
            insult_limit = determine_insult_limits(insult_limits=insult_limits,
                                    insult_limit_type=limit_type,
                                    variable=physiology_col,
                                    age=age)
            if insult_limit is not None:
                patient_insult_limits[physiology_col][limit_type] = insult_limit
            else:
                if limit_type == 'low':
                    patient_insult_limits[physiology_col][limit_type] = 0
                else:
                    patient_insult_limits[physiology_col][limit_type] = 100

        physiology_data[physiology_col] = (physiology_data[physiology_col] - patient_insult_limits[physiology_col]['low']) / (patient_insult_limits[physiology_col]['high'] - patient_insult_limits[physiology_col]['low'])

    physiology_data_discretised = physiology_data.copy(deep=True)

    for physiology_col in physiology_columns:
        physiology_data_discretised[physiology_col] = pd.cut(physiology_data_discretised[physiology_col],
                                         bins=bins,
                                         right=True,
                                         labels=bin_labels)


    n = len(physiology_columns)


    return physiology_data_discretised

def create_sequence_dataframe(data,
                              targets,
                              physiology_columns):

    patient_ids = list(data['NUMBER'].unique())
    pattern_dataframe = []

    for patient_id in patient_ids:

        pattern_dataframe_entry = {}

        for physiology_column in physiology_columns:
            sequence = data[data['NUMBER']==patient_id][physiology_column].to_list()
            pattern_dataframe_entry['event_sequence'] = [sequence]
            pattern_dataframe_entry['label'] = targets[targets.index==patient_id]
            pattern_dataframe_entry['patient_id'] = patient_id
            pattern_dataframe_entry['Measurement'] = physiology_column
            pattern_dataframe.append(pd.DataFrame.from_dict(pattern_dataframe_entry))

    pattern_dataframe = pd.concat(pattern_dataframe, axis=0)

    return pattern_dataframe

