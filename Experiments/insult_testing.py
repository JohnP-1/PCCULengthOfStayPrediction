import pandas as pd
import numpy as np


def analyse_insults(data,
                    insult_limit_threshold,
                    insult_limit_threshold_time,
                    insult_limit_stabilisation_time,
                    insult_limit_type='high'):

    if insult_limit_type == 'high':
        insult_bool = data['value'] >= insult_limit_threshold
    else:
        insult_bool = data['value'] <= insult_limit_threshold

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
                    # Detect that an insult has occured and log it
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
                        # Final length of insult is recorded
                        flag_insult = False
                        insult_end_idx = i - count_stab
                        if insult_limit_type == 'high':
                            print(data.loc[insult_start_idx:insult_end_idx, 'value'])
                            total_pressure_time_index += np.sum(data.loc[insult_start_idx:insult_end_idx, 'value'] - insult_limit_threshold) * (60/60)
                        else:
                            total_pressure_time_index += np.sum(insult_limit_threshold - data.loc[insult_start_idx:insult_end_idx, 'value']) * (60/60)

                else:
                    flag_stab = True
                    count_stab = 1
            else:
                total_insult_time += count_stab
                flag_stab = False
                count_stab = 0
                total_insult_time += 1

    insult_ratio = total_insult_time/insult_bool.shape[0]
    insult_per_data_point = total_insult_count/insult_bool.shape[0]

    return total_insult_count, total_insult_time, insult_ratio, insult_per_data_point, total_pressure_time_index


def series2insultsequence(data,
                          insult_limit_threshold,
                          insult_limit_threshold_time,
                          insult_limit_stabilisation_time,
                          insult_limit_type='high'):

    if insult_limit_type == 'high':
        insult_bool = data['value'] >= insult_limit_threshold
    else:
        insult_bool = data['value'] <= insult_limit_threshold


    flag_thresh = False
    flag_stab = False       #Flag for if threshold has been breached?
    flag_insult = False     #Flag for if an insult is currently occuring
    count_stab = 0

    total_insult_count = 0
    total_insult_time = 0

    insult_list_binary = [0]
    insult_list_binary_long = []
    insult_list_pressure_time_index = [0]

    for i in range(insult_bool.shape[0]):
        insult_list_binary_long.append(0)
        if not flag_insult:
            temp_value = insult_bool.iloc[i]
            if insult_bool.iloc[i]:
                if flag_thresh:
                    count_thresh += 1
                    if count_thresh >= insult_limit_threshold_time:
                        flag_insult = True
                        total_insult_count += 1
                        total_insult_time += count_thresh
                        # An insult has occured, change the
                        insult_list_binary_long[-count_thresh:] = [1] * count_thresh
                        insult_list_binary.append(1)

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
                        insult_list_binary_long[-count_stab:] = [0]*count_stab
                        insult_list_binary.append(0)
                        if insult_limit_type == 'high':
                            pressure_time_index = np.sum(data.loc[insult_start_idx:insult_end_idx, 'value'] - insult_limit_threshold) * (60/60)
                        else:
                            print(insult_limit_threshold - data.loc[insult_start_idx:insult_end_idx, 'value'])
                            pressure_time_index = np.sum(insult_limit_threshold - data.loc[insult_start_idx:insult_end_idx, 'value']) * (60/60)

                        insult_list_pressure_time_index.append(pressure_time_index)
                        insult_list_pressure_time_index.append(0)
                else:
                    flag_stab = True
                    count_stab = 1
            else:
                total_insult_time += count_stab
                flag_stab = False
                count_stab = 0
                total_insult_time += 1

    return insult_list_binary, insult_list_binary_long, insult_list_pressure_time_index


Time = list(range(0, 17))
value = [0, 0, 5, 5, 5, 5, 100, 0, 5, 0, 0, 0, 0, 0, 5, 5, 0]

data_test = pd.DataFrame(zip(Time, value), columns=['Time Stamp', 'value'])
insult_list_binary, insult_list_binary_long, insult_list_pressure_time_index = series2insultsequence(data=data_test,
                                                                                                     insult_limit_threshold=3,
                                                                                                     insult_limit_threshold_time=5,
                                                                                                     insult_limit_stabilisation_time=5,
                                                                                                     insult_limit_type='high')
