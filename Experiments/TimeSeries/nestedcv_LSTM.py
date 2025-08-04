import sys

# adding Folder_2 to the system path
sys.path.insert(0, '')

from NestedCV import NestedCVSequence
import pandas as pd
from helper_functions import *
from DataLoader import *
from LSTMModel import *
import torch
from LSTMBasedFunctions import *
from torch.utils.data import DataLoader
import warnings
import seaborn as sns
import pickle
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.manifold import TSNE

warnings.filterwarnings("error")
pd.options.mode.chained_assignment = None  # default='warn'
import copy

# seed_hyper = 42
seed = 5
# seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0]
# seeds = [10]

########################################################################
############################ Parameters ################################
########################################################################

### Parameters ###
model_type = 'LSTM'
# chunk_size_list = [24, 48]
chunk_size_list = [24]
dataset_types = ['aggregated', 'demographic']
dataset_type_orig = 'Sequence'
# dataset_feature_extraction_types = ['aggregated', 'all', 'raw']
dataset_feature_extraction_types = ['raw']
# dataset_feature_extraction_types = ['panel', 'raw', 'medical', 'aggregated', 'all']
# chunk_size_timeseries_list = [1, 2, 4]
chunk_size_timeseries_list = [24]
# los_target = 4
# los_targets = [3, 4, 5]
# los_targets = [4, 5]
los_targets = [4]
# los_targets = [4, 5]

total_data = 48
n_experiments = 10
early_stopping = False
# target_column = 'los_static_4day'

n_cv_outer = 5
n_cv_inner = 5
# stratification_types = ['random', 'balanced']
# stratification_types = ['balanced', 'random']
stratification_types = ['balanced']
# split_test = 0.2
# split_external_val = 0.5
# split_train = 1 - (1 / n_cv)
# split_val = 1 / n_cv

reduction = None
if reduction is not None:
    n_components = 25
else:
    n_components = 0

physiology_cols = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']
aggregations = {'mean': True,
                'median': True,
                'std': True,
                'range': True,
                'IQR': True,
                'kurtosis': True,
                'polynomial': True,
                'polynomial_order': 5}

patient_drop = True


### evaluation metrics ###
auroc = True
auprc = True
f1 = True
precision = True
recall = True
tpr = True

### Define key paths ###
save_path = f''
demographic_path = ''
physiology_path = ''

if patient_drop:
    # drop patients not in the retro pilot study:
    patient_drop_list = []

else:
    patient_drop_list = []

for dataset_feature_extraction_type in dataset_feature_extraction_types:
    for chunk_size_timeseries in chunk_size_timeseries_list:
        for stratification in stratification_types:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            ### Experiment Creation ###
            ExperimentsObj = Experiments(n_experiments=n_experiments,
                                         seed=seed)

            ExperimentsObj.add_hyperparameter(name='hidden_size',
                                              low=5,
                                              high=250,
                                              n_levels=3,
                                              values=None,
                                              param_type='int')

            ExperimentsObj.add_hyperparameter(name='num_layers',
                                              low=1,
                                              high=3,
                                              n_levels=3,
                                              values=None,
                                              param_type='int')

            ExperimentsObj.add_hyperparameter(name='batch_size',
                                              low=5,
                                              high=50,
                                              n_levels=3,
                                              values=None,
                                              param_type='int')

            ExperimentsObj.add_hyperparameter(name='dropout',
                                              low=0,
                                              high=1,
                                              n_levels=3,
                                              values=None,
                                              param_type='float')

            ExperimentsObj.add_hyperparameter(name='lr',
                                              low=None,
                                              high=None,
                                              values=[1e-5, 1e-4, 1e-3],
                                              param_type='values')

            ExperimentsObj.add_hyperparameter(name='n_epochs',
                                              low=5,
                                              high=500,
                                              n_levels=3,
                                              values=None,
                                              param_type='int')

            ExperimentsObj.generate_experiments(search_type='random')
            ############################## Load Data ###############################

            chunk_size = 24
            los_cutoff = 1
            imputed = True
            smoothing = True
            los_target = 4
            target_column = f'los_static_{los_target}day'
            drop = False

            ########################################################################
            #################### Load the Processed Data ###########################
            ########################################################################

            ### Load the Demographic data and process it
            data_demographic = pd.read_csv(path.join(demographic_path, 'Demographics_combined.csv'))

            dataset_type = 'aggregated'

            chunk_size_max = int(np.floor(chunk_size / chunk_size_timeseries))

            # print(chunk_size, chunk_size_timeseries, chunk_size_max)

            if dataset_feature_extraction_type == 'medical':
                save_path = f''
                folder_name = f'DATASET_{dataset_feature_extraction_type}_TOTALDATA_192hrs_CHUNKSIZE_{chunk_size_timeseries}hrs_IMPUTED_{True}_LOSCUTOFF_{los_cutoff}_SMOOTHING_{True}'
                load_path = path.join(save_path, folder_name)
                data_X = pd.read_csv(path.join(load_path, 'data_auto_extracted.csv'))
                data_Y = pd.read_csv(path.join(load_path, 'targets.csv'))
                data_demographic_processed = process_demographic_static(demographic_data=data_demographic,
                                                                        onehot_encode=True)

                data_X = data_X[data_Y['los_static'] >= chunk_size / 24]
                data_Y = data_Y[data_Y['los_static'] >= chunk_size / 24]

                data_X = data_X.sort_values(['NUMBER', 'chunk_idx']).reset_index(drop=True)
                data_Y = data_Y.sort_values(['NUMBER', 'chunk_idx']).reset_index(drop=True)

                data_X = data_X[data_X['chunk_idx'] < chunk_size_max]
                data_Y = data_Y[data_Y['chunk_idx'] < chunk_size_max]

                data_final = join_datasets(datasets=[data_X, data_demographic_processed], join_on='NUMBER')
                data_final['Time Stamp Norm'] = pd.Timestamp('2020-01-01')
                data_final['Time Stamp Norm'] += pd.to_timedelta(data_final['chunk_idx'], unit='h')
                data_final['Time Stamp Norm'] = data_final['Time Stamp Norm'] - pd.Timestamp('2020-01-01')

                data_Y = data_Y.set_index('NUMBER')

            elif dataset_feature_extraction_type == 'panel':
                save_path = f''
                folder_name = f'DATASET_{dataset_feature_extraction_type}_TOTALDATA_48hrs_CHUNKSIZE_{chunk_size_timeseries}hrs_IMPUTED_{True}_LOSCUTOFF_{los_cutoff}_SMOOTHING_{False}'
                load_path = path.join(save_path, folder_name)
                data_X = pd.read_csv(path.join(load_path, 'data_auto_extracted.csv'))
                data_Y = pd.read_csv(path.join(load_path, 'targets.csv'))
                data_demographic_processed = process_demographic_static(demographic_data=data_demographic,
                                                                        onehot_encode=True)

                data_X = data_X[data_Y['los_static'] >= chunk_size / 24]
                data_Y = data_Y[data_Y['los_static'] >= chunk_size / 24]

                data_X = data_X.sort_values(['NUMBER', 'chunk_idx']).reset_index(drop=True)
                data_Y = data_Y.sort_values(['NUMBER', 'chunk_idx']).reset_index(drop=True)

                data_X = data_X[data_X['chunk_idx'] < chunk_size_max]
                data_Y = data_Y[data_Y['chunk_idx'] < chunk_size_max]

                data_final = join_datasets(datasets=[data_X, data_demographic_processed], join_on='NUMBER')
                data_final['Time Stamp Norm'] = pd.Timestamp('2020-01-01')
                data_final['Time Stamp Norm'] += pd.to_timedelta(data_final['chunk_idx'], unit='h')
                data_final['Time Stamp Norm'] = data_final['Time Stamp Norm'] - pd.Timestamp('2020-01-01')

                data_Y = data_Y.set_index('NUMBER')

                ### Obtain a list of all patient_ids
                patient_ids_all = list(data_final.index.unique())

                ### Randomly shuffle these in ready for splitting into CV and external validation/test ###
                random.Random(seed).shuffle(patient_ids_all)

                ### Make sure the Y data contains the same patients ###
                data_Y = data_Y.loc[patient_ids_all, :]

            elif dataset_feature_extraction_type == 'raw':
                save_path = f''
                folder_name = f'DATASET_medical_TOTALDATA_192hrs_CHUNKSIZE_{chunk_size_timeseries}hrs_IMPUTED_{True}_LOSCUTOFF_{los_cutoff}_SMOOTHING_{True}'
                load_path = path.join(save_path, folder_name)
                data_Y = pd.read_csv(path.join(load_path, 'targets.csv'))
                data_X = load_selection_data(data_demographic, filepath=physiology_path, verbosity=False)
                data_X = truncate_timeseries(data=data_X, max_length=chunk_size, unit='HOURS')
                # data_Y_list = []
                # for patient_id in data_X['NUMBER'].unique():
                #     # print(data_Y[data_Y['NUMBER']==patient_id].shape, pd.DataFrame(np.repeat(data_Y[data_Y['NUMBER']==patient_id].values[0, :], data_X[data_X['NUMBER']==patient_id].shape[0], axis=0)).shape, data_X[data_X['NUMBER']==patient_id].shape[0])
                #     data_Y_list.append(pd.DataFrame(np.repeat(data_Y_ind[data_Y_ind['NUMBER']==patient_id].values[0, :].reshape((1, -1)), data_X[data_X['NUMBER']==patient_id].shape[0], axis=0), columns=data_Y_ind.columns))
                # data_Y = pd.concat(data_Y_list, axis=0).reset_index(drop=True)
                data_demographic_processed = process_demographic_static(demographic_data=data_demographic,
                                                                        onehot_encode=True)

                data_X = data_X.sort_values(['NUMBER', 'Time Stamp']).reset_index(drop=True)
                data_Y = data_Y.sort_values(['NUMBER']).reset_index(drop=True)

                # Remove any patients whose LoS is below the LoS threshold
                data_Y = data_Y[data_Y['los_static'] >= chunk_size / 24]
                data_X = data_X[
                    data_X['NUMBER'].isin(data_Y[data_Y['los_static'] >= chunk_size / 24]['NUMBER'].unique())]

                # data_X = data_X[data_X['chunk_idx'] <= ]
                # data_Y = data_Y[data_Y['NUMBER'].isin(data_Y_ind[data_Y_ind['los_static'] >= chunk_size / 24]['NUMBER'].unique())]

                # data_X = data_X.set_index('NUMBER')
                data_Y = data_Y.set_index('NUMBER')
                data_final = join_datasets(datasets=[data_X, data_demographic_processed], join_on='NUMBER')
                patient_ids_all = list(data_final.index.unique())
                data_Y = data_Y.loc[patient_ids_all, :]
                # data_Y = data_Y.set_index('NUMBER')

            elif dataset_feature_extraction_type == 'aggregated':
                save_path = f''
                folder_name = f'DATASET_medical_TOTALDATA_192hrs_CHUNKSIZE_{chunk_size_timeseries}hrs_IMPUTED_{True}_LOSCUTOFF_{los_cutoff}_SMOOTHING_{True}'
                load_path = path.join(save_path, folder_name)
                data_Y = pd.read_csv(path.join(load_path, 'targets.csv'))
                data_X = load_selection_data(data_demographic, filepath=physiology_path, verbosity=False)
                data_X = truncate_timeseries(data=data_X, max_length=chunk_size, unit='HOURS')
                # data_Y_list = []
                # for patient_id in data_X['NUMBER'].unique():
                #     # print(data_Y[data_Y['NUMBER']==patient_id].shape, pd.DataFrame(np.repeat(data_Y[data_Y['NUMBER']==patient_id].values[0, :], data_X[data_X['NUMBER']==patient_id].shape[0], axis=0)).shape, data_X[data_X['NUMBER']==patient_id].shape[0])
                #     data_Y_list.append(pd.DataFrame(np.repeat(data_Y_ind[data_Y_ind['NUMBER']==patient_id].values[0, :].reshape((1, -1)), data_X[data_X['NUMBER']==patient_id].shape[0], axis=0), columns=data_Y_ind.columns))
                # data_Y = pd.concat(data_Y_list, axis=0).reset_index(drop=True)
                data_demographic_processed = process_demographic_static(demographic_data=data_demographic,
                                                                        onehot_encode=True)

                data_X = data_X.sort_values(['NUMBER', 'Time Stamp']).reset_index(drop=True)
                data_Y = data_Y.sort_values(['NUMBER']).reset_index(drop=True)

                # Remove any patients whose LoS is below the LoS threshold
                data_Y = data_Y[data_Y['los_static'] >= chunk_size / 24]
                data_X = data_X[
                    data_X['NUMBER'].isin(data_Y[data_Y['los_static'] >= chunk_size / 24]['NUMBER'].unique())]
                # data_Y = data_Y[data_Y['NUMBER'].isin(data_Y_ind[data_Y_ind['los_static'] >= chunk_size /

                data_X = aggregate_physiology(data=data_X,
                                              aggregations=aggregations,
                                              frequency=chunk_size_timeseries)

                # data_X = data_X.set_index('NUMBER')
                data_Y = data_Y.set_index('NUMBER')
                data_final = join_datasets(datasets=[data_X, data_demographic_processed], join_on='NUMBER')

                # print(data_final)
                patient_ids_all = list(data_final.index.unique())
                data_Y = data_Y.loc[patient_ids_all, :]

            elif dataset_feature_extraction_type == 'all':
                data_raw = truncate_timeseries(data=data_raw, max_length=chunk_size, unit='HOURS')

            # print(dataset_feature_extraction_type)
            #
            # print(data_final)
            #
            # print(data_Y)

            NestedCVObj = NestedCVSequence(seed=seed)

            NestedCVObj.run(data_X=data_final,
                            data_Y=data_Y,
                            experiments=ExperimentsObj,
                            n_cv_outer=n_cv_outer,
                            n_cv_inner=n_cv_inner,
                            target_column=target_column,
                            imputation=imputed,
                            model_type=model_type,
                            los_target=los_target,
                            dataset_type=dataset_type,
                            chunk_size=chunk_size,
                            chunk_size_timeseries=chunk_size_timeseries,
                            total_data=total_data,
                            stratification=stratification,
                            drop_patients=patient_drop_list,
                            internal_test=True,
                            external_test=True,
                            debugging=False)
