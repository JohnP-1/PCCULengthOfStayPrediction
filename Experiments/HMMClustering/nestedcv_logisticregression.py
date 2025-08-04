import sys

# adding Folder_2 to the system path
sys.path.insert(0, '')

from NestedCV import NestedCVCluster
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


seeds = [10]

########################################################################
############################ Parameters ################################
########################################################################

### Parameters ###
model_type = 'logistic_regression'
# chunk_size_list = [24, 48]
chunk_size_list = [24]
dataset_types = ['Clustered', 'demographic']
dataset_type = '_'.join(dataset_types)
# los_target = 4
# los_targets = [3, 4, 5]
# los_targets = [4, 5]
los_targets = [4]
# los_targets = [4, 5]

total_data = 48
n_experiments = 1
# n_experiments = 25
early_stopping = False
# target_column = 'los_static_4day'

n_cv_outer = 5
n_cv_inner = 5
# stratification_types = ['random', 'balanced']
# stratification_types = ['balanced', 'random']
stratification_types = ['balanced']
smoothing = True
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

for n_clusters in [10]:
    for scaling_clustering in [True, False]:
        for seed in seeds:
            for stratification in stratification_types:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                ### Experiment Creation ###
                ExperimentsObj = Experiments(n_experiments=n_experiments,
                                             seed=seed)

                ExperimentsObj.add_hyperparameter(name='C',
                                                  low=None,
                                                  high=None,
                                                  values=[1e-3, 10e-2, 10e-1, 10e-0, 10e1, 10e2, 10e3],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='l1_ratio',
                                                  low=None,
                                                  high=None,
                                                  values=[0, 0.2, 0.4, 0.6, 0.8, 1],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='penalty',
                                                  low=None,
                                                  high=None,
                                                  values=['elasticnet'],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='solver',
                                                  low=None,
                                                  high=None,
                                                  values=['saga'],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='class_weight',
                                                  low=0,
                                                  high=1,
                                                  values=['balanced'],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='random_state',
                                                  low=0,
                                                  high=1,
                                                  values=[seed],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='max_iter',
                                                  low=None,
                                                  high=1,
                                                  values=[10000],
                                                  n_levels=None,
                                                  param_type='values')

                # ExperimentsObj.generate_experiments(search_type='random')
                ExperimentsObj.generate_experiments(search_type='grid')
                ############################## Load Data ###############################

                chunk_size = 24
                los_cutoff = 1
                imputed = True
                smoothing = True
                los_target = 4
                target_column = f'los_static_{los_target}day'
                drop = False

                save_path = f''
                folder_name = f'DATASET_medical_TOTALDATA_192hrs_CHUNKSIZE_{chunk_size}hrs_IMPUTED_{imputed}_LOSCUTOFF_{los_cutoff}_SMOOTHING_{smoothing}'
                load_path = path.join(save_path, folder_name)
                data_Y = pd.read_csv(path.join(load_path, 'targets.csv'))

                data_demographic = pd.read_csv(path.join(demographic_path, 'Demographics_combined.csv'))

                data_X = load_selection_data(data_demographic, filepath=physiology_path, verbosity=False)
                # data_X = truncate_timeseries(data=data_X, max_length=chunk_size, unit='HOURS')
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

                data_X = data_X.set_index('NUMBER')
                data_Y = data_Y.set_index('NUMBER')
                data_demographic = data_demographic.set_index('NUMBER')
                # data_final = join_datasets(datasets=[data_X, data_demographic_processed], join_on='NUMBER')
                patient_ids_all = list(data_X.index.unique())
                data_Y = data_Y.loc[patient_ids_all, :]
                data_Y = data_Y[data_Y['chunk_idx'] == 0]
                # data_Y = data_Y.set_index('NUMBER')

                ### Randomly shuffle these in ready for splitting into CV and external validation/test ###
                random.Random(seed).shuffle(patient_ids_all)

                ### Make sure the Y data contains the same patients ###
                data_Y = data_Y.loc[patient_ids_all, :]

                NestedCVObj = NestedCVCluster(seed=seed)

                NestedCVObj.run(data_X=data_X,
                                data_Y=data_Y,
                                n_clusters=n_clusters,
                                clustering_type='hmm',
                                data_demographic=data_demographic_processed,
                                experiments=ExperimentsObj,
                                n_cv_outer=n_cv_outer,
                                n_cv_inner=n_cv_inner,
                                target_column=target_column,
                                imputation=imputed,
                                model_type=model_type,
                                los_target=los_target,
                                dataset_type=dataset_type,
                                chunk_size=chunk_size,
                                total_data=total_data,
                                stratification=stratification,
                                smoothing=smoothing,
                                scaling=False,
                                scaling_clustering=scaling_clustering,
                                physiology_cols=physiology_cols,
                                truncate_train=True,
                                truncate_hours=24,
                                drop_patients=patient_drop_list,
                                internal_test=True,
                                external_test=True,
                                debugging=False)
