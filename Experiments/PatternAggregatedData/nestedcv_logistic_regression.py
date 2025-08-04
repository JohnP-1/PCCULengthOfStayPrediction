import sys

# adding Folder_2 to the system path
sys.path.insert(0, '')

from NestedCV import NestedCV, NestedCVPattern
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

seed = 10
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

########################################################################
############################ Parameters ################################
########################################################################

### Parameters ###
model_type = 'logistic_regression'
# chunk_size_list = [24, 48]
chunk_size_list = [24]
dataset_types = ['Pattern', 'demographic']
dataset_type = '_'.join(dataset_types + ['aggregated'])
# los_target = 4
# los_targets = [3, 4, 5]
# los_targets = [4, 5]
los_targets = [4]
# los_targets = [4, 5]

total_data = 48
n_experiments = 50
early_stopping = False
positive_negative_only = True
# target_column = 'los_static_4day'

n_cv_outer = 5
n_cv_inner = 5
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

patient_drop = False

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

### Experiment Creation ###
ExperimentsObj = Experiments(n_experiments=n_experiments,
                             seed=seed)

ExperimentsObj.add_hyperparameter(name='C',
                                  low=-3,
                                  high=3,
                                  values=None,
                                  n_levels=3,
                                  param_type='exp')

ExperimentsObj.add_hyperparameter(name='l1_ratio',
                                  low=0,
                                  high=1,
                                  values=None,
                                  n_levels=3,
                                  param_type='float')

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

ExperimentsObj.add_hyperparameter(name='mining_frequency',
                                  low=None,
                                  high=None,
                                  values=[0.3, 0.5, 0.75, 0.9],
                                  n_levels=3,
                                  param_type='values')

ExperimentsObj.add_hyperparameter(name='aggregation_freq',
                                  low=None,
                                  high=None,
                                  values=['30M', '1H', '2H'],
                                  n_levels=3,
                                  param_type='values')

ExperimentsObj.generate_experiments(search_type='random')

############################## Load Data ###############################

chunk_size = 24
los_cutoff = 1
imputed = True
smoothing = True
los_target = 4
target_column = f'los_static_{los_target}day'
drop = False

NestedCVObj = NestedCVPattern(seed=seed)

NestedCVObj.run(experiments=ExperimentsObj,
                n_cv_outer=n_cv_outer,
                n_cv_inner=n_cv_inner,
                target_column=target_column,
                imputation=imputed,
                model_type=model_type,
                los_target=los_target,
                dataset_type=dataset_type,
                chunk_size=chunk_size,
                total_data=total_data,
                dataset_types=dataset_types,
                los_cutoff=los_cutoff,
                smoothing=False,
                demographic_path=demographic_path,
                save_path=save_path,
                positive_negative_only=positive_negative_only,
                internal_test=False,
                external_test=True)
