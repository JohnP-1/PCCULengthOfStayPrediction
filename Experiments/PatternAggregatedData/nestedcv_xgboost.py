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


# seed_hyper = 42
seed = 10
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

########################################################################
############################ Parameters ################################
########################################################################

### Parameters ###
model_type = 'XGBoost'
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
n_experiments = 200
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

physiology_cols = []

patient_drop = True

patient_drop_list = []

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

ExperimentsObj.add_hyperparameter(name='n_estimators',
                                          low=125,
                                          high=500,
                                          values=[125, 250, 500],
                                          n_levels=3,
                                          param_type='int')

ExperimentsObj.add_hyperparameter(name='max_depth',
                                  low=3,
                                  high=15,
                                  values=[3, 4, 5],
                                  n_levels=3,
                                  param_type='int')

ExperimentsObj.add_hyperparameter(name='subsample',
                                  low=0.6,
                                  high=0.9,
                                  values=[0.7],
                                  n_levels=1,
                                  param_type='float')

ExperimentsObj.add_hyperparameter(name='colsample_bytree',
                                  low=0.6,
                                  high=0.9,
                                  values=[0.7],
                                  n_levels=1,
                                  param_type='float')

ExperimentsObj.add_hyperparameter(name='learning_rate',
                                  low=-3,
                                  high=0,
                                  values=[0.001, 0.005, 0.01, 0.015],
                                  n_levels=3,
                                  param_type='values')

ExperimentsObj.add_hyperparameter(name='reg_lambda',
                                  low=0,
                                  high=20,
                                  values=[0, 1, 10, 20],
                                  n_levels=4,
                                  param_type='int')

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
