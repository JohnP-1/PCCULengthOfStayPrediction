import pandas as pd
import random
import os.path as path
from DataLoader import *
from imputation_helper_functions import prepare_data, add2results, iterative_imputer_experiment
from GaussianProcessRegressorGPU import RbfModule, VariationalModule
import torch
import gpytorch

seed = 10

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

data_path_physiology = ''
data_path_demographics = ''

data_removal_fracs = [0.05, 0.1, 0.2, 0.4]
lr_list = [1e-3, 1e-2, 1e-1]
# n_epochs_list = [10, 50, 100, 250]
n_experiments = 1
individual_models = False

patient_data, patient_data_groundtruth, patient_data_columns = prepare_data(data_path_physiology,
                                                                            data_path_demographics,
                                                                            data_removal_fracs=data_removal_fracs,
                                                                            cut_off_frac=0.5,
                                                                            seed=10,
                                                                            all=True)

results = pd.DataFrame()
new_results = []

for frac in data_removal_fracs:
    print(f'processing frac = {frac}')
    for lr in lr_list:
        torch.cuda.empty_cache()

        parameters = {'lr': lr,
                      'module': VariationalModule,
                      'optimizer': torch.optim.Adam,
                      'max_epochs': 25,
                      'device': torch.device("cuda"),
                      'criterion': gpytorch.mlls.VariationalELBO,
                      'batch_size': 10000,
                      'verbose': 0}

        new_results.append(iterative_imputer_experiment(data_dict=patient_data[frac],
                                                        data_dict_ground_truth=patient_data_groundtruth,
                                                        data_columns=patient_data_columns,
                                                        estimator_type='GaussianProcessApproximateGPU',
                                                        estimator_parameters=parameters,
                                                        sample_posterior=False,
                                                        frac=frac,
                                                        frac_inducing=0.01,
                                                        individual_models=individual_models,
                                                        seed=seed))

results = add2results(results, new_results)
results.to_csv(path.join('Results', 'imputation_iterative_ApproximateGaussianProcess_0_01_inducingfrac_train_all.csv'))
