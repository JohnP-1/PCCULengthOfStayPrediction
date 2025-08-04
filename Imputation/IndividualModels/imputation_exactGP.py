import pandas as pd
import random
import os.path as path
from DataLoader import *
from Imputation import prepare_data, add2results, iterative_imputer_experiment
from GaussianProcessRegressorGPU import RbfModule
import torch

seed = 10

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

data_path_physiology = ''
data_path_demographics = ''

data_removal_fracs = [0.05, 0.1, 0.2, 0.4]
lr_list = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
# n_epochs_list = [10, 50, 100, 250]
n_epochs_list = [10]
n_experiments = 1

patient_data, patient_data_groundtruth, patient_data_columns = prepare_data(data_path_physiology,
                                                                            data_path_demographics,
                                                                            data_removal_fracs=data_removal_fracs,
                                                                            cut_off_frac=0.5,
                                                                            seed=10)

results = pd.DataFrame()
new_results = []

for frac in data_removal_fracs:
    print(f'processing frac = {frac}')
    for i in range(n_experiments):
        torch.cuda.empty_cache()

        lr = random.choice(lr_list)
        n_epochs = random.choice(n_epochs_list)

        parameters = {'lr': lr,
                     'module': RbfModule,
                     'optimizer': torch.optim.Adam,
                     'max_epochs':n_epochs,
                     'device': torch.device("cuda"),
                     'batch_size': -1,
                     'verbose': 0}


        new_results.append(iterative_imputer_experiment(data_dict=patient_data[frac],
                                                         data_dict_ground_truth=patient_data_groundtruth,
                                                         data_columns=patient_data_columns,
                                                         estimator_type='GaussianProcessExactGPU',
                                                         estimator_parameters=parameters,
                                                         sample_posterior=False,
                                                         frac=frac,
                                                         seed=seed))

results = add2results(results, new_results)
results.to_csv('imputation_iterative_ExactGaussianProcess.csv')
