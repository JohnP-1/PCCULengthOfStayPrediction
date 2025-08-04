import pandas as pd
import random
import os.path as path
from DataLoader import *
from Imputation import prepare_data, add2results, iterative_imputer_experiment
import torch
import gpytorch

seed = 10

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

data_path_physiology = ''
data_path_demographics = ''

data_removal_fracs = [0.05, 0.1, 0.2, 0.4]
alpha_1_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e1, 1e2, 1e3, 1e4, 1e5]
alpha_2_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e1, 1e2, 1e3, 1e4, 1e5]
lambda_1_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e1, 1e2, 1e3, 1e4, 1e5]
lambda_2_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e1, 1e2, 1e3, 1e4, 1e5]
n_experiments = 100
individual_models = True

patient_data, patient_data_groundtruth, patient_data_columns = prepare_data(data_path_physiology,
                                                                            data_path_demographics,
                                                                            data_removal_fracs=data_removal_fracs,
                                                                            cut_off_frac=0.5,
                                                                            seed=10)

results = pd.DataFrame()
new_results = []

alpha_1_experiment = np.random.randint(low=0, high=len(alpha_1_list), size=n_experiments)
alpha_2_experiment = np.random.randint(low=0, high=len(alpha_2_list), size=n_experiments)
lambda_1_experiment = np.random.randint(low=0, high=len(lambda_1_list), size=n_experiments)
lambda_2_experiment = np.random.randint(low=0, high=len(lambda_2_list), size=n_experiments)

for frac in data_removal_fracs:
    print(f'processing frac = {frac}')
    for i in range(n_experiments):
        torch.cuda.empty_cache()

        alpha_1 = alpha_1_list[alpha_1_experiment[i]]
        alpha_2 = alpha_2_list[alpha_2_experiment[i]]
        lambda_1 = lambda_1_list[lambda_1_experiment[i]]
        lambda_2 = lambda_2_list[lambda_2_experiment[i]]

        parameters = {'alpha_1': alpha_1,
                      'alpha_2': alpha_2,
                      'lambda_1': lambda_1,
                      'lambda_2': lambda_2}

        # print(parameters)
        current_result = iterative_imputer_experiment(data_dict=patient_data[frac],
                                                      data_dict_ground_truth=patient_data_groundtruth,
                                                      data_columns=patient_data_columns,
                                                      estimator_type='BayesianRidge',
                                                      estimator_parameters=parameters,
                                                      sample_posterior=False,
                                                      frac=frac,
                                                      seed=seed)

        new_results.append(current_result)

        # print(new_results)
        # print(current_result['parameters'])

results = add2results(results, new_results)
results.to_csv(path.join('Results', 'imputation_iterative_BayesianRidge.csv'))
