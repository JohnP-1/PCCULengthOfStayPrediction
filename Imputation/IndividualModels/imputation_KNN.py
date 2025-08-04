import pandas as pd
import random
import os.path as path
from DataLoader import *
from Imputation import prepare_data, knn_imputer_experiment, add2results
from sklearn.metrics import mean_squared_error

seed = 10

random.seed(seed)
np.random.seed(seed)

data_path_physiology = ''
data_path_demographics = ''

data_removal_fracs = [0.05, 0.1, 0.2, 0.4]
n_neighbors_max = 100
step = 2
weights = ['uniform', 'distance']

patient_data, patient_data_groundtruth, patient_data_columns = prepare_data(data_path_physiology,
                                                                            data_path_demographics,
                                                                            data_removal_fracs=data_removal_fracs,
                                                                            cut_off_frac=0.5,
                                                                            seed=10)

results = pd.DataFrame()
new_results = []

for frac in data_removal_fracs:
    print(f'processing frac = {frac}')
    for n_neighbors in range(1, n_neighbors_max+1, step):
        for weight in weights:
            new_results.append(knn_imputer_experiment(data_dict=patient_data[frac],
                                                      data_dict_ground_truth=patient_data_groundtruth,
                                                      data_columns=patient_data_columns,
                                                      n_neighbors=n_neighbors,
                                                      weights=weight,
                                                      frac=frac))

results = add2results(results, new_results)
results.to_csv(path.join('Results', 'imputation_KNN.csv'))
