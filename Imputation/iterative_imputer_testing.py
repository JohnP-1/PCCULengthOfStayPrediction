import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from Imputation import remove_data
from IterativeImputer import IterativeImputerClass
from sklearn.linear_model import BayesianRidge
from skorch.probabilistic import ExactGPRegressor, GPRegressor
import torch
from GaussianProcessRegressorGPU import RbfModule, VariationalModule
from sklearn.metrics import mean_absolute_error
import gpytorch

seed = 10

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Create some artificial data to test on
x_1 = np.linspace(0, 10, 1000) + np.random.normal(0, 1, 1000)
x_2 = x_1 * 3 + np.random.normal(0, 1, x_1.shape)
x_3 = x_2 * -1 + np.random.normal(0, 1.5, x_1.shape)

X = np.hstack((x_1.reshape(-1, 1), x_2.reshape(-1, 1), x_3.reshape(-1, 1)))

data = pd.DataFrame(X)

data_initial = data.copy()

data = remove_data(data, target_columns=data.columns, frac=0.25, jitter=True)


gpr = GPRegressor(
    VariationalModule,
    optimizer=torch.optim.Adam,
    lr=0.001,
    batch_size=100,
    device=torch.device("cuda"),
    criterion=gpytorch.mlls.VariationalELBO,
    criterion__num_data=int(data.shape[0]),
    verbose=0
)

IterativeImputer = IterativeImputerClass(estimator=gpr,
                                         imputation_order='descending',
                                         max_iter=100,
                                         inducing_points=True,
                                         tol=1e-3)

# data_fitted = IterativeImputer.fit(data)
# data_transformed = IterativeImputer.transform(data)

# data_fitted = IterativeImputer.fit(data)
data_transformed = IterativeImputer.fit_transform(data)

column = 2

plt.plot(data[column], '--s')
plt.plot(data_initial[column], 'x')
# plt.plot(data_fitted[0], 'o')
plt.plot(data_transformed[column], 'o')
plt.show()
