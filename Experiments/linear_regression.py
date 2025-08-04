import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.svm import SVR
import DataLoader as DL

data_path_demographics = ''
data_path_pysiology = ''
data_path_processed = ''

data = pd.read_csv(os.path.join(data_path_processed, 'full_panel_mean.csv'))
demographic_data = DL.load_demographic_data(filepath=data_path_demographics,
                                            filename='Demographic.xlsx').reset_index(drop=True)

patient_ids = data['NUMBER'].unique()

print(list(data.columns))

X_cols = ['RR_center', 'HRT_center', 'BPs_center', 'BPd_center', 'BPm_center', 'ICPm_center',
          'SaO2_center', 'T1_center', 'T2_center', 'ETCO2_center', 'CPP_center', 'RR_spread',
          'HRT_spread', 'BPs_spread', 'BPd_spread', 'BPm_spread', 'ICPm_spread', 'SaO2_spread',
          'T1_spread', 'T2_spread', 'ETCO2_spread', 'CPP_spread', 'RR_range', 'HRT_range',
          'BPs_range', 'BPd_range', 'BPm_range', 'ICPm_range', 'SaO2_range', 'T1_range', 'T2_range',
          'ETCO2_range', 'CPP_range',
          'AGEYR', 'SEX_Female', 'SEX_Male', 'EYE_1.0', 'EYE_2.0', 'EYE_3.0', 'EYE_4.0',
          'VERBAL_1.0', 'VERBAL_2.0', 'VERBAL_3.0', 'VERBAL_4.0', 'VERBAL_5.0', 'VERBAL_6.0', 'MOTOR_1.0',
          'MOTOR_2.0', 'MOTOR_3.0', 'MOTOR_4.0', 'MOTOR_5.0', 'MOTOR_6.0', 'GCS_3.0', 'GCS_4.0', 'GCS_5.0',
          'GCS_6.0', 'GCS_7.0', 'GCS_8.0', 'GCS_9.0', 'GCS_10.0', 'GCS_11.0', 'GCS_12.0', 'GCS_13.0', 'GCS_14.0',
          'GCS_15.0', 'PUPIL_REACT_Both equal and reacting', 'PUPIL_REACT_Neither reacting',
          'PUPIL_REACT_One reacting', 'PUPIL_REACT_Unequal and reacting', 'PUPIL_REACT_both equal and reacting',
          'PUPIL_REACT_local factors affecting assessment', 'AGECAT_0-4 years', 'AGECAT_5-12 years', 'AGECAT_>=14 years']

Y_cols = ['TUD']

reg = SVR(C=100000).fit(data[X_cols], data[Y_cols])
preds = reg.predict(data[X_cols])


sns.scatterplot(x=data[Y_cols].values.flatten(), y=preds.flatten())
sns.lineplot(x=[0, 800], y=[0, 800])
plt.grid()
plt.xlabel('Actual')
plt.ylabel('Predictions')
plt.show()

