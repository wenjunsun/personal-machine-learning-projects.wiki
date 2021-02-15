The below code can be directly used to train and interpret machine learning models through AutoML, using H2O, on classification problems.
```python
!pip install h2o
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import train_test_split
import seaborn as sns
from sklearn.metrics import auc, roc_curve, classification_report

import h2o
from h2o.automl import H2OAutoML
from h2o.frame import H2OFrame
from h2o.estimators.random_forest import H2ORandomForestEstimator
from h2o.grid.grid_search import H2OGridSearch

h2o.init()
h2o.remove_all()
```
```python
# data = a dataframe
# categorical_columns = ['gender_male', ...]
# features = columns used to predict target
# 
# prints out the classification report for the best AutoML model, and
# ROC curve for training and test set. 
# Also prints out interpretability results like variable importances + SHAP values plot
#
# returns the best ML model.
def autoMLOnDataset(data, categorical_columns, features, target):
  def classificationReport(model, training_set, testing_set, target):
    def plotROCCurve(train_fpr, train_tpr, train_auc, test_fpr, test_tpr, test_auc):
      fig, ax = plt.subplots(figsize=(8, 6))
      ax.plot(train_fpr, train_tpr, label='Train AUC: ' + str(train_auc))
      ax.plot(test_fpr, test_tpr, label='Test AUC: ' + str(test_auc))
      ax.set_xlabel('False Positive Rate', fontsize=12)
      ax.set_ylabel('True Positive Rate', fontsize=12)
      ax.legend(fontsize=12)
      plt.show()

    train_true = train.as_data_frame()[target].values
    test_true = test.as_data_frame()[target].values
    train_pred = model.predict(train).as_data_frame()['p1'].values
    test_pred = model.predict(test).as_data_frame()['p1'].values

    train_fpr, train_tpr, _ = roc_curve(train_true, train_pred)
    test_fpr, test_tpr, _ = roc_curve(test_true, test_pred)
    train_auc = np.round(auc(train_fpr, train_tpr), 3)
    test_auc = np.round(auc(test_fpr, test_tpr), 3)
    print(classification_report(y_true=test_true, y_pred=(test_pred > 0.5).astype(int)))
    plotROCCurve(train_fpr, train_tpr, train_auc, test_fpr, test_tpr, test_auc)

  h2o_df = h2o.H2OFrame(data)
  h2o_df[categorical_columns] = h2o_df[categorical_columns].asfactor()
  strat_split = h2o_df[target].stratified_split(test_frac=0.25, seed=42)
  train = h2o_df[strat_split == 'train']
  test = h2o_df[strat_split == 'test']

  # Run AutoML for 20 base models (limited to 1 hour max runtime by default)
  aml = H2OAutoML(max_models=20, seed=1) # can specify metric to optimize over stopping_metric='AUC', sort_metric='AUC'. default is AUC for classification, MSE for regression
  aml.train(x=features, y=target, training_frame=train)

  # View the AutoML Leaderboard
  lb = aml.leaderboard
  lb.head(rows=lb.nrows)  # Print all rows instead of default (10 rows)

  bestModel = aml.leader

  classificationReport(bestModel, train, test, target)
  h2o.explain(bestModel, test)

  return bestModel
```