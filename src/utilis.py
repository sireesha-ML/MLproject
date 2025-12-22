import os
import pickle
import numpy as np
import pandas as pd
import sys
from src.exception import customException
import dill
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV


def save_object(file_path,obj):
    try:
        dir_path=os.path.dirname(file_path)
        os.makedirs(dir_path,exist_ok=True)
        with open(file_path,"wb") as file_obj:
            pickle.dump(obj,file_obj)
    except Exception as e:
        raise customException(e,sys)
    

def evaluate_model(x_train, y_train, x_test, y_test, models, param):
    try:
        report = {}

        for model_name, model in models.items():
            gs=GridSearchCV(model,param[model_name],cv=3)
            gs.fit(x_train,y_train)
            model.set_params(**gs.best_params_)
            model.fit(x_train,y_train)
          #  model.fit(x_train, y_train)

            y_test_pred = model.predict(x_test)
            report[model_name] = r2_score(y_test, y_test_pred)


        return report

    except  Exception as e:
        raise customException(e,sys)
    
def load_object(file_path):
        try:
            with open(file_path,'rb') as file_obj:
                return dill.load(file_obj)
        except Exception as e:
            raise customException(e,sys)

   