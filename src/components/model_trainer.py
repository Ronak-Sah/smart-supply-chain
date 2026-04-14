from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, precision_score, recall_score
from src.entity.config_entity import ModelTrainerConfig
from src.entity.artifact_entity import DataTransformationArtifact,ModelTrainerArtifact
from src.logger import logging
from src.exception import CustomException
from src.configuration import ConfigurationManager
import os,sys,dagshub
import xgboost as xgb
from sklearn.metrics import r2_score,root_mean_squared_error,mean_absolute_error
import pandas as pd
import mlflow
import joblib,json
from pathlib import Path
import numpy as np
from src.constants import *




class ModelTrainer:
    def __init__(self,config:ModelTrainerConfig):
        """
        Input: 
        1. ModelTrainerConfig (Params like learning_rate, n_estimators)
        2. DataTransformationArtifact (Contains the paths to scaled_train.csv and scaled_test.csv)
        """
        try:
            self.config=config
            
        except Exception as e:
            raise CustomException(e,sys)
        

    def get_model_metrics(self,actual, predicted):
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        mae = mean_absolute_error(actual, predicted)
        r2 = r2_score(actual, predicted)
        
        return {
            "rmse": rmse,
            "mae": mae,
            "r2_score": r2
        }
    def initiate_model_trainer(self)->ModelTrainerArtifact:
        try:
            # mlflow.set_tracking_uri("sqlite:///mlflow.db")
            logging.info("Starting Model Training")
            train_df=pd.read_csv(self.config.transformed_train_path)
            test_df=pd.read_csv(self.config.transformed_test_path)

            X_train=train_df.iloc[:,:-1]
            y_train=train_df.iloc[:,-1]
            X_test=test_df.iloc[:,:-1]
            y_test=test_df.iloc[:,-1]

            logging.info(f"Checking for NaNs in Target: {y_train.isnull().sum()}")
            logging.info(f"Checking for Inf in Target: {np.isinf(y_train).sum()}")
            logging.info(f"Target Max Value: {y_train.max()}, Min Value: {y_train.min()}")

            models = {
                "random_forest": RandomForestRegressor(),
                "decision_tree": DecisionTreeRegressor(),
                "xg_boost": xgb.XGBRegressor(),
                "svm": SVR()
            }

            params = self.config.model

            best_model_score = -1
            best_model_name = ""
            best_params=None
            for model_name, model in models.items():
                para=params[model_name] 

                gs = GridSearchCV(model, para, cv=3)
                gs.fit(X_train,y_train)

                model.set_params(**gs.best_params_)
                model.fit(X_train,y_train)

                y_pred = model.predict(X_test)
                metrics = self.get_model_metrics(y_test, y_pred)

                if metrics['r2_score'] > best_model_score:
                    best_model_score = metrics['r2_score']
                    best_model_name=model_name
                    best_params=model.get_params()

            logging.info(f"best model saved is {best_model_name} with score {best_model_score}")
            logging.info(f"best hyperparameters are {best_params}")
        except Exception as e:
            raise CustomException(e,sys)


if __name__ == "__main__":
    try:
        logging.info("Stage: Model Training started")
        config = ConfigurationManager()
        model_training_config = config.get_model_trainer()
        model_training=ModelTrainer(model_training_config)
        model_training.initiate_model_trainer()
        
        # os.environ['MLFLOW_TRACKING_USERNAME']=MLFLOW_TRACKING_USERNAME
        # os.environ['MLFLOW_TRACKING_PASSWORD']=MLFLOW_TRACKING_PASSWORD
        # mlflow.set_tracking_uri(DAGSHUB_URI)
        # # dagshub.init(repo_owner=REPO_OWNER, repo_name=REPO_NAME, mlflow=True)

        # mlflow_path=Path("artifacts/runs")

        # with open(os.path.join(mlflow_path,"parent_run_id.txt"),"r") as f:
        #     parent_id=f.read().strip()
        # mlflow.set_experiment("House_Price_Prediction")
        # with mlflow.start_run(run_id=parent_id):
        #     with mlflow.start_run(run_name="Model_Training_Step", nested=True) as child:
        #         model_training=ModelTrainer(model_training_config)
        #         model_training.initiate_model_trainer()
        logging.info("Stage: Model Training completed ")
    except Exception as e:
        # logging.exception(e)
        raise CustomException(e,sys)  