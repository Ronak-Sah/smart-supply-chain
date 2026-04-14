import pandas as pd
from src.entity.config_entity import DataTransformationConfig
from src.entity.artifact_entity import DataTransformationArtifact
from sklearn.preprocessing import StandardScaler,MinMaxScaler,MaxAbsScaler,Normalizer
import os,sys
import joblib,json
from src.configuration import ConfigurationManager
from src.exception import CustomException
from src.logger import logging
from pathlib import Path
import mlflow,dagshub
from src.constants import *
class DataTransformation:
    def  __init__(self,config:DataTransformationConfig):
        try:
            self.config=config
            all_scaler_types={"StandardScaler":StandardScaler(),
                "MinMaxScaler":MinMaxScaler(),
                "MaxAbsScaler":MaxAbsScaler(),
                "Normalizer":Normalizer()
            }
            
            self.scaler=all_scaler_types.get(self.config.scaler)
            if self.scaler is None:
                logging.info(f"Scaler {self.config.scaler} not found in supported scalers")
        except Exception as e:
            raise CustomException(e,sys)
    


    def initiate_data_transformation(self):
        try:
            logging.info("Starting data transformation")
            train_df=pd.read_csv(self.config.train_data_path)
            test_df=pd.read_csv(self.config.test_data_path)

            train_file_path = os.path.join(self.config.root_dir,"train.csv")
            test_file_path = os.path.join(self.config.root_dir, "test.csv")
            scaler_file_path = os.path.join(self.config.root_dir,"scaler.pkl")

            train_df.dropna(subset=[train_df.columns[-1]], inplace=True)
            test_df.dropna(subset=[test_df.columns[-1]], inplace=True)

            target_column= train_df.columns[-1]
            
            def transform_df(df, fit=False):


                # day time encodeing
                mapping = {'Morning Peak':1, 'Evening Peak':2, 'Afternoon':3, 'Night':4}
                df['time_of_day'] = df['time_of_day'].map(mapping)

                # week day encoding
                mapping_day_of_week = {'Weekday':1, 'Weekend':2}
                df['day_of_week'] = df['day_of_week'].map(mapping_day_of_week)
                
                # weather encoding
                mapping_weather = {'Clear':1, 'Rain':2, 'Heatwave':3, 'Fog':4}
                df['weather_condition'] = df['weather_condition'].map(mapping_weather)

                # road encoding
                mapping_road = {'Highway':1, 'Inner Road':2, 'Main Road':3}
                df['road_type'] = df['road_type'].map(mapping_road)

                #  traffic encodeing
                mapping_traffic = {'Low':1,'Medium':2, 'High':3, 'Very High':4}
                df['traffic_density_level'] = df['traffic_density_level'].map(mapping_traffic)

                X=df.drop(columns=[target_column,'Trip_ID','start_area','end_area'])
                y=df[[target_column]]
                    
                if fit:
                    X_scaled=self.scaler.fit_transform(X)
                else:
                    X_scaled =self.scaler.transform(X)
                    
                    
                transformed_df = pd.DataFrame(X_scaled, columns=X.columns)
                transformed_df[target_column] = y.values
                return transformed_df

            logging.info(f"Applying {self.config.scaler} transformation")

            mlflow.log_param("scaler_type",self.config.scaler)
            train_transformed = transform_df(train_df, fit=True)
            test_transformed = transform_df(test_df)

            train_transformed.to_csv(train_file_path,index=False)
            test_transformed.to_csv(test_file_path,index=False)
            joblib.dump(self.scaler,scaler_file_path)

            # scaler_model_info_mlflow=mlflow.sklearn.log_model(self.scaler,name="scaler_model")

            # experiment_info_path=os.path.join(self.config.root_dir,"experiment.json")
            # experiment_info={
            #     "model_uri":scaler_model_info_mlflow.model_uri
            # }
            # with open(experiment_info_path,"w") as f:
            #     json.dump(experiment_info,f,indent=4)
            return DataTransformationArtifact(
                transformed_train_path=train_file_path,
                transformed_test_path=test_file_path,
                scaler_file_path=scaler_file_path,
                # experiment_info_path=experiment_info_path
            )
        except Exception as e:
            raise CustomException(e,sys)     


if __name__ == "__main__":
    try:
        logging.info("Stage: Data Transformation started")
        config = ConfigurationManager()
        data_tranformation_config = config.get_data_transformation()
        data_tranformation= DataTransformation(data_tranformation_config)
        data_tranformation.initiate_data_transformation()

        # os.environ['MLFLOW_TRACKING_USERNAME']=MLFLOW_TRACKING_USERNAME
        # os.environ['MLFLOW_TRACKING_PASSWORD']=MLFLOW_TRACKING_PASSWORD
        # mlflow.set_tracking_uri(DAGSHUB_URI)
        # # dagshub.init(repo_owner=REPO_OWNER, repo_name=REPO_NAME, mlflow=True)

        # # mlflow.set_tracking_uri("sqlite:///mlflow.db")
        # mlflow_path=Path("artifacts/runs")
        # with open(os.path.join(mlflow_path,"parent_run_id.txt"),"r") as f:
        #     parent_id =f.read().strip()

        # mlflow.set_experiment("House_Price_Prediction")
        # with mlflow.start_run(run_id=parent_id):
        #     with mlflow.start_run(run_name="Data_Transformation_Step", nested=True):

        #         data_tranformation= DataTransformation(data_tranformation_config)
        #         data_tranformation.initiate_data_transformation()

        logging.info("Stage: Data Transformation completed ")
    except Exception as e:
        logging.exception(e)
        raise CustomException(e,sys)