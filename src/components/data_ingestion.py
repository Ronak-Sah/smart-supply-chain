import os,sys
import urllib.request as request
from src.logger import logging
from src.utils.common import get_size,create_directories
from src.entity.config_entity import DataIngestionConfig
from src.entity.artifact_entity import DataIngestionArtifact
from src.configuration import ConfigurationManager
from src.exception import CustomException
import zipfile,mlflow
from pathlib import Path
import numpy as np
import pandas as pd

class DataIngestion:
    def __init__(self,config: DataIngestionConfig):
        self.config= config
        self.local_data_file=os.path.join("artifacts","data_ingestion","data.zip")
        self.unzip_path = os.path.join("artifacts","data_ingestion","data")


    def download(self):
        if not os.path.exists(self.local_data_file):
            filename,headers=request.urlretrieve(
                url= self.config.source_url,
                filename=self.local_data_file
            )
            logging.info(f"{filename} download! with following info: \n{headers}")
        else :
            logging.info(f"File already exists of size: {get_size(Path(self.local_data_file))}")

    
    def extract_zip_file(self):
        """
        zip_file_path: str
        Extracts the zip file into the data directory
        Function returns None
        """
        
        os.makedirs(self.unzip_path, exist_ok=True)
        with zipfile.ZipFile(self.local_data_file, 'r') as zip_ref:
            zip_ref.extractall(self.unzip_path)

    def load_data(self):
        try:
            
            # with mlflow.start_run(nested=True,run_name="Data_Ingestion_Step"):

            logging.info("Exporting data from to Dataframe")
            self.download()
            self.extract_zip_file()
            df_feat=pd.read_csv(os.path.join(self.unzip_path,"delhi_traffic_features.csv"))
            df_target=pd.read_csv(os.path.join(self.unzip_path,"delhi_traffic_target.csv"))

            df_target=df_target.drop(columns=['Trip_ID'])

            df = pd.concat([df_feat, df_target], axis=1)

            if df.empty:
                logging.warning("Fetched DataFrame is empty.")
                return None
                
            shuffled_indices=np.random.permutation(len(df))

            create_directories([self.config.train_data_path,self.config.test_data_path])

            test_size=int(len(df)*self.config.test_set_size)

            # mlflow.log_param("train_split_ratio",self.config.train_set_size)
            # mlflow.log_param("test_split_ratio",self.config.test_set_size)

            test_indices=shuffled_indices[:test_size]
            train_indices=shuffled_indices[test_size:]

            train_data=df.iloc[train_indices]
            test_data=df.iloc[test_indices]

            train_file = os.path.join(self.config.train_data_path, "train.csv")
            test_file = os.path.join(self.config.test_data_path, "test.csv")

            train_data.to_csv(train_file,index=False)
            test_data.to_csv(test_file,index=False)

            # mlflow.log_artifact(train_file, artifact_path="ingested_train_data")
            # mlflow.log_artifact(test_file,artifact_path="ingested_test_path")

            logging.info(f"Training data saved at folder - {self.config.train_data_path}")
            logging.info(f"Testing data saved at folder - {self.config.test_data_path}")
        

            return DataIngestionArtifact(
                train_data_path=train_file,
                test_data_path=test_file,
            )
        except Exception as e:
            logging.error("Failed to execute load_data")
            raise CustomException(e,sys)
        

# logging.info("Stage: Data Ingestion started")
# config_manager = ConfigurationManager()
# data_ingestion_config = config_manager.get_data_ingestion()
# data_ingestion = DataIngestion(data_ingestion_config)
# data_ingestion.load_data()

if __name__ == "__main__":
    try:

        logging.info("Stage: Data Ingestion started")
        config_manager = ConfigurationManager()
        data_ingestion_config = config_manager.get_data_ingestion()
        data_ingestion = DataIngestion(data_ingestion_config)
        data_ingestion.load_data()
        # os.environ['MLFLOW_TRACKING_USERNAME']=MLFLOW_TRACKING_USERNAME
        # os.environ['MLFLOW_TRACKING_PASSWORD']=MLFLOW_TRACKING_PASSWORD
        # mlflow.set_tracking_uri(DAGSHUB_URI)

        # mlflow.set_experiment("House_Price_Prediction")


        # with mlflow.start_run(run_name="Full_Pipeline_Parent") as parent_run:
        #     with mlflow.start_run(run_name="Data_Ingestion_Step", nested=True):
        #         mlflow_path=Path("artifacts/runs")
        #         run_id = parent_run.info.run_id

        #         os.makedirs(mlflow_path,exist_ok=True)
        #         with open(os.path.join(mlflow_path,"parent_run_id.txt"),"w") as f:
        #             f.write(run_id)

        #         data_ingestion = DataIngestion(data_ingestion_config)
        #         data_ingestion.load_data()
        logging.info("Stage: Data Ingestion completed")
    except Exception as e:
        logging.exception(e)
        raise CustomException(e,sys)