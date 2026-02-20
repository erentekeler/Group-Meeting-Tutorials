import pandas as pd
import os
import h5py
import numpy as np
import torch 

"""Note that everything parsed from julia here are actually uses julia index structure, starts from 1, TODO I can maybe convert the data to Python convention."""

class ParseParameters:
    def __init__(self, static_params_name: str, ts_params_name: str, dtype = np.float32):
        # Generating the paths for the data files, the file names will be fixed here
        self.__network_params_path = os.path.join(f'test_cases', static_params_name) 
        self.__ts_params_path = os.path.join(f'test_cases', ts_params_name)
        self.dtype = dtype

        # Initalizing everything as class attributes with None inital values
        self.N_d2inj = self.pf_max_base = self.ptdf = self.E = None
        self.device_types = None # initializing the variable keeping the device types
        self.P_lims_df = None
   

        self._load_all() # When the object is initialized, all matrices and dfs will be assigned 


    def loadNetworkParams(self):
        '''Julia stores matrices as column major order, don't need to be transposed here to get the same data.'''
        with h5py.File(self.__network_params_path, 'r') as file:
            self.N_d2inj = np.array(file["N_d2inj"], dtype=self.dtype).T
            self.pf_max_base = np.array(file["pf_max_base"], dtype=self.dtype).T
            self.ptdf = np.array(file["ptdf"], dtype=self.dtype).T
            self.E = np.array(file["E"], dtype=self.dtype).T

            
    def loadDeviceTypes(self):
        '''This function loads the device types of all devices.'''
        with h5py.File(self.__network_params_path, 'r') as file:
            self.device_types = np.array([s.decode() for s in file["device_type"]])
            self.n_dev = len(self.device_types)
            return self.device_types
        

    def loadTsParams(self):
        '''This function loads the data for all time indices.'''
        with h5py.File(self.__ts_params_path, "r") as file:
            # Read duration data
            time_index = file["duration/time_index"]

            # Read power limits
            P_time_index = file["P_lims/time_index"]
            P_dev = file["P_lims/dev"]
            P_lb = file["P_lims/p_lb"]
            P_ub = file["P_lims/p_ub"]
            self.P_lims_df = pd.DataFrame({"time_index": P_time_index, "dev": P_dev, "p_lb": P_lb, "p_ub": P_ub}, dtype=self.dtype)

            return self.P_lims_df.sort_values(by="dev")


    def _load_all(self):
        self.loadNetworkParams()
        self.loadTsParams()
        self.loadDeviceTypes()


    # Get methods without time index parameter
    def getNetworkParams(self, from_julia=True):
        '''Julia stores matrices as column major order, don't need to be transposed here to get the same data. \n
        N_d2inj, E, pf_max_base, ptdf are returned, respectively'''

        return self.N_d2inj, self.E, self.pf_max_base, self.ptdf
        
        

    def getDeviceTypes(self):
        '''This function returns the device types of all devices.'''

        return self.device_types
        

    def getTsParams(self):
        '''This function returns the data for all time indices. \n
            P_lims_df is returned'''
 
        return self.P_lims_df


    # Get methods with time index parameter
    def getPlimsbyTimeIndex(self, time_index): 
        '''Returns duration, P_lims.'''

        return self.P_lims_df.loc[self.P_lims_df["time_index"]==time_index]



    
if __name__=="__main__":
    file_name = "C3E1N00003D3_scenario_113"
    parser = ParseParameters(static_params_name=f'{file_name}_network_params.h5',
                                      ts_params_name=f'{file_name}_ts_params.h5',
                                      dtype = np.float32)

    # Getting the network parameters
    time_index = 1 # intended time index
    N_d2inj, E, pf_max_base, ptdf = parser.getNetworkParams()
    P_lims = parser.getPlimsbyTimeIndex(time_index=time_index)
    device_types = parser.getDeviceTypes()
    print('Done')


