use crate::k2_horizon::K2HorizonConfig;

pub struct K2HorizonLoader;

inference_nn::decoder_loader!(K2HorizonLoader, K2HorizonConfig);
