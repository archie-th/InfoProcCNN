import os
import re
os.environ['PATH'] = r'C:\Xilinx\Vitis_HLS\2020.2\bin;' + os.environ['PATH']

import hls4ml
import keras

model = keras.models.load_model('attack_cnn_model.keras')

config = hls4ml.utils.config_from_keras_model(
    model,
    granularity='name',
    default_precision='ap_fixed<16,6>'
)

# Convert Keras model to HLS project
hls_model = hls4ml.converters.convert_from_keras_model(
    model,
    hls_config=config,
    output_dir='cnn_hls_project',
    part='xc7z020clg400-1'   # change to your FPGA part
)

# Build project and generate RTL
hls_model.build(csim=False, synth=True, cosim=False, export=True)