import sys
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from keras import Input
from keras.models import Model
from keras.layers import Dense
import PIL

def system_check():
    print("Python       :", sys.version)
    print("NumPy        :", np.__version__)
    print("TensorFlow   :", tf.__version__)
    print("Matplotlib   :", plt.matplotlib.__version__)
    print("Pillow       :", PIL.__version__)
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print("Detected GPUs:", gpus)
        print("GPU count:", len(gpus))
    else:
        raise RuntimeError("TensorFlow could not detect a GPU.")
    print(tf.sysconfig.get_build_info())

if __name__ == '__main__':
    system_check()