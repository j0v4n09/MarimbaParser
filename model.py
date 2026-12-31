import tensorflow as tf
from tensorflow import keras

N_BINS = 56
N_FRAMES = 15
N_CLASSES = 56

def build_model():
    inputs = keras.Input(shape=(N_BINS, N_FRAMES, 1))
    

    # Harmonic Layer

    h = keras.layers.Conv2D(
        32, kernel_size=(12, 1),
        padding='same', activation='relu',
        name = 'harmonic_conv1'
    )(inputs)

    h = keras.layers.BatchNormalization(name='harmonic_bn1')(h)

    h = keras.layers.Conv2D(
        64, kernel_size=(12, 1),
        padding='same', activation='relu',
        name = 'harmonic_conv2'
    )(h)

    h = keras.layers.BatchNormalization(name='harmonic_bn2')(h)


    h = keras.layers.MaxPooling2D(pool_size=(2, 3), name='harmonic_pool')(h)


    # temporal Layer

    t = keras.layers.Conv2D(
        32, kernel_size=(1, 9),
        padding='same', activation='relu',
        name = 'temporal_conv1'
    )(inputs)

    t = keras.layers.BatchNormalization(name='temporal_bn1')(t)

    t = keras.layers.Conv2D(
        64, kernel_size=(1, 9),
        padding='same', activation='relu',
        name = 'temporal_conv2'
    )(t)

    t = keras.layers.BatchNormalization(name='temporal_bn2')(t)

    t = keras.layers.MaxPooling2D(pool_size=(2, 3), name='temporal_pool')(t)


    merged = keras.layers.Concatenate(axis=-1, name='merged')([h, t])

    x = keras.layers.Conv2D(
        128, kernel_size=(3, 3),
        padding='same', activation='relu',
        name = 'joint_conv'
    )(merged)

    x= keras.layers.BatchNormalization(name='joint_bn')(x)

    freq_dim = x.shape[1]
    chan_dim = x.shape[3]

    x = keras.layers.Reshape((-1, freq_dim * chan_dim), name = 'reshape_for_gru')(x)
    x = keras.layers.GRU(128, return_sequences = False, name = 'gru')(x)

    x= keras.layers.Dense(256, activation='relu', name='dense1')(x)
    x = keras.layers.Dropout(0.3, name='dropout')(x)

    outputs = keras.layers.Dense(N_CLASSES, activation='sigmoid', name='output')(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name='marimba_modelv2')
    return model


    
    


