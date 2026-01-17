import tensorflow as tf
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Input, Concatenate
from tensorflow.keras.models import Model

def build_model(tabular_shape):
    image_input = Input(shape=(128,128,3))
    x = Conv2D(32, 3, activation='relu')(image_input)
    x = MaxPooling2D()(x)
    x = Conv2D(64, 3, activation='relu')(x)
    x = MaxPooling2D()(x)
    x = Flatten()(x)

    tabular_input = Input(shape=(tabular_shape,))
    y = Dense(16, activation='relu')(tabular_input)

    combined = Concatenate()([x, y])
    z = Dense(64, activation='relu')(combined)
    output = Dense(1)(z)

    model = Model(inputs=[image_input, tabular_input], outputs=output)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
