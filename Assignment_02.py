import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

(x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = np.reshape(x_train, (-1, 28, 28, 1))
x_test = np.reshape(x_test, (-1, 28, 28, 1))

latent_dim = 2

encoder_inputs = tf.keras.Input(shape=(28,28,1))

x = layers.Flatten()(encoder_inputs)
x = layers.Dense(256, activation="relu")(x)

z_mean = layers.Dense(latent_dim)(x)
z_log_var = layers.Dense(latent_dim)(x)

def sampling(args):
    z_mean, z_log_var = args
    epsilon = tf.random.normal(shape=(tf.shape(z_mean)[0], latent_dim))
    return z_mean + tf.exp(0.5 * z_log_var) * epsilon

z = layers.Lambda(sampling)([z_mean, z_log_var])

encoder = tf.keras.Model(encoder_inputs, [z_mean, z_log_var, z])

latent_inputs = tf.keras.Input(shape=(latent_dim,))

x = layers.Dense(256, activation="relu")(latent_inputs)
x = layers.Dense(28 * 28, activation="sigmoid")(x)

decoder_outputs = layers.Reshape((28,28,1))(x)

decoder = tf.keras.Model(latent_inputs, decoder_outputs)

outputs = decoder(encoder(encoder_inputs)[2])

vae = tf.keras.Model(encoder_inputs, outputs)

reconstruction_loss = tf.reduce_mean(
    tf.keras.losses.binary_crossentropy(
        tf.keras.backend.flatten(encoder_inputs),
        tf.keras.backend.flatten(outputs)
    )
)

kl_loss = -0.5 * tf.reduce_mean(
    1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
)

vae_loss = reconstruction_loss + kl_loss

vae.add_loss(vae_loss)

vae.compile(optimizer="adam")

vae.fit(x_train, epochs=10, batch_size=128)

decoded_images = vae.predict(x_test[:10])

for i in range(10):
    plt.imshow(decoded_images[i].reshape(28,28), cmap="gray")
    plt.show()