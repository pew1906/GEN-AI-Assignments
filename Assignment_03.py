import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Reshape, Flatten, Conv2DTranspose, Conv2D, LeakyReLU, Dropout
from tensorflow.keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt

(X_train, _), (_, _) = mnist.load_data()

X_train = X_train / 127.5 - 1
X_train = np.expand_dims(X_train, axis=-1)

generator = Sequential([
    Dense(7*7*256, input_dim=100),
    LeakyReLU(0.2),
    Reshape((7,7,256)),
    Conv2DTranspose(128, 4, strides=2, padding='same'),
    LeakyReLU(0.2),
    Conv2DTranspose(64, 4, strides=2, padding='same'),
    LeakyReLU(0.2),
    Conv2D(1, 7, activation='tanh', padding='same')
])

discriminator = Sequential([
    Conv2D(64, 3, strides=2, padding='same', input_shape=(28,28,1)),
    LeakyReLU(0.2),
    Dropout(0.4),
    Conv2D(128, 3, strides=2, padding='same'),
    LeakyReLU(0.2),
    Dropout(0.4),
    Flatten(),
    Dense(1, activation='sigmoid')
])

discriminator.compile(optimizer='adam', loss='binary_crossentropy')

discriminator.trainable = False

gan = Sequential([generator, discriminator])

gan.compile(optimizer='adam', loss='binary_crossentropy')

epochs = 5000
batch_size = 128

for epoch in range(epochs):

    idx = np.random.randint(0, X_train.shape[0], batch_size)

    real_images = X_train[idx]

    noise = np.random.normal(0,1,(batch_size,100))

    fake_images = generator.predict(noise, verbose=0)

    real_labels = np.ones((batch_size,1))
    fake_labels = np.zeros((batch_size,1))

    discriminator.trainable = True

    discriminator.train_on_batch(real_images, real_labels)
    discriminator.train_on_batch(fake_images, fake_labels)

    noise = np.random.normal(0,1,(batch_size,100))

    discriminator.trainable = False

    gan.train_on_batch(noise, real_labels)

    if epoch % 1000 == 0:

        sample_noise = np.random.normal(0,1,(1,100))

        generated_image = generator.predict(sample_noise, verbose=0)

        plt.imshow(generated_image[0,:,:,0], cmap='gray')

        plt.title(f'Epoch {epoch}')

        plt.show()