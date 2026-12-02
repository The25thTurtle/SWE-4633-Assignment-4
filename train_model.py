
import tensorflow as tf

# Dataset paths
train_dir = r"C:\Users\aaron\SWE-4633-Assignment-4\dataset\catsvsdogs\train"
test_dir = r"C:\Users\aaron\SWE-4633-Assignment-4\dataset\catsvsdogs\test"

# Image settings
image_size = (256, 256)
batch_size = 32

# Load training images
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=image_size,
    batch_size=batch_size,
    label_mode="binary"
)

# Load testing images
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=image_size,
    batch_size=batch_size,
    label_mode="binary"
)

# Check the class names
print("Classes:", train_ds.class_names)

# Check the shape of one batch
for images, labels in train_ds.take(1):
    print("Image shape:", images.shape)
    print("Label shape:", labels.shape)

# Normalize pixel values from 0-255 to 0-1
train_ds = train_ds.map(
    lambda images, labels: (images / 255.0, labels)
)

test_ds = test_ds.map(
    lambda images, labels: (images / 255.0, labels)
)

# Improve data loading performance
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

# Build the CNN
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(256, 256, 3)),

    # First convolution block
    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second convolution block
    tf.keras.layers.Conv2D(
            64, (3, 3), activation="relu"
        ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Third convolution block
    tf.keras.layers.Conv2D(
            128, (3, 3), activation="relu"
        ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Convert feature maps into a single vector
    tf.keras.layers.GlobalAveragePooling2D(),

    # Classification layers
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),

    # Output: probability of dog
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Configure the model for training
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display the model architecture
model.summary()

# Stop training if validation loss stop improving
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train the CNN
history = model.fit(
    train_ds,
    epochs=10,
    validation_data=test_ds,
    callbacks=[early_stopping]
)

# Evaluate the model on the test dataset
test_loss, test_accuracy = model.evaluate(test_ds)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

# Save the trained model
model.save("cat_dog_model.keras")

print("Model saved successfully!")