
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
