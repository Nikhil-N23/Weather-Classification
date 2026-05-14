import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# Define paths and hyperparameters
BASE_DIR = 'dataset'
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
TEST_DIR = os.path.join(BASE_DIR, 'test')

IMG_WIDTH, IMG_HEIGHT = 224, 224  # Standard size for MobileNetV2
BATCH_SIZE = 32
EPOCHS = 20

def main():
    print("Preparing modern data pipelines via image_dataset_from_directory...")
    
    # Modern approach, replacing deprecated ImageDataGenerator
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        shuffle=True,
        batch_size=BATCH_SIZE,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        label_mode='categorical'
    )

    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        shuffle=True,
        batch_size=BATCH_SIZE,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        label_mode='categorical'
    )

    class_names = train_dataset.class_names
    num_classes = len(class_names)
    print(f"Class names: {class_names}")

    # Prefetching for performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
    validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)

    # Built-in Data Augmentation inside the model
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomTranslation(0.2, 0.2),
    ], name="data_augmentation")

    print("Building the MobileNetV2 Transfer Learning model...")
    # Base model from pre-trained MobileNetV2
    base_model = MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze the base model to prevent destroying pre-trained weights
    base_model.trainable = False

    # Create the model architecture using Functional API
    inputs = tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    
    # 1. Apply data augmentation
    x = data_augmentation(inputs)
    
    # 2. Rescale pixel values exactly how MobileNetV2 expects ([-1, 1])
    x = tf.keras.layers.Rescaling(1./127.5, offset=-1)(x)
    
    # 3. Pass through the base model
    x = base_model(x, training=False) 
    
    # 4. Pooling and output layers
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
        loss='categorical_crossentropy', 
        metrics=['accuracy']
    )
    
    model.summary()

    # Define smart callbacks for an advanced training loop
    model_save_path = 'weather_model_advanced.keras'
    callbacks = [
        EarlyStopping(
            patience=5, 
            restore_best_weights=True, 
            monitor='val_loss',
            verbose=1
        ),
        ModelCheckpoint(
            model_save_path, 
            save_best_only=True, 
            monitor='val_accuracy', 
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', 
            factor=0.5, 
            patience=3, 
            min_lr=1e-6, 
            verbose=1
        )
    ]

    print("Starting advanced training loop with Transfer Learning...")
    model.fit(
        train_dataset,
        epochs=EPOCHS,
        validation_data=validation_dataset,
        callbacks=callbacks
    )

    print(f"Model saved successfully to '{model_save_path}'.")

if __name__ == '__main__':
    main()
