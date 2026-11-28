# -*- coding: utf-8 -*-
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2

# ==========================================
# 1. CONFIGURACIÓN Y CARGA DE IMÁGENES
# ==========================================
DATA_DIR = "dataset_clasificado"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb"
)

val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb"
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("\nClases detectadas:", class_names)

# Guardamos los nombres de las clases para que el segundo script los lea automáticamente
with open("clases.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f)

# ==========================================
# 2. CARGA DE MODELO PREENTRENADO Y NUEVO TOP
# ==========================================
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
    name="mobilenetv2_sin_top"
)

# FASE 1: Extracción de características
base_model.trainable = False

model = keras.Sequential([
    keras.Input(shape=(224, 224, 3), name="entrada_espectrograma"),
    layers.Rescaling(scale=1./127.5, offset=-1.0, name="normalizacion_mobilenet"),
    base_model,
    layers.GlobalAveragePooling2D(name="nuevo_top_pooling"),
    layers.Dropout(0.3, name="nuevo_top_dropout"),
    layers.Dense(num_classes, activation="softmax", name="nuevo_top_clasificador")
], name="CNN_Espectrogramas_Consulta")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n--- FASE 1: Extracción de características ---")
model.fit(train_ds, epochs=3, validation_data=val_ds)

# ==========================================
# 3. FINE-TUNING (AJUSTE FINO)
# ==========================================
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n--- FASE 2: Fine-Tuning ---")
model.fit(train_ds, epochs=3, validation_data=val_ds)

# ==========================================
# 4. GUARDAR EL MODELO ENTRENADO
# ==========================================
model.save("modelo_consulta.keras")
print("\n[OK] Modelo guardado exitosamente como 'modelo_consulta.keras'")