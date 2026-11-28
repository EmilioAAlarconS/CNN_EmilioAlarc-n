# -*- coding: utf-8 -*-
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. CARGA DE TUS IMÁGENES CLASIFICADAS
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
num_classes = len(class_names)  # Será 2: ['ruido_fondo', 'voz']
print("\nClases detectadas:", class_names)

# Extraemos un lote de validación para las gráficas de inspección (igual a x_test, y_test del docente)
x_test, y_test = next(iter(val_ds))
x_test = x_test.numpy()
y_test = y_test.numpy()

# ==========================================
# 2. CARGA DE MODELO PREENTRENADO Y REEMPLAZO DEL TOP
# ==========================================
# Cargamos MobileNetV2 SIN su capa superior original de 1,000 clases
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
    name="mobilenetv2_sin_top"
)

# FASE 1: EXTRACCIÓN DE CARACTERÍSTICAS (congelamos el extractor preentrenado)
base_model.trainable = False

# Construimos el modelo ensamblando nuestro nuevo TOP personalizado
model = keras.Sequential([
    keras.Input(shape=(224, 224, 3), name="entrada_espectrograma"),
    layers.Rescaling(scale=1./127.5, offset=-1.0, name="normalizacion_mobilenet"),
    base_model,  # Salida: (None, 7, 7, 1280)
    
    # --- NUEVO TOP PERSONALIZADO PARA TU TESIS ---
    layers.GlobalAveragePooling2D(name="nuevo_top_pooling"), # Convierte (7,7,1280) -> (1280,)
    layers.Dropout(0.3, name="nuevo_top_dropout"),
    layers.Dense(num_classes, activation="softmax", name="nuevo_top_clasificador") # 2 neuronas: ruido_fondo vs voz
], name="CNN_Espectrogramas_Consulta")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n=== ARQUITECTURA CON EL NUEVO TOP REEMPLAZADO ===")
model.summary()

print("\n--- FASE 1: Entrenando solo el nuevo TOP (Extracción de características) ---")
history_fe = model.fit(
    train_ds,
    epochs=3,
    validation_data=val_ds
)

# ==========================================
# 3. FINE-TUNING (AJUSTE FINO)
# ==========================================
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False  # Mantenemos congeladas las primeras 100 capas básicas

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5), # Tasa muy baja para refinar
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n--- FASE 2: Fine-Tuning (Afinando capas profundas + nuevo TOP) ---")
history_ft = model.fit(
    train_ds,
    epochs=3,
    validation_data=val_ds
)

# ==========================================
# 4. INSPECCIÓN DE ACTIVACIONES (IGUAL AL CÓDIGO DEL DOCENTE)
# ==========================================
layers_to_visualize = [
    base_model.get_layer("Conv1"),                # Equivalente a conv_1 del docente
    base_model.get_layer("block_3_expand_relu"),  # Equivalente a conv_2
    base_model.get_layer("block_6_expand_relu"),  # Capa intermedia
    base_model.get_layer("block_13_expand_relu"), # Capa profunda
    base_model.get_layer("out_relu"),             # Última capa antes de entrar a tu nuevo TOP
]

activation_model = keras.Model(
    inputs=base_model.input,
    outputs=[layer.output for layer in layers_to_visualize]
)

# Elegimos un espectrograma de prueba
img_index = 669
test_image = x_test[img_index]
test_label = class_names[y_test[img_index]]

plt.figure(figsize=(5, 5))
plt.imshow(test_image.astype("uint8"))
plt.title(f"Espectrograma de prueba - Clase real: {test_label}")
plt.axis("off")
plt.show()

# Obtener predicción de tu nuevo TOP para esta imagen
img_batch_raw = np.expand_dims(test_image, axis=0)
prediccion = model.predict(img_batch_raw, verbose=0)[0]
print(f"\nPredicción del nuevo TOP -> {class_names[0]}: {prediccion[0]*100:.2f}% | {class_names[1]}: {prediccion[1]*100:.2f}%")

# Obtener activaciones internas
img_batch_norm = preprocess_input(np.expand_dims(test_image.copy(), axis=0))
activations = activation_model.predict(img_batch_norm)

def plot_feature_maps(feature_maps, num_maps=8, title=""):
    fmap = feature_maps[0]
    num_channels = fmap.shape[-1]
    num_maps = min(num_maps, num_channels)

    cols = 4
    rows = int(np.ceil(num_maps / cols))

    plt.figure(figsize=(12, 3 * rows))
    for i in range(num_maps):
        ax = plt.subplot(rows, cols, i + 1)
        plt.imshow(fmap[:, :, i], cmap="viridis")
        plt.axis("off")
        ax.set_title(f"Mapa {i}")
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()

plot_feature_maps(activations[0], num_maps=8, title="Activaciones - Conv1 (Entrada)")
plot_feature_maps(activations[1], num_maps=8, title="Activaciones - Bloque 3 (Intermedio bajo)")
plot_feature_maps(activations[2], num_maps=8, title="Activaciones - Bloque 6 (Intermedio medio)")
plot_feature_maps(activations[3], num_maps=8, title="Activaciones - Bloque 13 (Profundo)")
plot_feature_maps(activations[4], num_maps=8, title="Activaciones - out_relu (Salida hacia el nuevo TOP)")

# ==========================================
# 5. VISUALIZACIÓN DE FILTROS EN LA PRIMERA CAPA
# ==========================================
first_conv = base_model.get_layer("Conv1")
weights = first_conv.get_weights()[0]

w_min, w_max = weights.min(), weights.max()
weights_norm = (weights - w_min) / (w_max - w_min + 1e-7)

plt.figure(figsize=(12, 3))
for i in range(8):
    f = weights_norm[:, :, :, i]
    ax = plt.subplot(2, 4, i + 1)
    plt.imshow(f)
    plt.axis("off")
    ax.set_title(f"Filtro {i}")

plt.suptitle("Filtros en Conv1")
plt.tight_layout()
plt.show()