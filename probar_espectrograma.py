# -*- coding: utf-8 -*-
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ==========================================
# 1. RUTA DEL ESPECTROGRAMA A PROBAR
# 
# Cambia esta ruta por cualquier espectrograma que quieras analizar

#RUTA_IMAGEN = "dataset_clasificado/voz/espectrograma_0668.png"
RUTA_IMAGEN = "dataset_clasificado/ruido_fondo/espectrograma_1211.png"
IMG_SIZE = (224, 224)

# ==========================================
# 2. CARGAR MODELO ENTRENADO Y CLASES
# ==========================================
model = keras.models.load_model("modelo_consulta.keras")

with open("clases.json", "r", encoding="utf-8") as f:
    class_names = json.load(f)

# Extraemos la sub-red MobileNetV2 interna para visualizar sus capas
base_model = model.get_layer("mobilenetv2_sin_top")

# ==========================================
# 3. CARGAR IMAGEN Y PREDECIR CON EL NUEVO TOP
# ==========================================
img = keras.utils.load_img(RUTA_IMAGEN, target_size=IMG_SIZE)
test_image = keras.utils.img_to_array(img)

plt.figure(figsize=(5, 5))
plt.imshow(test_image.astype("uint8"))
plt.title(f"Espectrograma analizado:\n{RUTA_IMAGEN}")
plt.axis("off")
plt.show()

img_batch_raw = np.expand_dims(test_image, axis=0)
prediccion = model.predict(img_batch_raw, verbose=0)[0]

clase_ganadora = class_names[np.argmax(prediccion)]
print(f"\n=== RESULTADO DEL NUEVO TOP ===")
print(f"Predicción final: {clase_ganadora.upper()}")
for i, clase in enumerate(class_names):
    print(f" - {clase}: {prediccion[i]*100:.2f}%")

# ==========================================
# 4. INSPECCIÓN DE ACTIVACIONES (CÓDIGO DOCENTE)
# ==========================================
layers_to_visualize = [
    base_model.get_layer("Conv1"),
    base_model.get_layer("block_3_expand_relu"),
    base_model.get_layer("block_6_expand_relu"),
    base_model.get_layer("block_13_expand_relu"),
    base_model.get_layer("out_relu"),
]

activation_model = keras.Model(
    inputs=base_model.input,
    outputs=[layer.output for layer in layers_to_visualize]
)

img_batch_norm = preprocess_input(np.expand_dims(test_image.copy(), axis=0))
activations = activation_model.predict(img_batch_norm, verbose=0)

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