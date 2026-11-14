"""BLOQUE 0 - Punto de partida: "el script que funciona en mi máquina".

Entrena un autoencoder con las botellas buenas de MVTec AD y detecta anomalías
por error de reconstrucción. FUNCIONA... pero tiene los problemas típicos que
vamos a ir resolviendo durante la clase:

  [1] Rutas y parámetros escritos a mano en el código.
  [2] Sin semillas: cada ejecución da un resultado distinto.
  [3] El umbral se elige mirando el TEST (fuga de información: el resultado es optimista).
  [4] Los resultados solo se imprimen por pantalla: dentro de un mes nadie sabrá
      con qué datos, código y parámetros se obtuvo el modelo.
  [5] El modelo se guarda sin el umbral ni el preprocesado: quien lo use no sabrá
      cómo aplicarlo.
  [6] Sin tests, sin forma de desplegarlo y sin vigilancia en producción.

Uso:  python legacy/entrenar_autoencoder.py
"""
import glob

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score

DATA = "data/raw/bottle"  # [1]


def cargar(patron):
    imgs = [np.asarray(Image.open(p).convert("RGB").resize((128, 128))) / 255.0 for p in sorted(glob.glob(patron))]
    return np.array(imgs, dtype="float32")


x_train = cargar(DATA + "/train/good/*.png")
x_test_good = cargar(DATA + "/test/good/*.png")
x_test_bad = np.concatenate([cargar(p + "/*.png") for p in glob.glob(DATA + "/test/*") if not p.endswith("good")])
x_test = np.concatenate([x_test_good, x_test_bad])
y_test = np.array([0] * len(x_test_good) + [1] * len(x_test_bad))
print("train:", x_train.shape, " test:", x_test.shape)

# Modelo  [2] sin semillas
inp = keras.Input((128, 128, 3))
x = inp
for f in [32, 64, 128, 256]:
    x = layers.Conv2D(f, 4, strides=2, padding="same", activation="relu")(x)
x = layers.Flatten()(x)
z = layers.Dense(128)(x)
x = layers.Dense(8 * 8 * 256)(z)
x = layers.Reshape((8, 8, 256))(x)
for f in [128, 64, 32, 32]:
    x = layers.Conv2DTranspose(f, 4, strides=2, padding="same", activation="relu")(x)
out = layers.Conv2D(3, 3, padding="same", activation="sigmoid")(x)
ae = keras.Model(inp, out)
ae.compile("adam", "mse")
ae.fit(x_train, x_train, epochs=30, batch_size=16, validation_split=0.1)

# Puntuación = error cuadrático medio de reconstrucción
rec = ae.predict(x_test)
scores = ((x_test - rec) ** 2).mean(axis=(1, 2, 3))
print("AUROC test:", roc_auc_score(y_test, scores))

# [3] Elegimos el umbral que mejor F1 da... ¡en el propio test!
best = max(np.unique(scores), key=lambda t: f1_score(y_test, scores >= t))
print("Umbral:", best, " F1 test:", f1_score(y_test, scores >= best))  # [4] solo por pantalla

ae.save("legacy/modelo_final.keras")  # [5] ¿y el umbral? ¿y el tamaño de imagen?

plt.hist(scores[y_test == 0], alpha=0.5, label="buenas")
plt.hist(scores[y_test == 1], alpha=0.5, label="defectuosas")
plt.legend()
plt.savefig("legacy/histograma.png")
