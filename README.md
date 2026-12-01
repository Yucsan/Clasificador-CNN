# ✋ Clasificador de dedos con una CNN desde cero

[English version](README.en.md)

Red convolucional que reconoce cuántos dedos (0–5) muestra una mano. Entrenada desde cero con Keras, con solo **34.192 parámetros**.

**Resultado: 99,72 % de accuracy en validación** (718 de 720 imágenes). Los dos únicos errores confunden 5 dedos con 4.

## Datos
3.600 imágenes en escala de grises de 128×128 y 6 clases: 2.880 de entrenamiento y 720 de validación. El dataset no se incluye en el repositorio.

## Modelo
Bloques `Conv2D` + `AvgPool2D` con filtros decrecientes, seguidos de `Flatten`, `Dense(30)` y una salida `softmax` de 6 clases. Un cuarto bloque convolucional reduce el tamaño antes de las capas densas.

- Optimizador Adam y `categorical_crossentropy`
- 20 épocas, batch de 16

## Resultados
![Curvas de entrenamiento](images/curvas.png)

![Matriz de confusión](images/matriz_confusion.png)

## Archivos
- `train_dedos_fernandoyucsan.ipynb`: carga, entrenamiento, evaluación y guardado del modelo
- `classify_fernandoyucsan_dedos.ipynb`: clasifica una imagen nueva

Para ejecutarlos, coloca el dataset en `dedos/` con una carpeta por clase y ajusta la ruta donde se guarda el modelo. Requiere TensorFlow, scikit-learn, NumPy y Matplotlib.

## Limitaciones
- No hay conjunto de test independiente: la métrica es de validación.
- El split es aleatorio por imagen, por lo que imágenes parecidas pueden estar en ambos conjuntos. Haría falta probar con otras manos y fondos para medir la generalización.
