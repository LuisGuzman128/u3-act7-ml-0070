# UIII Act 7: Predicción con Aprendizaje Supervisado (ML)
- **Alumno:** Axel Guzman
- **Número de Control:** 0070
- **Número de Lista:** 26
- **Caso asignado (#26):** Velocidad de lectura ($y$) a partir de la Edad ($X$)

## 1. Estructura de Carpetas y Archivos
```text
u3-act7-ml-0070/
├── codigopy-0070/
│   └── velocidad_lectura-0070.py
├── resultados-0070/
│   └── 01_velocidad_lectura_0070.png
├── requirements.txt
└── leeme-0070.md
```

## 2. Desarrollo Numerado Paso a Paso
1. **Variables del modelo:** $X$ = Edad (años), $y$ = Velocidad de lectura (palabras por minuto).
2. **Librerías:** Se importaron `numpy`, `pandas`, `scikit-learn`, `matplotlib` y `seaborn`.
3. **Dataset:** Se generaron 30 registros sintéticos de edades entre 8 y 45 años con ruido realista (`seed=26`).
4. **División de datos:** Se separó 80% entrenamiento (24 datos) y 20% prueba (6 datos) con `train_test_split`.
5. **Entrenamiento:** Se ajustó `LinearRegression()` mediante `.fit(X_train, y_train)`.
6. **Evaluación y predicción:** Se calculó MSE, $R^2$ y se predijo la velocidad de lectura para una edad de 17 años.
7. **Gráfica:** Se generó la visualización comparando entrenamiento, prueba, línea de regresión y nueva predicción.

## 3. Resultados Obtenidos en Consola
![alt text](image-1.png)
```text
Primeros 5 registros:

   Edad_anios  Velocidad_ppm

0        19.4         179.73

1        27.2         199.66

2        36.4         230.19

3        37.2         238.77

4        40.2         251.07



MSE: 101.02

R2: 0.9202

Ecuacion: Velocidad = 107.88 + 3.22 * Edad

Prediccion para 17 anios: 162.57 palabras/minuto
```

## 4. Gráfica del Modelo
![alt text](image.png)