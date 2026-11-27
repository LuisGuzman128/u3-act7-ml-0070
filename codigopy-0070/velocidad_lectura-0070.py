# UIII Act 7: Aprendizaje Supervisado - Regresion Lineal
# Caso #26: Velocidad de lectura (y) a partir de Edad (X)
# Alumno: Axel Guzman | NC: 0070 | Lista: 26
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(26)
edades = np.random.uniform(8, 45, 30)
velocidad = 110 + 3.2 * edades + np.random.normal(0, 12, 30)
datos = pd.DataFrame({'Edad_anios': np.round(edades, 1), 'Velocidad_ppm': np.round(velocidad, 2)})
print('Primeros 5 registros:')
print(datos.head())

X = datos[['Edad_anios']]
y = datos['Velocidad_ppm']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=26)

modelo = LinearRegression()
modelo.fit(X_train, y_train)

pred = modelo.predict(X_test)
mse = mean_squared_error(y_test, pred)
r2 = r2_score(y_test, pred)
print(f'\nMSE: {mse:.2f}')
print(f'R2: {r2:.4f}')
print(f'Ecuacion: Velocidad = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Edad')

vel_17 = modelo.predict(np.array([[17.0]]))[0]
print(f'Prediccion para 17 anios: {vel_17:.2f} palabras/minuto')

os.makedirs('resultados-0070', exist_ok=True)
plt.figure(figsize=(10, 6))
sns.set_theme(style='whitegrid')
sns.scatterplot(x=X_train['Edad_anios'], y=y_train, color='blue', s=80, label='Entrenamiento (80%)')
sns.scatterplot(x=X_test['Edad_anios'], y=y_test, color='red', s=90, marker='X', label='Prueba (20%)')
x_linea = np.linspace(8, 45, 100).reshape(-1, 1)
plt.plot(x_linea, modelo.predict(x_linea), color='green', linewidth=2, label='Linea de Regresion')
plt.scatter(17.0, vel_17, color='orange', s=180, marker='*', zorder=5, label=f'Prediccion 17 anios ({vel_17:.1f} ppm)')
plt.title('Caso #26: Velocidad de Lectura vs Edad (Axel Guzman - 0070)', fontsize=12, fontweight='bold')
plt.xlabel('Edad (anios)')
plt.ylabel('Velocidad de lectura (palabras/minuto)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join('resultados-0070', '01_velocidad_lectura_0070.png'), dpi=150)
plt.close()
print("Axel Guzman 0070")