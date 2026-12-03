# ===========================================================================
# UIII Act 9: Aprendizaje Semisupervisado - Deteccion de Fraude Bancario
# Alumno: Marco Morquecho | NC: 1440
# ===========================================================================
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

os.makedirs('datos', exist_ok=True)
os.makedirs('img', exist_ok=True)

print('===================================================================')
print('UIII Act 9: Aprendizaje Semisupervisado - Deteccion de Fraude')
print('Alumno: Marco Morquecho | NC: 1440')
print('===================================================================')

# 1. Simulacion del Dataset Bancario (90% sin etiquetar = -1, 10% auditado)
np.random.seed(42)
monto_normal = np.random.normal(loc=150, scale=60, size=80).clip(10, 400)
hora_normal = np.random.normal(loc=14, scale=3, size=80).clip(8, 21)
monto_fraude = np.random.normal(loc=1800, scale=400, size=20).clip(900, 3000)
hora_fraude = np.random.normal(loc=3, scale=1.5, size=20).clip(0, 6)

montos = np.concatenate([monto_normal, monto_fraude])
horas = np.concatenate([hora_normal, hora_fraude])
etiquetas_reales = np.array([0] * 80 + [1] * 20)

etiquetas_semisupervisadas = np.full(100, -1)
indices_conocidos = [0, 1, 2, 3, 4, 80, 81, 82, 83, 84]
etiquetas_semisupervisadas[indices_conocidos] = etiquetas_reales[indices_conocidos]

df = pd.DataFrame({
    'Transaccion_ID': [f'TX-{i:03d}' for i in range(1, 101)],
    'Monto_USD': np.round(montos, 2),
    'Hora_Dia': np.round(horas, 1),
    'Etiqueta_Conocida': etiquetas_semisupervisadas
})
df.to_csv('datos/transacciones.csv', index=False)

print('\n--- 1. RESUMEN DE ETIQUETAS INICIALES ---')
resumen_ini = df['Etiqueta_Conocida'].value_counts().rename({-1: 'Sin Etiquetar (-1)', 0: 'Normal (0)', 1: 'Fraude (1)'})
print(resumen_ini.to_string())

# 2. Escalado de caracteristicas
X = df[['Monto_USD', 'Hora_Dia']]
y_semi = df['Etiqueta_Conocida']
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 3. Entrenamiento Semisupervisado (Self-Training con threshold=0.85)
print('\n--- 2. AUTO-ENTRENAMIENTO SEMISUPERVISADO (threshold=0.85) ---')
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)
modelo_semisupervisado = SelfTrainingClassifier(estimator=modelo_base, threshold=0.85, verbose=True)
modelo_semisupervisado.fit(X_escalado, y_semi)

df['Prediccion_Final'] = modelo_semisupervisado.predict(X_escalado)
df['Estado_Final'] = df['Prediccion_Final'].map({0: 'Legitima', 1: 'FRAUDE DETECTADO'})

print('\n--- 3. RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---')
print(df['Estado_Final'].value_counts().to_string())
fraudes_desc = df[(df['Etiqueta_Conocida'] == -1) & (df['Prediccion_Final'] == 1)]
print('\nEjemplos de fraudes descubiertos automaticamente (estaban en -1):')
print(fraudes_desc[['Transaccion_ID', 'Monto_USD', 'Hora_Dia', 'Estado_Final']].head(5).to_string(index=False))

# 4. Unica Grafica de Resultados (Antes vs Despues) con Nombre y NC
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
fig.suptitle('UIII Act 9: Deteccion de Fraude Bancario (Aprendizaje Semisupervisado)\nAlumno: Marco Morquecho | Numero de Control: 1440', fontsize=13, fontweight='bold')

sns.scatterplot(data=df, x='Hora_Dia', y='Monto_USD', hue='Etiqueta_Conocida', palette={-1: 'lightgray', 0: 'dodgerblue', 1: 'crimson'}, s=90, ax=axes[0])
axes[0].set_title('1. Datos Iniciales (90% Sin Etiquetar en Gris)')
axes[0].set_xlabel('Hora del Dia (0 - 24 hrs)')
axes[0].set_ylabel('Monto de Transaccion ($ USD)')

sns.scatterplot(data=df, x='Hora_Dia', y='Monto_USD', hue='Estado_Final', palette={'Legitima': 'dodgerblue', 'FRAUDE DETECTADO': 'crimson'}, s=90, ax=axes[1])
axes[1].set_title('2. Resultado Semisupervisado (Etiquetas Propagadas)')
axes[1].set_xlabel('Hora del Dia (0 - 24 hrs)')
axes[1].set_ylabel('Monto de Transaccion ($ USD)')

plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig('img/resultado_fraude-1440.png', dpi=150)
plt.close()

# 5. Reto 1: Evaluacion de precision real con accuracy_score
acc = accuracy_score(etiquetas_reales, df['Prediccion_Final'])
cm = confusion_matrix(etiquetas_reales, df['Prediccion_Final'])
print('\n--- 4. RETO 1: PRECISION REAL CON SOLO 10% DE ETIQUETAS ---')
print(f'Precision Global (Accuracy): {acc * 100:.2f}%')
print(f'Matriz de Confusion -> TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}')
print(classification_report(etiquetas_reales, df['Prediccion_Final'], target_names=['Legitima (0)', 'Fraude (1)']))

# 6. Reto 2: Prueba de umbrales (0.85, 0.99 y 0.60)
# Comentario tecnico sobre el efecto de threshold:
# - threshold=0.85: Equilibrio ideal entre velocidad de propagacion y seguridad.
# - threshold=0.99: Muy estricto; aumenta las iteraciones y deja sin etiquetar (-1)
#   los casos frontera que no superan 99% de consenso, maximizando seguridad.
# - threshold=0.60: Muy permisivo; clasifica desde 60% de confianza en 1 ronda,
#   pero reduce la seguridad del modelo ante datos con ruido.
print('--- 5. RETO 2: PRUEBA DE UMBRALES (0.85 vs 0.99 vs 0.60) ---')
for th in [0.85, 0.99, 0.60]:
    clf_th = SelfTrainingClassifier(estimator=RandomForestClassifier(n_estimators=100, random_state=42), threshold=th, verbose=False)
    clf_th.fit(X_escalado, y_semi)
    pred_th = clf_th.predict(X_escalado)
    acc_th = accuracy_score(etiquetas_reales, pred_th) * 100
    sin_etq = int(np.sum(clf_th.transduction_ == -1))
    print(f'Threshold={th:.2f} | Iteraciones={clf_th.n_iter_} | Sin etiquetar={sin_etq} | Precision={acc_th:.2f}%')

# 7. Reto 3: Evaluador en tiempo real
def evaluar_tarjeta(monto_usd, hora_dia):
    muestra = pd.DataFrame([[monto_usd, hora_dia]], columns=['Monto_USD', 'Hora_Dia'])
    muestra_esc = scaler.transform(muestra)
    pred = int(modelo_semisupervisado.predict(muestra_esc)[0])
    conf = float(modelo_semisupervisado.predict_proba(muestra_esc)[0][pred]) * 100
    estado = 'BLOQUEAR TARJETA (FRAUDE)' if pred == 1 else 'APROBAR TRANSACCION (LEGITIMA)'
    return estado, conf

print('\n--- 6. RETO 3: EVALUADOR DE TRANSACCIONES EN TIEMPO REAL ---')
for m_u, h_u in [(2100.0, 2.5), (135.0, 14.0), (1750.0, 3.0), (95.0, 17.5)]:
    estado_u, conf_u = evaluar_tarjeta(m_u, h_u)
    print(f'Consulta -> Monto: ${m_u:,.2f} USD | Hora: {h_u} hrs => {estado_u} (Confianza: {conf_u:.2f}%)')

# ===========================================================================
# Alumno: Marco Morquecho | NC: 1440
# Fin del archivo detector_fraude1440.py
# ===========================================================================
