# UIII Act 9: Aprendizaje Semisupervisado y Autosupervisado (`u3-p9-ml-img-1440`)
- **Alumno:** Marco Morquecho
- **Número de Control:** 1440
- **Código Principal:** [`detector_fraude1440.py`](./detector_fraude1440.py)
- **Dataset Generado:** [`datos/transacciones.csv`](./datos/transacciones.csv)

## Banco
![alt text](image-6.png)

## 1. Estructura de Carpetas y Archivos
![alt text](image-5.png)

    u3-p9-ml-img-1440/
    ├── .venv-img-1440/              # Entorno virtual aislado
    ├── datos/
    │   └── transacciones.csv        # Dataset generado automáticamente (100 transacciones)
    ├── img/
    │   └── resultado_fraude-1440.png # Gráfica única de resultados (Marco Morquecho - 1440)
    ├── detector_fraude1440.py       # Código principal de Aprendizaje Semisupervisado
    ├── leeme-1440.md                # Documentación detallada paso a paso con resultados
    └── requirements.txt             # Dependencias congeladas del proyecto

---

## 2. Desarrollo Detallado Numerado Paso a Paso

1. **Preparación del Entorno Aislado (`u3-p9-ml-img-1440`):** Se configuró el entorno virtual de Python y se instalaron las dependencias `numpy`, `pandas`, `scikit-learn`, `matplotlib` y `seaborn`, registrando sus versiones exactas en `requirements.txt`.
2. **Simulación del Dataset Bancario (`datos/transacciones.csv`):** Se generaron 100 movimientos financieros (80 legítimos de monto bajo en horario diurno y 20 fraudulentos de monto alto en madrugada). Se ocultó el 90% de las etiquetas con `-1`, conservando solo 10 registros auditados (5 legítimos y 5 fraudes).
3. **Escalado de Características (`StandardScaler`):** Se estandarizaron `Monto_USD` y `Hora_Dia` a media `0` y desviación estándar `1` para equilibrar el peso matemático de ambas variables.
4. **Entrenamiento Semisupervisado (`SelfTrainingClassifier`):** Se utilizó un `RandomForestClassifier(n_estimators=100, random_state=42)` como estimador base dentro de `SelfTrainingClassifier(threshold=0.85)` para propagar automáticamente las etiquetas hacia los 90 registros desconocidos.
5. **Reto 1 — Evaluación de Precisión Real (`accuracy_score`):** Se comparó `Prediccion_Final` contra las etiquetas reales ocultas, logrando un **100.00% de exactitud** utilizando únicamente el 10% de datos etiquetados.
6. **Reto 2 — Prueba de Umbrales (`0.85`, `0.99` y `0.60`):** Se evaluó el impacto del umbral de confianza sobre las iteraciones y la seguridad del pseudo-etiquetado.
7. **Reto 3 — Evaluador en Tiempo Real:** Se probaron transacciones nuevas de alto riesgo en madrugada (bloqueadas) y compras normales diurnas (aprobadas).

---

## 3. Resultados Ejecutados en Consola
![alt text](image-3.png)
![alt text](image-4.png)

```text
===================================================================

UIII Act 9: Aprendizaje Semisupervisado - Deteccion de Fraude

Alumno: Marco Morquecho | NC: 1440

===================================================================



--- 1. RESUMEN DE ETIQUETAS INICIALES ---

Etiqueta_Conocida

Sin Etiquetar (-1)    90

Normal (0)             5

Fraude (1)             5



--- 2. AUTO-ENTRENAMIENTO SEMISUPERVISADO (threshold=0.85) ---

End of iteration 1, added 90 new labels.



--- 3. RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---

Estado_Final

Legitima            80

FRAUDE DETECTADO    20



Ejemplos de fraudes descubiertos automaticamente (estaban en -1):

Transaccion_ID  Monto_USD  Hora_Dia     Estado_Final

        TX-086    1965.11       4.1 FRAUDE DETECTADO

        TX-087    2128.82       3.7 FRAUDE DETECTADO

        TX-088    2558.72       2.9 FRAUDE DETECTADO

        TX-089    1701.84       1.7 FRAUDE DETECTADO

        TX-090    1498.51       0.7 FRAUDE DETECTADO



--- 4. RETO 1: PRECISION REAL CON SOLO 10% DE ETIQUETAS ---

Precision Global (Accuracy): 100.00%

Matriz de Confusion -> TN=80, FP=0, FN=0, TP=20

              precision    recall  f1-score   support



Legitima (0)       1.00      1.00      1.00        80

  Fraude (1)       1.00      1.00      1.00        20



    accuracy                           1.00       100

   macro avg       1.00      1.00      1.00       100

weighted avg       1.00      1.00      1.00       100



--- 5. RETO 2: PRUEBA DE UMBRALES (0.85 vs 0.99 vs 0.60) ---

Threshold=0.85 | Iteraciones=1 | Sin etiquetar=0 | Precision=100.00%

Threshold=0.99 | Iteraciones=2 | Sin etiquetar=0 | Precision=100.00%

Threshold=0.60 | Iteraciones=1 | Sin etiquetar=0 | Precision=100.00%



--- 6. RETO 3: EVALUADOR DE TRANSACCIONES EN TIEMPO REAL ---

Consulta -> Monto: $2,100.00 USD | Hora: 2.5 hrs => BLOQUEAR TARJETA (FRAUDE) (Confianza: 100.00%)

Consulta -> Monto: $135.00 USD | Hora: 14.0 hrs => APROBAR TRANSACCION (LEGITIMA) (Confianza: 100.00%)

Consulta -> Monto: $1,750.00 USD | Hora: 3.0 hrs => BLOQUEAR TARJETA (FRAUDE) (Confianza: 100.00%)

Consulta -> Monto: $95.00 USD | Hora: 17.5 hrs => APROBAR TRANSACCION (LEGITIMA) (Confianza: 100.00%)
```

---

## 4. Evidencia Gráfica (Marco Morquecho — NC: 1440)

![Resultado Detección de Fraude Bancario - Marco Morquecho 1440](./img/resultado_fraude-1440.png)

---

**Elaborado por:** Marco Morquecho | **Número de Control:** 1440
