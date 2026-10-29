# 🏠 Clasificación Socioeconómica mediante Patrones de Uso de TIC
### ¿Qué tanto predice el acceso tecnológico de un hogar su estrato socioeconómico?

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)
[![Dataset](https://img.shields.io/badge/Dataset-ENDUTIH_2024_(INEGI)-4A90D9?style=for-the-badge)](https://www.inegi.org.mx/programas/endutih/2024/)

---

## 🎯 Planteamiento del Problema

El acceso de un hogar a servicios TIC —internet, TV de paga, computadoras, telefonía— suele asociarse con su nivel socioeconómico. Este proyecto pregunta: **¿hasta qué punto se puede predecir el estrato de un hogar únicamente a partir de su perfil de uso de TIC?**

La respuesta tiene aplicaciones en política pública (focalización de subsidios, programas de inclusión digital) y estrategia comercial (segmentación de mercado).

**Dataset:** ENDUTIH 2024 (INEGI) — Encuesta Nacional sobre Disponibilidad y Uso de TIC en los Hogares de México.
**Escala:** 58.080 hogares · ~90 variables de TIC · objetivo: `ESTRATO` (nivel socioeconómico).

---

## 📊 Resultados Principales

Todas las métricas se calculan sobre un **conjunto de prueba (20%)** separado del entrenamiento (`random_state=42`, estratificado).

| Planteamiento | Accuracy | Baseline | F1 (macro) |
| :--- | :---: | :---: | :---: |
| **Binario — estrato bajo (1–2) vs. alto (3–4)** | **0.74** | 0.64 | **0.71** |
| Multiclase — 4 estratos exactos | 0.53 | 0.47 | 0.44 |

**Hallazgo central:** las variables de uso de TIC predicen bien si un hogar es de estrato **bajo o alto** (accuracy 0.74, +10 puntos sobre el baseline), pero **no** permiten distinguir el estrato exacto entre 4 niveles (apenas por encima del baseline). Los niveles intermedios se solapan demasiado en su perfil tecnológico. **El planteamiento del problema importa tanto como el modelo.**

---

## 🔍 Nota Metodológica — Control de Fuga de Datos (Data Leakage)

> Esta sección documenta la decisión técnica más importante del proyecto.

La encuesta ENDUTIH incluye variables de **diseño muestral y geográficas** (`EST_DIS`, `TLOC`, `CVE_ENT`, `CVEGEO`) que el INEGI construye a partir de características del propio hogar. Incluirlas como predictoras **infla el accuracy a ~0.97 de forma artificial**: el modelo memoriza geografía en lugar de aprender de las TIC.

Lo verifiqué cuantitativamente: **al quitar esas variables, el accuracy cae ~50 puntos** (de 0.97 a ~0.47 en multiclase). Eso confirma que el 0.97 era *target leakage*, no aprendizaje real.

Este proyecto **excluye deliberadamente** esas variables. El resultado honesto (0.74 binario) es más bajo pero mide lo que realmente importa: el poder predictivo genuino de las TIC.

---

## 🏛️ Metodología

```
Datos crudos (58.080 hogares, ~100 variables)
        │
        ▼
Exclusión de IDs, diseño muestral y PROXIES del target  ◄── control de leakage
        │
        ▼
Preprocesamiento (ColumnTransformer)
   ├─ Numéricas: imputación (mediana) + StandardScaler
   └─ Categóricas: nulo = categoría 'NA' + OneHotEncoder
        │
        ▼
Modelos comparados: Decision Tree · Bagging · Random Forest · HistGradientBoosting
        │
        ▼
Evaluación: binario (principal) vs. multiclase (contexto)
```

**Tratamiento de nulos:** en una encuesta un nulo suele significar "no aplica" (información útil). En lugar de descartar columnas con muchos nulos, se conservan y el nulo se trata como una categoría más.

---

## 📁 Estructura del Proyecto

```
socioeconomic-classification-via-ict/
├── socioeconomic_classification_ict.ipynb   # Notebook completo: EDA → modelado → evaluación
├── data/
│   └── tr_endutih_hogares_anual_2024.csv     # Dataset fuente (no versionado)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Cómo Ejecutarlo

```bash
git clone https://github.com/JuanDiego076/socioeconomic-classification-via-ict.git
cd socioeconomic-classification-via-ict
pip install -r requirements.txt
# Coloca el dataset en: data/tr_endutih_hogares_anual_2024.csv
jupyter notebook socioeconomic_classification_ict.ipynb
```

---

## 🔑 Variables Más Predictivas

Las variables con mayor importancia (por permutación) son coherentes con la intuición socioeconómica:

- **Disponer de internet en el hogar** — el predictor más fuerte
- **Disponer de computadora**
- **Uso de celular y telefonía fija**
- **Tipo de conexión a internet**

Que el modelo se apoye en estas variables (y no en artefactos de diseño muestral) es señal de que aprende una relación real entre acceso tecnológico y nivel socioeconómico.

---

## 📝 Aprendizajes

- **Validar el origen de cada variable antes de confiar en una métrica.** Un accuracy sospechosamente alto (0.97) casi siempre esconde una fuga de datos. Detectarlo y corregirlo es parte del trabajo.
- **El planteamiento del problema es una palanca de diseño.** Pasar de 4 clases a binario convirtió un resultado cercano al azar en uno con señal útil (0.74).
- **Un resultado honesto y moderado vale más que uno alto e irreproducible** — especialmente si alguien va a revisar el notebook.

---

## 📦 Dataset

**Fuente:** [ENDUTIH 2024 — INEGI](https://www.inegi.org.mx/programas/endutih/2024/)
**Licencia:** Datos abiertos — política de datos abiertos del INEGI.

---

## 👤 Autor

**Juan Diego Taborda Roldán**
Ingeniero de Telecomunicaciones · Data Scientist & Data Analyst
[LinkedIn](https://www.linkedin.com/in/juandiegotabordaroldan) · [GitHub](https://github.com/JuanDiego076) · juandiego276@gmail.com
