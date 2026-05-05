# 🎓 Automatización de un Pipeline de Machine Learning con GitHub Actions

**Autora:** Estefany Luna  
**Repositorio:** [github.com/eslunap/mlops-student-performance](https://github.com/eslunap/mlops-student-performance)  
**Asignatura:** Proyecto Final — MLOps

---

## Descripción general

Este proyecto implementa un pipeline de machine learning reproducible, automatizado y trazable para predecir el rendimiento académico de estudiantes de educación secundaria. El pipeline cubre desde el preprocesamiento de datos hasta el entrenamiento del modelo, el registro de experimentos con MLflow y la automatización completa mediante GitHub Actions como sistema de integración y entrega continua (CI/CD).

El foco principal del proyecto **no es maximizar el rendimiento del modelo**, sino demostrar buenas prácticas de MLOps: reproducibilidad, automatización, trazabilidad y control de calidad del código.

---

## Objetivo

Construir un pipeline de machine learning reproducible que permita entrenar, evaluar y registrar un modelo de clasificación binaria, automatizado mediante CI/CD con GitHub Actions.

---

## Dataset

**Nombre:** Student Performance Dataset  
**Fuente:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/student+performance)  
**Archivo utilizado:** `student-mat.csv`  
**Ubicación en el proyecto:** `data/student-mat.csv`

### Justificación

Se eligió este dataset porque es una fuente externa, pública y distinta a los datasets integrados en `sklearn.datasets`. Contiene información académica, demográfica, social y familiar de estudiantes de educación secundaria en Portugal, lo cual permite aplicar un flujo completo de machine learning con preprocesamiento de variables numéricas y categóricas.

---

## Problema de Machine Learning

**Tipo:** Clasificación binaria

**Variable original:** `G3` — calificación final del estudiante (escala 0–20).

**Variable objetivo creada:** `approved`

| Regla | Valor |
|---|---|
| G3 >= 10 | `approved = 1` (aprueba) |
| G3 < 10 | `approved = 0` (no aprueba) |

El modelo predice si un estudiante aprueba o no aprueba según sus características académicas, sociales y familiares.

---

## Estructura del proyecto

```
mlops-student-performance/
│
├── .github/
│   └── workflows/
│       └── ml.yml              # Workflow de GitHub Actions
│
├── data/
│   └── student-mat.csv         # Dataset
│
├── src/
│   ├── train.py                # Pipeline principal de entrenamiento
│   └── test_train.py           # Pruebas con pytest
│
├── config.yaml                 # Parámetros del pipeline
├── requirements.txt            # Dependencias del proyecto
├── Makefile                    # Automatización local
├── README.md
└── .gitignore
```

---

## Pipeline de Machine Learning

El pipeline está implementado en `src/train.py` y sigue estos pasos:

1. **Carga de datos** desde `data/student-mat.csv` usando parámetros definidos en `config.yaml`.
2. **Preprocesamiento:** eliminación de duplicados, creación de la variable objetivo `approved`, eliminación de columnas con fuga de datos.
3. **Separación** de variables predictoras (`X`) y variable objetivo (`y`).
4. **División** del dataset en entrenamiento y prueba con `stratify=y`.
5. **Transformación** de variables numéricas y categóricas con `ColumnTransformer`.
6. **Entrenamiento** del modelo `RandomForestClassifier`.
7. **Evaluación** con accuracy y F1-score.
8. **Registro** del experimento en MLflow.

---

## Preprocesamiento

El preprocesamiento aplica las siguientes transformaciones:

- **Eliminación de duplicados.**
- **Creación de la variable binaria `approved`** a partir de `G3`.
- **Eliminación de `G1`, `G2` y `G3`** para evitar fuga de información, ya que `G1` y `G2` son calificaciones previas altamente correlacionadas con la variable objetivo.
- **División estratificada** con `train_test_split` y `stratify=y` para mantener la proporción de clases.
- **`ColumnTransformer`** para manejar por separado variables numéricas y categóricas:
  - **Variables numéricas:** imputación con mediana + escalamiento con `StandardScaler`.
  - **Variables categóricas:** imputación con valor más frecuente + codificación con `OneHotEncoder`.

---

## Modelo

**Modelo:** `RandomForestClassifier` de scikit-learn.

**Motivo de elección:** Es un modelo robusto para clasificación con datos tabulares, capaz de capturar relaciones no lineales entre variables. Resulta adecuado para un pipeline académico de MLOps sin requerir configuración excesivamente compleja.

---

## Métricas y resultados

| Métrica | Resultado |
|---|---|
| Accuracy | 0.6456 |
| F1-score | 0.7742 |

El modelo logra un F1-score aceptable para la clase positiva (estudiantes aprobados). El accuracy general se ubica alrededor de 0.65. Cabe recordar que el objetivo principal de este proyecto es demostrar un pipeline reproducible, automatizado y trazable, no optimizar el rendimiento del modelo.

---

## Registro y trazabilidad con MLflow

El proyecto utiliza **MLflow Tracking local** para registrar cada ejecución del pipeline.

**Configuración:**
```
tracking URI: file:./mlruns
experimento:  student_performance_classification
run name:     random_forest_student_performance
```

**Parámetros registrados:**
- `dataset`
- `model_type`
- `n_estimators`
- `max_depth`
- `test_size`
- `random_state`

**Artefactos registrados:**
- Métricas: `accuracy`, `f1_score`
- Modelo entrenado con firma (`infer_signature`) y ejemplo de entrada (`input_example`)

---

## Automatización local con Makefile

El proyecto incluye un `Makefile` para facilitar la ejecución local de las tareas principales:

| Comando | Descripción |
|---|---|
| `make install` | Instala las dependencias del proyecto |
| `make lint` | Ejecuta `flake8` para revisar la calidad del código |
| `make test` | Ejecuta las pruebas con `pytest` |
| `make train` | Ejecuta el pipeline completo de entrenamiento |

---

## Automatización CI/CD con GitHub Actions

El workflow `.github/workflows/ml.yml` automatiza la ejecución del pipeline en cada evento relevante.

**Nombre del workflow:** `ML Pipeline CI/CD`

**Se ejecuta en:**
- `push` a la rama `main`
- `pull request` a `main`
- Ejecución manual con `workflow_dispatch`

**Pasos del workflow:**

| Paso | Descripción |
|---|---|
| 1 | Checkout del repositorio |
| 2 | Configuración de Python 3.10 |
| 3 | Instalación de dependencias (`make install`) |
| 4 | Revisión de calidad del código (`make lint`) |
| 5 | Ejecución de pruebas (`make test`) |
| 6 | Entrenamiento del modelo (`make train`) |
| 7 | Subida de los runs de MLflow como artefacto (`mlflow-runs`) |

El workflow ya se ejecutó exitosamente en GitHub Actions (estado: ✅ verde).

---

## Pruebas

Las pruebas están en `src/test_train.py` y se ejecutan con `pytest`. Validan:

- Que se cree correctamente la variable binaria `approved`.
- Que `G1`, `G2` y `G3` sean eliminadas de las variables predictoras.
- Que la variable objetivo contenga únicamente valores `0` y `1`.
- Que se eliminen duplicados del dataset.

---

## Instrucciones de uso

### 1. Clonar el repositorio

```bash
git clone https://github.com/eslunap/mlops-student-performance.git
cd mlops-student-performance
```

### 2. Instalar dependencias

```bash
make install
```

### 3. Ejecutar pruebas

```bash
make test
```

### 4. Revisar calidad del código

```bash
make lint
```

### 5. Ejecutar el entrenamiento

```bash
make train
```

### 6. Visualizar experimentos en MLflow

```bash
mlflow ui
```

Luego abrir en el navegador: [http://localhost:5000](http://localhost:5000)

Navegar al experimento `student_performance_classification` para ver parámetros, métricas y artefactos del run `random_forest_student_performance`.

---

## Evidencias esperadas

- ✅ Workflow exitoso en GitHub Actions (estado verde).
- ✅ Artefacto `mlflow-runs` generado y disponible para descarga desde el workflow.
- ✅ Experimento registrado en MLflow con parámetros, métricas y modelo.
- ✅ Pruebas pasando correctamente con `pytest`.
- ✅ Lint sin errores relevantes con `flake8`.

---

## Autora

**Estefany Luna**  
Repositorio: [github.com/eslunap/mlops-student-performance](https://github.com/eslunap/mlops-student-performance)
