# Melate Retro: Análisis de Pesos de Esferas

Este repositorio contiene las herramientas y datos para el análisis de "pesos" y predicción del Melate Retro, basado en el "Protocolo Fénix/Definitivo".

## Archivos Principales

* **`Retro_catalogo_pesos_por_set.csv`**: Catálogo de pesos físicos de las esferas (información clave).
* **`Melate-Retronatural_con_similitud.csv`**: Histórico de resultados del Melate Retro (actualizado).
* **`src/run_prediction.py`**: Script de predicción que utiliza optimización bayesiana (Hyperopt) para encontrar los mejores parámetros de Frecuencia y Recencia.
* **`src/analyze_weights.py`**: Herramienta para comparar el histórico con el catálogo de pesos.

## Cómo Utilizar

1. **Instalar dependencias**:

    ```bash
    pip install -r src/requirements.txt
    ```

2. **Correr Predicción**:

    ```bash
    python src/run_prediction.py
    ```

    Esto generará una predicción para el próximo sorteo basada en el histórico actualizado.

## Notas

El modelo se adapta dinámicamente a los últimos resultados, optimizando el tamaño del "pool", y los pesos de frecuencia y recencia para cada posición de esfera independientemente.
