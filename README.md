# TP2025_MLP_IA

# TP Integrador 2025 – Inteligencia Artificial (MLP)

##  Descripción
Este proyecto implementa un **Perceptrón Multicapa (MLP: Multilayer perceptron )** para reconocer las letras **b**, **d** y **f** a partir de patrones 10x10.
Se entrena sobre datasets generados automáticamente con distintos niveles de distorsión (1% a 30%).

Incluye:
- Entrenamiento y validación con MSE y métricas de error.
- Comparación entre distintas configuraciones de capas, neuronas y funciones de activación.
- Interfaz de usuario para clasificar patrones distorsionados.
- Informe técnico en formato **LNCS (Springer Verlag)** (Papers cientificos).

## 👥 Integrantes
- ACOSTA, Sandra 
- OCAMPO, Reinaldo Federico
- SUAREZ ZENIQUEL, Tomás
## ⚙️ Requisitos
Python 3.10++
Google Colab o entorno local con librerías (aqui van las librerias que vamos a utilizar): 

## ⚙️ Ejecución
Para ejecutar cualquier script, se debe colocar en ejecutar el comando:
python -m carpeta.nombre_script
Ejemplo:
    python -m datasets.generacion_datasets
    python -m MLP
    python -m entrenamiento.hyperparameter_search_con_guardado
