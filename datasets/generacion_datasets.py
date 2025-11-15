"""
Generación de datasets binarios (imágenes 10x10) para entrenar un MLP.

Características:
- Clases: letras 'b', 'd', 'f', representadas como matrices 10x10 con valores {0,1}.
- Balanceo por clase: se reparte la cantidad total lo más uniformemente entre las 3 clases.
- Proporción de distorsionados configurable (ej.: 0.9 => 90% distorsionados).
- Para cada clase, los distorsionados se reparten UNIFORMEMENTE entre niveles de distorsión 1..30 píxeles.
- División opcional en conjuntos de entrenamiento, validación y test, donde validación y test son representativos:
  mantienen la proporción por clase, por puros/distorsionados y la distribución de niveles.
- Devuelve arreglos NumPy:
    * X_train: (N_train, 100)
    * Y_train: (N_train, 3) one-hot
    * niveles_train: (N_train,) 0 si es puro, 1..30 si fue distorsionado con ese nº de píxeles
    * X_val, Y_val, niveles_val con la misma lógica para validación.
    * X_test, Y_test, niveles_test con la misma lógica para test.
- Incluye funciones utilitarias para guardar/cargar datasets en .npz.

Uso de ej:
    X_train, Y_train, niveles_train, X_val, Y_val, niveles_val, X_test, Y_test, niveles_test, resumen = generar_dataset_balanceado(
        tam=100, proporcion_distorsion=0.9, porcentaje_validacion=0.2, porcentaje_test=0.1, seed=42
    )

    save_dataset_npz("dataset_mlp.npz", X_train, Y_train, niveles_train, X_val, Y_val, niveles_val, X_test, Y_test, niveles_test)
"""

import random
import copy
import numpy as np
from collections import defaultdict, Counter
import pandas as pd
import os


# =========================
#  Patrones base 10x10
# =========================

# Nota: 1 = "píxel" activo (parte de la letra), 0 = fondo.
patron_b = [[0,0,0,0,0,0,0,0,0,0],
            [0,0,1,0,0,0,0,0,0,0],
            [0,0,1,0,0,0,0,0,0,0],
            [0,0,1,0,0,0,0,0,0,0],
            [0,0,1,1,1,1,1,0,0,0],
            [0,0,1,0,0,0,0,1,0,0],
            [0,0,1,0,0,0,0,1,0,0],
            [0,0,1,0,0,0,0,1,0,0],
            [0,0,1,1,1,1,1,0,0,0],
            [0,0,0,0,0,0,0,0,0,0]]

patron_d = [[0,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0,1,0,0],
            [0,0,0,0,0,0,0,1,0,0],
            [0,0,0,0,0,0,0,1,0,0],
            [0,0,0,1,1,1,1,1,0,0],
            [0,0,1,0,0,0,0,1,0,0],
            [0,0,1,0,0,0,0,1,0,0],
            [0,0,1,0,0,0,0,1,0,0],
            [0,0,0,1,1,1,1,1,0,0],
            [0,0,0,0,0,0,0,0,0,0]]

patron_f = [[0,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,0,1,1,0,0,0],
            [0,0,0,0,1,0,0,1,0,0],
            [0,0,0,0,1,0,0,0,0,0],
            [0,0,1,1,1,1,1,0,0,0],
            [0,0,0,0,1,0,0,0,0,0],
            [0,0,0,0,1,0,0,0,0,0],
            [0,0,0,0,1,0,0,0,0,0],
            [0,0,0,0,1,0,0,0,0,0],
            [0,0,0,0,0,0,0,0,0,0]]

patrones_base = [(patron_b, 'b'), (patron_d, 'd'), (patron_f, 'f')]


# =========================
#  Utilitarios de distorsión
# =========================

def distorsionar_patron(patron, n_pix=None, rng=None):
    """
    Distorsiona un patrón 10x10 flippeando exactamente `n_pix` píxeles (sin reemplazo).

    Parámetros
    ----------
    patron : list[list[int]]
        Matriz 10x10 con valores 0/1.
    n_pix : int | None
        Cantidad de píxeles a flippear. Si None, se elige aleatorio entre 1 y 30.
    rng : random.Random | module random | None
        Generador aleatorio. Si None, usa el módulo random por defecto.

    Retorna
    -------
    list[list[int]]
        Nueva matriz 10x10 con `n_pix` píxeles invertidos (0 <-> 1).
    """
    if rng is None:
        rng = random

    aux = copy.deepcopy(patron)
    if n_pix is None:
        n_pix = rng.randint(1, 30)

    n_pix = int(max(1, min(30, n_pix)))  # limitar a [1, 30]
    indices = rng.sample(range(100), k=n_pix)  # posiciones únicas 0..99

    for idx in indices:
        x, y = divmod(idx, 10)
        aux[x][y] = 1 - aux[x][y]  # flip 0<->1

    return aux


# =========================
#  Generación del dataset
# =========================

def generar_dataset_balanceado(
    tam: int,
    proporcion_distorsion: float,
    porcentaje_validacion: float = 0.0,
    porcentaje_test: float = 0.0,
    seed: int | None = None
):
    """
    Genera un dataset balanceado por clase ('b','d','f') con distorsión controlada,
    y lo divide opcionalmente en entrenamiento/validación/test con representatividad estratificada.

    Lógica principal:
    - Se reparte `tam` entre las 3 clases de la forma más uniforme posible (p.ej. 100 -> [34,33,33]).
    - En cada clase, se calcula cuántos serán distorsionados: round(total_clase * proporcion_distorsion).
    - Los distorsionados se asignan UNIFORMEMENTE a niveles de 1..30 píxeles (se repiten los ciclos si hace falta).
    - Se mezclan todos los ejemplos globalmente.
    - Si porcentaje_validacion > 0 o porcentaje_test > 0:
        * Se realiza una estratificación por (clase, nivel), donde nivel=0 representa patrones puros.
        * Primero se extrae el conjunto de validación del dataset completo.
        * Luego se extrae el conjunto de test de los ejemplos restantes.
        * El resto queda como conjunto de entrenamiento.
        * Ambos conjuntos (validación y test) mantienen la proporción relativa del dataset original.

    Parámetros
    ----------
    tam : int
        Cantidad total de ejemplos a generar.
    proporcion_distorsion : float
        Proporción de distorsionados por clase (0..1). Ej.: 0.9 => 90% distorsionados.
    porcentaje_validacion : float
        Proporción del dataset a asignar a validación (0..1). Ej.: 0.2 => 20% validación.
    porcentaje_test : float
        Proporción del dataset a asignar a test (0..1). Ej.: 0.1 => 10% test.
    seed : int | None
        Semilla para reproducibilidad.

    Retorna
    -------
    X_train : np.ndarray, shape (N_train, 100)
        Entradas de entrenamiento (patrones 10x10 aplanados a 100).
    Y_train : np.ndarray, shape (N_train, 3)
        Etiquetas one-hot de entrenamiento (b=[1,0,0], d=[0,1,0], f=[0,0,1]).
    niveles_train : np.ndarray, shape (N_train,)
        Nivel de distorsión por ejemplo: 0 si es puro, 1..30 si se flippearon tantos píxeles.
    X_val : np.ndarray, shape (N_val, 100)
        Entradas de validación, si porcentaje_validacion>0; vacío en caso contrario.
    Y_val : np.ndarray, shape (N_val, 3)
        Etiquetas one-hot de validación.
    niveles_val : np.ndarray, shape (N_val,)
        Niveles de distorsión de validación.
    X_test : np.ndarray, shape (N_test, 100)
        Entradas de test, si porcentaje_test>0; vacío en caso contrario.
    Y_test : np.ndarray, shape (N_test, 3)
        Etiquetas one-hot de test.
    niveles_test : np.ndarray, shape (N_test,)
        Niveles de distorsión de test.
    resumen : dict
        Información por clase: totales, puros, distorsionados y conteo por nivel 1..30.

    Raises
    ------
    ValueError
        Si porcentaje_validacion + porcentaje_test >= 1.0
    """
    # Validación de parámetros
    if porcentaje_validacion + porcentaje_test >= 1.0:
        raise ValueError(
            f"La suma de porcentaje_validacion ({porcentaje_validacion}) y "
            f"porcentaje_test ({porcentaje_test}) debe ser menor a 1.0. "
            f"Suma actual: {porcentaje_validacion + porcentaje_test}"
        )

    rng = random.Random(seed)

    # Diccionario de etiquetas one-hot
    etiquetas_onehot = {
        'b': np.array([1, 0, 0]),
        'd': np.array([0, 1, 0]),
        'f': np.array([0, 0, 1])
    }

    clases = len(patrones_base)
    conteo_por_clase = [tam // clases] * clases
    for i in range(tam % clases):
        conteo_por_clase[i] += 1

    dataset_total = []
    resumen = {}

    # ======================================================
    # 1. Generación de patrones por clase
    # ======================================================
    for i in range(clases):
        patron_base, etiqueta = patrones_base[i]
        total = conteo_por_clase[i]
        n_dist = int(round(total * proporcion_distorsion))
        n_puros = total - n_dist

        # --- Patrones puros ---
        for _ in range(n_puros):
            dataset_total.append((
                np.array(patron_base).flatten(),
                etiquetas_onehot[etiqueta],
                etiqueta,
                0  # nivel=0 → puro
            ))

        # --- Patrones distorsionados ---
        niveles_posibles = list(range(1, 31))
        repeticiones = n_dist // 30
        sobrantes = n_dist % 30

        niveles_asignados = []
        for _ in range(repeticiones):
            niveles_asignados.extend(niveles_posibles)
        niveles_asignados.extend(niveles_posibles[:sobrantes])
        rng.shuffle(niveles_asignados)

        hist = {lvl: 0 for lvl in range(1, 31)}

        for n_pix in niveles_asignados:
            patron_dist = distorsionar_patron(patron_base, n_pix=n_pix, rng=rng)
            dataset_total.append((
                np.array(patron_dist).flatten(),
                etiquetas_onehot[etiqueta],
                etiqueta,
                n_pix
            ))
            hist[n_pix] += 1

        resumen[etiqueta] = {
            'total': total,
            'puros': n_puros,
            'distorsionados': n_dist,
            'dist_por_nivel_1a30': hist
        }

    rng.shuffle(dataset_total)

    # ======================================================
    # 2. División entrenamiento / validación / test representativa
    # ======================================================
    if porcentaje_validacion > 0 or porcentaje_test > 0:
        # Agrupar ejemplos por (clase, nivel) para estratificación
        grupos = defaultdict(list)
        for idx, (x, y, et, lvl) in enumerate(dataset_total):
            grupos[(et, lvl)].append(idx)

        # Calcular proporciones de cada grupo respecto al total
        proporciones = {}
        for key, indices in grupos.items():
            proporciones[key] = len(indices) / len(dataset_total)

        # --------------------------------------------------------
        # 2.1. Extraer conjunto de VALIDACIÓN del dataset completo
        # --------------------------------------------------------
        val_indices = set()
        if porcentaje_validacion > 0:
            n_val_objetivo = int(round(len(dataset_total) * porcentaje_validacion))
            asignados_val = 0
            grupos_ordenados = sorted(grupos.items(), key=lambda x: len(x[1]), reverse=True)

            for key, indices in grupos_ordenados:
                if asignados_val < n_val_objetivo:
                    # Calcular cuántos deben ir de este grupo a validación
                    n_val_grupo = max(1, int(round(proporciones[key] * n_val_objetivo)))
                    # No exceder el tamaño del grupo ni el objetivo restante
                    n_val_grupo = min(n_val_grupo, len(indices), n_val_objetivo - asignados_val)

                    if n_val_grupo > 0:
                        val_indices.update(rng.sample(indices, n_val_grupo))
                        asignados_val += n_val_grupo

        # --------------------------------------------------------
        # 2.2. Extraer conjunto de TEST de los ejemplos restantes
        # --------------------------------------------------------
        test_indices = set()
        if porcentaje_test > 0:
            # Índices disponibles después de extraer validación
            indices_disponibles = [i for i in range(len(dataset_total)) if i not in val_indices]
            
            # Reagrupar los ejemplos restantes por (clase, nivel)
            grupos_restantes = defaultdict(list)
            for idx in indices_disponibles:
                x, y, et, lvl = dataset_total[idx]
                grupos_restantes[(et, lvl)].append(idx)

            # Calcular proporciones de cada grupo respecto al total original
            # (mantenemos las proporciones originales para que test sea representativo del dataset completo)
            n_test_objetivo = int(round(len(dataset_total) * porcentaje_test))
            asignados_test = 0
            grupos_ordenados = sorted(grupos_restantes.items(), key=lambda x: len(x[1]), reverse=True)

            for key, indices in grupos_ordenados:
                if asignados_test < n_test_objetivo:
                    # Calcular cuántos deben ir de este grupo a test (según proporción original)
                    n_test_grupo = max(1, int(round(proporciones[key] * n_test_objetivo)))
                    # No exceder el tamaño del grupo ni el objetivo restante
                    n_test_grupo = min(n_test_grupo, len(indices), n_test_objetivo - asignados_test)

                    if n_test_grupo > 0:
                        test_indices.update(rng.sample(indices, n_test_grupo))
                        asignados_test += n_test_grupo

        # --------------------------------------------------------
        # 2.3. Separar en los tres conjuntos
        # --------------------------------------------------------
        train_set = [dataset_total[i] for i in range(len(dataset_total)) 
                     if i not in val_indices and i not in test_indices]
        val_set = [dataset_total[i] for i in val_indices]
        test_set = [dataset_total[i] for i in test_indices]

    else:
        train_set = dataset_total
        val_set = []
        test_set = []

    # ======================================================
    # 3. Conversión a arreglos NumPy
    # ======================================================
    def to_arrays(data):
        """Convierte lista de tuplas [(X, Y, clase, nivel)] a arrays NumPy."""
        if not data:
            return np.empty((0, 100)), np.empty((0, 3)), np.empty((0,), dtype=int)
        X = np.stack([m[0] for m in data])
        Y = np.stack([m[1] for m in data])
        niveles = np.array([m[3] for m in data], dtype=int)
        return X, Y, niveles

    X_train, Y_train, niveles_train = to_arrays(train_set)
    X_val, Y_val, niveles_val = to_arrays(val_set)
    X_test, Y_test, niveles_test = to_arrays(test_set)

    # ======================================================
    # 4. Retorno final
    # ======================================================
    return X_train, Y_train, niveles_train, X_val, Y_val, niveles_val, X_test, Y_test, niveles_test, resumen


# =========================
#  Guardar / Cargar .npz
# =========================

def save_dataset_npz(path: str,
                     X_train: np.ndarray, Y_train: np.ndarray, niveles_train: np.ndarray,
                     X_val: np.ndarray, Y_val: np.ndarray, niveles_val: np.ndarray,
                     X_test: np.ndarray, Y_test: np.ndarray, niveles_test: np.ndarray):
    """
    Guarda los conjuntos de entrenamiento, validación y test en un único archivo .npz (comprimido).

    Parámetros
    ----------
    path : str
        Ruta de salida, p.ej. 'dataset_mlp.npz'.
    X_train, Y_train, niveles_train : np.ndarray
        Arrays de entrenamiento.
    X_val, Y_val, niveles_val : np.ndarray
        Arrays de validación.
    X_test, Y_test, niveles_test : np.ndarray
        Arrays de test.
    """
    np.savez_compressed(
        path,
        X_train=X_train,
        Y_train=Y_train,
        niveles_train=niveles_train,
        X_val=X_val,
        Y_val=Y_val,
        niveles_val=niveles_val,
        X_test=X_test,
        Y_test=Y_test,
        niveles_test=niveles_test
    )


def load_dataset_npz(path: str):
    """
    Carga un archivo .npz previamente guardado con `save_dataset_npz` y devuelve los arrays
    en el mismo orden, listos para asignarse a variables con los mismos nombres.

    Parámetros
    ----------
    path : str
        Ruta del archivo .npz (p.ej. 'dataset_mlp.npz').

    Retorna
    -------
    X_train, Y_train, niveles_train, X_val, Y_val, niveles_val, X_test, Y_test, niveles_test : np.ndarray
        Arrays NumPy en ese orden.
    """
    data = np.load(path)
    return (
        data["X_train"],
        data["Y_train"],
        data["niveles_train"],
        data["X_val"],
        data["Y_val"],
        data["niveles_val"],
        data["X_test"],
        data["Y_test"],
        data["niveles_test"],
    )


# ====================================================
#  Análisis y visualización de resumen
# ====================================================

def analizar_conjunto(Y, niveles):
    """Devuelve contadores de clases, puros/distorsionados y niveles."""
    clases_idx = np.argmax(Y, axis=1)
    letras = np.array(['b', 'd', 'f'])[clases_idx]
    conteo_clases = Counter(letras)
    puros = int(np.sum(niveles == 0))
    dist = int(np.sum(niveles > 0))
    niveles_dist = Counter(niveles[niveles > 0])
    return conteo_clases, puros, dist, niveles_dist


def resumen_dataframe(Y, niveles):
    """
    Construye un DataFrame con la cantidad de ejemplos por clase y nivel de distorsión.

    Ejemplo de columnas:
        clase | nivel | cantidad

    Donde 'nivel=0' indica patrones puros (sin distorsión).
    """
    clases_idx = np.argmax(Y, axis=1)
    letras = np.array(['b', 'd', 'f'])[clases_idx]
    data = pd.DataFrame({"clase": letras, "nivel": niveles})
    df = data.groupby(["clase", "nivel"]).size().reset_index(name="cantidad")
    return df.sort_values(["clase", "nivel"]).reset_index(drop=True)

def generar_datasets(tamanios, validacion, test = 0.1):
    """
    Genera datasets completos, resultan de la combinación de los elementos del parámetro tamaio (de los datasets) y 
    los elementos del parámettro validación.
    A medida que genera un dataset determinado lo almacena como archivo .npz

    """
    for i in range(len(tamanios)):
        for j in range(len(validacion)):
            X_train, Y_train, niv_train, X_val, Y_val, niv_val, X_test, Y_test, niv_test, resumen = generar_dataset_balanceado(
            tam=tamanios[i], proporcion_distorsion=0.9, porcentaje_validacion=validacion[j], porcentaje_test=test, seed=17
            )
            nombreDataset = "dataset_"+str(tamanios[i])+"_val"+str(int(validacion[j]*100))+".npz"
            save_dataset_npz(nombreDataset, X_train, Y_train, niv_train, X_val, Y_val, niv_val, X_test, Y_test, niv_test)
            


# ====================================================
#  Ejemplo de uso
# ====================================================

if __name__ == "__main__":
    generar_datasets([100, 500, 1000],[0.1, 0.2, 0.3])

    # Generar dataset con entrenamiento, validación y test
    X_train, Y_train, niv_train, X_val, Y_val, niv_val, X_test, Y_test, niv_test, resumen = generar_dataset_balanceado(
        tam=1000, proporcion_distorsion=0.9, porcentaje_validacion=0.1, porcentaje_test=0.1, seed=68
    )

    print(f"Entrenamiento: {len(X_train)} ejemplos | Validación: {len(X_val)} ejemplos | Test: {len(X_test)} ejemplos")
    print(f"Total: {len(X_train) + len(X_val) + len(X_test)} ejemplos\n")

    # Guardar a archivo
    # Ruta absoluta de la carpeta donde está este script
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Nombre final del archivo
    output_path = os.path.join(script_dir, "dataset_1000.npz")

    # Guardar dataset en la misma carpeta del script
    save_dataset_npz(output_path, X_train, Y_train, niv_train, X_val, Y_val, niv_val, X_test, Y_test, niv_test)
    print("✅ Dataset guardado en 'dataset_100.npz'")

    # Cargar desde archivo
    X_train, Y_train, niv_train, X_val, Y_val, niv_val, X_test, Y_test, niv_test = load_dataset_npz(output_path)
    print("✅ Dataset cargado nuevamente desde archivo\n")

    # Mostrar resumen detallado de los tres conjuntos
    with pd.option_context('display.max_rows', None,
                        'display.max_columns', None,
                        'display.width', None,
                        'display.max_colwidth', None):
        print("=" * 50)
        print("DISTRIBUCIÓN ENTRENAMIENTO")
        print("=" * 50)
        print(resumen_dataframe(Y_train, niv_train), "\n")

        print("=" * 50)
        print("DISTRIBUCIÓN VALIDACIÓN")
        print("=" * 50)
        print(resumen_dataframe(Y_val, niv_val), "\n")

        print("=" * 50)
        print("DISTRIBUCIÓN TEST")
        print("=" * 50)
        print(resumen_dataframe(Y_test, niv_test))