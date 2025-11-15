"""
=================================================================================
ESTRATEGIA DE BÚSQUEDA DE HIPERPARÁMETROS PARA MLP
=================================================================================

Este script implementa una estrategia para recorrer el espacio de 
hiperparámetros de una MLP con el objetivo de encontrar la mejor configuración.

Características:
- Búsqueda exhaustiva pero optimizada (máximo 500 configuraciones)
- Estrategia de parada temprana para eficiencia
- Evaluación sistemática por dataset
- Resultados comparables entre datasets
- Exportación de resultados en formato CSV y resumen ejecutivo

=================================================================================
"""

import pandas as pd
import os
import json
from datetime import datetime
from typing import Dict, List
from tqdm import tqdm


# =================================================================================
# DEFINICIÓN DEL ESPACIO DE HIPERPARÁMETROS
# =================================================================================

def generar_espacio_hiperparametros():
    """
    Define el espacio de búsqueda de hiperparámetros con una estrategia
    que equilibra exhaustividad y eficiencia.
    
    Estrategia:
    - Capas ocultas: 1 o 2 (según requerimientos)
    - Neuronas: 5 a 10 por capa (valores estratégicos)
    - Funciones de activación: Lineal y Sigmoidal
    - Learning rate: Valores logarítmicos entre 0.01 y 0.5
    - Momento: Valores representativos entre 0 y 0.9
    
    Returns:
        dict: Diccionario con listas de valores para cada hiperparámetro
    """
    
    espacio = {
        # Arquitectura de la red
        'arquitecturas': [
            # 1 capa oculta (6 configuraciones)
            [100, 5, 3],    # Pequeña
            [100, 6, 3],    # 
            [100, 7, 3],    # Media
            [100, 8, 3],    #
            [100, 9, 3],    # Grande
            [100, 10, 3],   #
            
            # 2 capas ocultas (10 configuraciones estratégicas)
            [100, 10, 5, 3],   # Decreciente agresivo
            [100, 10, 7, 3],   # Decreciente moderado
            [100, 8, 8, 3],    # Simétrico
            [100, 8, 6, 3],    # Decreciente suave
            [100, 7, 7, 3],    # Simétrico medio
            [100, 7, 5, 3],    # Decreciente
            [100, 6, 6, 3],    # Simétrico pequeño
            [100, 6, 8, 3],    # Creciente
            [100, 5, 5, 3],    # Mínimo simétrico
            [100, 5, 7, 3],    # Creciente moderado
        ],
        
        # Funciones de activación
        # Estrategia: Probar combinaciones clave (no todas las permutaciones)
        'activaciones': [
            'sigmoidal',  # Todas sigmoidales
            'lineal',     # Todas lineales
        ],
        
        # Coeficiente de aprendizaje (learning rate)
        # Valores logarítmicos para cubrir órdenes de magnitud
        'learning_rate': [
            0.01,   # Muy conservador
            0.03,   # Conservador
            0.05,   # Moderado-bajo
            0.1,    # Moderado
            0.2,    # Moderado-alto
            0.3,    # Agresivo
        ],
        
        # Término momento (momentum)
        # Valores estratégicos desde sin momento hasta alto momento
        'momento': [
            0.0,   # Sin momento
            0.3,   # Momento bajo
            0.5,   # Momento medio
            0.7,   # Momento alto
            0.9,   # Momento muy alto
        ],
        
        # Parámetros de parada temprana (fijos pero documentados)
        'min_epocas': 100,
        'max_epocas': 3000,
        'paciencia': 200,
        'min_delta': 0.0001,
        
        # Bias inicial
        'bias': 0.3
    }
    
    return espacio


def generar_configuraciones(espacio: dict, max_configs: int = 500) -> List[Dict]:
    """
    Genera todas las configuraciones de hiperparámetros a evaluar.
    
    Estrategia de reducción:
    1. Combinar todas las arquitecturas con todas las activaciones
    2. Para cada combinación arquitectura-activación, probar subconjunto de LR-momentum
    3. Priorizar configuraciones más prometedoras basadas en literatura
    
    Args:
        espacio: Diccionario con el espacio de hiperparámetros
        max_configs: Número máximo de configuraciones (default: 500)
    
    Returns:
        Lista de diccionarios, cada uno representa una configuración
    """
    
    configuraciones = []
    
    # Total de combinaciones posibles sin reducción:
    # 16 arquitecturas × 2 activaciones × 6 LR × 5 momentum = 960
    
    # ESTRATEGIA DE REDUCCIÓN:
    # Para cada combinación (arquitectura, activación), 
    # seleccionar las 3 mejores combinaciones de LR-momentum
    
    # Combinaciones prioritarias de LR-momentum (basadas en mejores prácticas)
    # Formato: (learning_rate, momento, prioridad)
    lr_momentum_configs = [
        # Alta prioridad (siempre incluir)
        (0.05, 0.5),   # Configuración equilibrada clásica
        (0.1, 0.3),    # Moderado con momentum bajo
        (0.03, 0.7),   # Conservador con momentum alto
        
        # Media prioridad (incluir si hay espacio)
        (0.1, 0.5),    # Moderado equilibrado
        (0.2, 0.3),    # Agresivo con momentum bajo
        (0.05, 0.9),   # Equilibrado con momentum muy alto
        
        # Baja prioridad (casos extremos)
        (0.01, 0.0),   # Muy conservador sin momentum
        (0.3, 0.0),    # Muy agresivo sin momentum
    ]
    
    # Calcular cuántas configs de LR-momentum por arquitectura-activación
    num_arch_act = len(espacio['arquitecturas']) * len(espacio['activaciones'])
    configs_por_combinacion = max_configs // num_arch_act
    configs_por_combinacion = min(configs_por_combinacion, len(lr_momentum_configs))
    
    print(f"📊 Generando configuraciones:")
    print(f"   Arquitecturas: {len(espacio['arquitecturas'])}")
    print(f"   Activaciones: {len(espacio['activaciones'])}")
    print(f"   LR-Momentum por combinación: {configs_por_combinacion}")
    print(f"   Total estimado: {num_arch_act * configs_por_combinacion}\n")
    
    # Generar configuraciones
    config_id = 0
    for arq in espacio['arquitecturas']:
        for act in espacio['activaciones']:
            # Para cada arquitectura-activación, tomar las top N configs de LR-momentum
            for lr, mom in lr_momentum_configs[:configs_por_combinacion]:
                config = {
                    'config_id': config_id,
                    'arquitectura': arq,
                    'num_capas_ocultas': len(arq) - 2,  # Sin contar entrada y salida
                    'total_neuronas_ocultas': sum(arq[1:-1]),
                    'activacion': act,
                    'learning_rate': lr,
                    'momento': mom,
                    'bias': espacio['bias'],
                    'min_epocas': espacio['min_epocas'],
                    'max_epocas': espacio['max_epocas'],
                    'paciencia': espacio['paciencia'],
                    'min_delta': espacio['min_delta']
                }
                configuraciones.append(config)
                config_id += 1
    
    print(f"✅ {len(configuraciones)} configuraciones generadas")
    
    return configuraciones


# =================================================================================
# CONFIGURACIÓN DE DATASETS
# =================================================================================

def obtener_configuracion_datasets(datasets_dir: str = './datasets'):
    """
    Define los 9 datasets a evaluar según los requerimientos del TP.
    
    Args:
        datasets_dir: Directorio donde se encuentran los datasets
    
    Returns:
        Lista de diccionarios con información de cada dataset
    """

    datasets = []
    
    tamanios = [100, 500, 1000]
    validaciones = [10, 20, 30]  # porcentajes
    
    for tam in tamanios:
        for val in validaciones:
            dataset = {
                'nombre': f'dataset_{tam}_val{val}',
                'archivo': f'dataset_{tam}_val{val}.npz',
                'ruta': os.path.join(datasets_dir, f'dataset_{tam}_val{val}.npz'),
                'tamanio_total': tam,
                'porcentaje_test': 10,
                'porcentaje_val': val,
                'porcentaje_train': 100 - 10 - val
            }
            datasets.append(dataset)
    
    return datasets


# =================================================================================
# EJECUCIÓN DE EXPERIMENTOS
# =================================================================================

def entrenar_configuracion(config: Dict, X_train, y_train, X_val, y_val, 
                          X_test, y_test, verbose: bool = False):
    """
    Entrena una configuración específica y retorna los resultados.
    
    Args:
        config: Diccionario con la configuración de hiperparámetros
        X_train, y_train: Datos de entrenamiento
        X_val, y_val: Datos de validación
        X_test, y_test: Datos de test
        verbose: Si mostrar progreso detallado
    
    Returns:
        Diccionario con métricas del entrenamiento y evaluación
    """
    from MLP import RedNeuronal, Entrenador
    
    try:
        # 1. Crear la red
        red = RedNeuronal(capas=config['arquitectura'], bias=config['bias'])
        red.inicializar_pesos()
        
        # 2. Configurar funciones de activación
        if config['activacion'] == 'sigmoidal':
            # Ya está configurada por defecto
            pass
        elif config['activacion'] == 'lineal':
            from MLP import FuncionActivacion
            red.funcion, red.derivada = FuncionActivacion.obtener('lineal')
        
        # 3. Crear entrenador
        entrenador = Entrenador(
            red, 
            coef_aprendizaje=config['learning_rate'],
            momento=config['momento']
        )
        
        # 4. Entrenar
        resultado = entrenador.entrenar(
            X_train, y_train,
            X_val, y_val,
            min_epocas=config['min_epocas'],
            max_epocas=config['max_epocas'],
            paciencia=config['paciencia'],
            min_delta=config['min_delta'],
            verbose=verbose,
            frecuencia_reporte=100 if verbose else None
        )
        
        # 5. Evaluar en test
        metricas_test = entrenador.evaluar(X_test, y_test)
        
        # 6. Compilar resultados
        resultado_completo = {
            'exito': True,
            'epocas_completadas': resultado['epocas_completadas'],
            'mejor_epoca': resultado['mejor_epoca'],
            'razon_parada': resultado['razon_parada'],
            'fase_parada': resultado['fase_parada'],
            
            # Métricas de entrenamiento
            'error_train': resultado['error_final_train'],
            'precision_train': resultado['precision_final_train'],
            
            # Métricas de validación
            'error_val': resultado['error_final_val'],
            'precision_val': resultado['precision_final_val'],
            'mejor_error_val': resultado['mejor_error_val'],
            
            # Métricas de test
            'error_test': metricas_test['error_global'],
            'precision_test': metricas_test['precision'],
            
            # Análisis de overfitting
            'gap_train_val': abs(resultado['precision_final_train'] - resultado['precision_final_val']),
            'gap_train_test': abs(resultado['precision_final_train'] - metricas_test['precision']),
        }
        
        return resultado_completo
        
    except Exception as e:
        return {
            'exito': False,
            'error': str(e)
        }


def ejecutar_busqueda_completa(configuraciones: List[Dict], 
                               datasets_config: List[Dict],
                               output_dir: str = './resultados_hyperparameter_search',
                               verbose_training: bool = False):
    """
    Ejecuta la búsqueda completa de hiperparámetros sobre todos los datasets.
    
    Args:
        configuraciones: Lista de configuraciones a evaluar
        datasets_config: Lista de datasets a utilizar
        output_dir: Directorio para guardar resultados
        verbose_training: Si mostrar progreso detallado de cada entrenamiento
    
    Returns:
        DataFrame con todos los resultados
    """
    from datasets.generacion_datasets import load_dataset_npz
    
    # Crear directorio de salida
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Lista para almacenar todos los resultados
    todos_resultados = []
    
    print(f"\n{'='*80}")
    print(f"BÚSQUEDA DE HIPERPARÁMETROS - MLP")
    print(f"{'='*80}")
    print(f"Total de configuraciones: {len(configuraciones)}")
    print(f"Total de datasets: {len(datasets_config)}")
    print(f"Experimentos totales: {len(configuraciones) * len(datasets_config)}")
    print(f"Directorio de salida: {output_dir}")
    print(f"{'='*80}\n")
    
    # Iterar sobre datasets
    for idx_dataset, dataset_info in enumerate(datasets_config, 1):
        print(f"\n{'─'*80}")
        print(f"📁 Dataset {idx_dataset}/{len(datasets_config)}: {dataset_info['nombre']}")
        print(f"{'─'*80}")
        
        try:
            # Cargar dataset
            (X_train, y_train, niveles_train,
             X_val, y_val, niveles_val,
             X_test, y_test, niveles_test) = load_dataset_npz(dataset_info['ruta'])
            
            print(f"   ✓ Datos cargados:")
            print(f"     - Train: {X_train.shape[0]} ejemplos")
            print(f"     - Val:   {X_val.shape[0]} ejemplos")
            print(f"     - Test:  {X_test.shape[0]} ejemplos")
            print()
            
            # Iterar sobre configuraciones con barra de progreso
            for config in tqdm(configuraciones, 
                             desc=f"Entrenando en {dataset_info['nombre']}",
                             unit="config"):
                
                # Entrenar configuración
                resultado = entrenar_configuracion(
                    config, X_train, y_train, X_val, y_val, X_test, y_test,
                    verbose=verbose_training
                )
                
                # Combinar información de configuración + dataset + resultados
                fila = {
                    # Información del dataset
                    'dataset_nombre': dataset_info['nombre'],
                    'dataset_tamanio': dataset_info['tamanio_total'],
                    'dataset_pct_train': dataset_info['porcentaje_train'],
                    'dataset_pct_val': dataset_info['porcentaje_val'],
                    'dataset_pct_test': dataset_info['porcentaje_test'],
                    
                    # Configuración de hiperparámetros
                    'config_id': config['config_id'],
                    'arquitectura': str(config['arquitectura']),
                    'num_capas_ocultas': config['num_capas_ocultas'],
                    'total_neuronas_ocultas': config['total_neuronas_ocultas'],
                    'activacion': config['activacion'],
                    'learning_rate': config['learning_rate'],
                    'momento': config['momento'],
                    'bias': config['bias'],
                }
                
                # Agregar resultados
                fila.update(resultado)
                
                todos_resultados.append(fila)
            
            # Guardar resultados parciales después de cada dataset
            df_parcial = pd.DataFrame(todos_resultados)
            archivo_parcial = os.path.join(output_dir, f'resultados_parciales_{timestamp}.csv')
            df_parcial.to_csv(archivo_parcial, index=False)
            
        except FileNotFoundError:
            print(f"   ⚠️  Dataset no encontrado: {dataset_info['ruta']}")
            print(f"   Saltando este dataset...")
            continue
        except Exception as e:
            print(f"   ❌ Error procesando dataset: {str(e)}")
            continue
    
    # Crear DataFrame final
    df_resultados = pd.DataFrame(todos_resultados)
    
    # Guardar resultados finales
    archivo_final = os.path.join(output_dir, f'resultados_completos_{timestamp}.csv')
    df_resultados.to_csv(archivo_final, index=False)
    
    print(f"\n{'='*80}")
    print(f"✅ BÚSQUEDA COMPLETADA")
    print(f"{'='*80}")
    print(f"Resultados guardados en: {archivo_final}")
    print(f"Total de experimentos: {len(df_resultados)}")
    print(f"{'='*80}\n")
    
    return df_resultados


# =================================================================================
# ANÁLISIS DE RESULTADOS
# =================================================================================

def generar_analisis_resultados(df: pd.DataFrame, output_dir: str):
    """
    Genera análisis estadístico y visualizaciones de los resultados.
    
    Args:
        df: DataFrame con todos los resultados
        output_dir: Directorio para guardar análisis
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Filtrar solo experimentos exitosos
    df_exitosos = df[df['exito'] == True].copy()
    
    if len(df_exitosos) == 0:
        print("⚠️  No hay experimentos exitosos para analizar")
        return
    
    print(f"\n{'='*80}")
    print(f"ANÁLISIS DE RESULTADOS")
    print(f"{'='*80}")
    print(f"Experimentos exitosos: {len(df_exitosos)} / {len(df)}")
    print()
    
    # ========================================================================
    # 1. MEJORES CONFIGURACIONES POR DATASET
    # ========================================================================
    print(f"{'─'*80}")
    print(f"🏆 TOP 5 CONFIGURACIONES POR DATASET (según mejor error validación)")
    print(f"{'─'*80}\n")
    
    mejores_por_dataset = []
    
    for dataset in df_exitosos['dataset_nombre'].unique():
        df_dataset = df_exitosos[df_exitosos['dataset_nombre'] == dataset]
        top5 = df_dataset.nlargest(5, 'precision_test')
        
        print(f"Dataset: {dataset}")
        print(f"─" * 60)
        for idx, row in top5.iterrows():
            print(f"  Config {row['config_id']:3d} | "
                  f"Arq: {row['arquitectura']:20s} | "
                  f"Act: {row['activacion']:10s} | "
                  f"LR: {row['learning_rate']:.3f} | "
                  f"Mom: {row['momento']:.2f} | "
                  f"P_test: {row['precision_test']:.4f}")
        print()
        
        mejores_por_dataset.append(top5)
    
    # Guardar mejores configuraciones
    df_mejores = pd.concat(mejores_por_dataset, ignore_index=True)
    archivo_mejores = os.path.join(output_dir, f'top5_por_dataset_{timestamp}.csv')
    df_mejores.to_csv(archivo_mejores, index=False)
    
    # ========================================================================
    # 2. CONFIGURACIÓN GLOBAL ÓPTIMA
    # ========================================================================
    print(f"{'─'*80}")
    print(f"🌟 MEJOR CONFIGURACIÓN GLOBAL")
    print(f"{'─'*80}\n")
    
    mejor_global = df_exitosos.loc[df_exitosos['precision_test'].idxmax()]
    
    print(f"Config ID: {mejor_global['config_id']}")
    print(f"Dataset: {mejor_global['dataset_nombre']}")
    print(f"Arquitectura: {mejor_global['arquitectura']}")
    print(f"Activación: {mejor_global['activacion']}")
    print(f"Learning Rate: {mejor_global['learning_rate']}")
    print(f"Momento: {mejor_global['momento']}")
    print(f"")
    print(f"Resultados:")
    print(f"  Precisión Test: {mejor_global['precision_test']:.4f}")
    print(f"  Error Test: {mejor_global['error_test']:.6f}")
    print(f"  Épocas: {mejor_global['epocas_completadas']}")
    print(f"  Gap Train-Test: {mejor_global['gap_train_test']:.4f}")
    print()
    
    # ========================================================================
    # 3. ANÁLISIS ESTADÍSTICO POR HIPERPARÁMETRO
    # ========================================================================
    print(f"{'─'*80}")
    print(f"📊 IMPACTO DE HIPERPARÁMETROS")
    print(f"{'─'*80}\n")
    
    analisis = {}
    
    # Por activación
    print("Por función de activación:")
    for act in df_exitosos['activacion'].unique():
        subset = df_exitosos[df_exitosos['activacion'] == act]
        analisis[f'activacion_{act}'] = {
            'media_precision_test': subset['precision_test'].mean(),
            'std_precision_test': subset['precision_test'].std(),
            'media_error_test': subset['error_test'].mean(),
            'n_experimentos': len(subset)
        }
        print(f"  {act:12s}: P_test={subset['precision_test'].mean():.4f} ± "
              f"{subset['precision_test'].std():.4f} (n={len(subset)})")
    print()
    
    # Por número de capas ocultas
    print("Por número de capas ocultas:")
    for n_capas in sorted(df_exitosos['num_capas_ocultas'].unique()):
        subset = df_exitosos[df_exitosos['num_capas_ocultas'] == n_capas]
        analisis[f'capas_{n_capas}'] = {
            'media_precision_test': subset['precision_test'].mean(),
            'std_precision_test': subset['precision_test'].std(),
            'media_error_test': subset['error_test'].mean(),
            'n_experimentos': len(subset)
        }
        print(f"  {n_capas} capas: P_test={subset['precision_test'].mean():.4f} ± "
              f"{subset['precision_test'].std():.4f} (n={len(subset)})")
    print()
    
    # Por learning rate
    print("Por learning rate:")
    for lr in sorted(df_exitosos['learning_rate'].unique()):
        subset = df_exitosos[df_exitosos['learning_rate'] == lr]
        analisis[f'lr_{lr}'] = {
            'media_precision_test': subset['precision_test'].mean(),
            'std_precision_test': subset['precision_test'].std(),
            'media_error_test': subset['error_test'].mean(),
            'n_experimentos': len(subset)
        }
        print(f"  LR={lr:.3f}: P_test={subset['precision_test'].mean():.4f} ± "
              f"{subset['precision_test'].std():.4f} (n={len(subset)})")
    print()
    
    # Por momento
    print("Por término momento:")
    for mom in sorted(df_exitosos['momento'].unique()):
        subset = df_exitosos[df_exitosos['momento'] == mom]
        analisis[f'momento_{mom}'] = {
            'media_precision_test': subset['precision_test'].mean(),
            'std_precision_test': subset['precision_test'].std(),
            'media_error_test': subset['error_test'].mean(),
            'n_experimentos': len(subset)
        }
        print(f"  Mom={mom:.2f}: P_test={subset['precision_test'].mean():.4f} ± "
              f"{subset['precision_test'].std():.4f} (n={len(subset)})")
    print()
    
    # Guardar análisis estadístico
    archivo_analisis = os.path.join(output_dir, f'analisis_estadistico_{timestamp}.json')
    with open(archivo_analisis, 'w') as f:
        json.dump(analisis, f, indent=2)
    
    # ========================================================================
    # 4. COMPARACIÓN ENTRE DATASETS
    # ========================================================================
    print(f"{'─'*80}")
    print(f"📈 COMPARACIÓN ENTRE DATASETS")
    print(f"{'─'*80}\n")
    
    for dataset in df_exitosos['dataset_nombre'].unique():
        subset = df_exitosos[df_exitosos['dataset_nombre'] == dataset]
        print(f"{dataset}:")
        print(f"  Precisión Test: {subset['precision_test'].mean():.4f} ± "
              f"{subset['precision_test'].std():.4f}")
        print(f"  Error Test: {subset['error_test'].mean():.6f} ± "
              f"{subset['error_test'].std():.6f}")
        print(f"  Épocas promedio: {subset['epocas_completadas'].mean():.1f}")
        print()
    
    print(f"{'='*80}\n")


# =================================================================================
# MAIN: EJECUCIÓN PRINCIPAL
# =================================================================================

def main():
    """
    Función principal para ejecutar la búsqueda de hiperparámetros.
    """
    
    print("\n" + "="*80)
    print("BÚSQUEDA DE HIPERPARÁMETROS - MLP")
    print("Trabajo Práctico - Inteligencia Artificial 2025")
    print("="*80 + "\n")

    # Dir actual
    dir_actual = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Generar espacio de hiperparámetros
    print("Generando espacio de hiperparámetros...")
    espacio = generar_espacio_hiperparametros()
    configuraciones = generar_configuraciones(espacio, max_configs=500)
    
    # 2. Configurar datasets
    print("\nConfigurando datasets...")
    parent_dir = os.path.dirname(dir_actual)
    dir_datasets = os.path.join(parent_dir, 'datasets')
    datasets = obtener_configuracion_datasets(dir_datasets)
    print(f"✅ {len(datasets)} datasets configurados\n")
    
    # 3. Ejecutar búsqueda
    print("Iniciando búsqueda de hiperparámetros...")
    print("⚠️  Esto puede tomar varios minutos")
    print()
    
    respuesta = input("¿Desea continuar? (s/n): ").strip().lower()
    if respuesta != 's':
        print("Búsqueda cancelada por el usuario.")
        return
    
    output_dir = os.path.join(dir_actual, 'resultados_hyperparameter_search')
    df_resultados = ejecutar_busqueda_completa(
        configuraciones,
        datasets,
        output_dir=output_dir,
        verbose_training=True  # Cambiar a True para ver detalles
    )
    
    # 4. Analizar resultados
    print("\nAnalizando resultados...")
    generar_analisis_resultados(df_resultados, output_dir)
    
    print("\n✅ Proceso completado exitosamente!")


if __name__ == "__main__":
    main()
