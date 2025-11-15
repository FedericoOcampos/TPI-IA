"""
=================================================================================
BÚSQUEDA DE HIPERPARÁMETROS CON GUARDADO AUTOMÁTICO DE MODELOS
=================================================================================

Guarda automáticamente las top 5 configuraciones por dataset, incluyendo:
- Pesos y biases
- Hiperparámetros
- Historial de entrenamiento completo
- Métricas de evaluación

=================================================================================
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime
from typing import Dict, List, Tuple
from tqdm import tqdm
from pathlib import Path
from entrenamiento.hyperparameter_search import (
    generar_espacio_hiperparametros,
    generar_configuraciones,
    obtener_configuracion_datasets
)
# Importar sistema de persistencia
from entrenamiento.persistencia_modelos import ModeloPersistencia


# =================================================================================
# ENTRENAMIENTO CON GUARDADO DE HISTORIAL
# =================================================================================

def entrenar_configuracion_con_historial(config: Dict, X_train, y_train, X_val, y_val, 
                                         X_test, y_test, verbose: bool = False):
    """
    Entrena una configuración y captura el historial completo época por época.
    
    Args:
        config: Diccionario con la configuración de hiperparámetros
        X_train, y_train: Datos de entrenamiento
        X_val, y_val: Datos de validación
        X_test, y_test: Datos de test
        verbose: Si mostrar progreso detallado
    
    Returns:
        Tupla (resultado, red, entrenador, historial)
    """
    from MLP import RedNeuronal, Entrenador, FuncionActivacion
    
    try:
        # 1. Crear la red
        red = RedNeuronal(capas=config['arquitectura'], bias=config['bias'])
        red.inicializar_pesos()
        
        # 2. Configurar funciones de activación
        if config['activacion'] == 'lineal':
            red.funcion, red.derivada = FuncionActivacion.obtener('lineal')
        
        # 3. Crear entrenador
        entrenador = Entrenador(
            red, 
            coef_aprendizaje=config['learning_rate'],
            momento=config['momento']
        )
        
        # 4. ENTRENAR CON CAPTURA DE HISTORIAL
        # Modificar para capturar historial completo
        historial = {
            'epocas': [],
            'errores_train': [],
            'errores_val': [],
            'precisiones_train': [],
            'precisiones_val': []
        }
        
        # Entrenar y capturar historial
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
        
        # Capturar historial del entrenador si está disponible
        if hasattr(entrenador, 'historial'):
            historial_obj = entrenador.historial
            
            # CONVERSIÓN: Si es objeto HistorialEntrenamiento, convertir a dict
            if hasattr(historial_obj, '__dict__'):
                # Es un objeto, extraer sus atributos
                historial = {
                    'errores_train': historial_obj.errores_entrenamiento if hasattr(historial_obj, 'errores_entrenamiento') else [],
                    'errores_val': historial_obj.errores_validacion if hasattr(historial_obj, 'errores_validacion') else [],
                    'precisiones_train': historial_obj.precisiones_entrenamiento if hasattr(historial_obj, 'precisiones_entrenamiento') else [],
                    'precisiones_val': historial_obj.precisiones_validacion if hasattr(historial_obj, 'precisiones_validacion') else []
                }
            elif isinstance(historial_obj, dict):
                # Ya es un diccionario
                historial = historial_obj
            else:
                # Caso desconocido, crear historial vacío
                historial = {
                    'errores_train': [],
                    'errores_val': [],
                    'precisiones_train': [],
                    'precisiones_val': []
                }
        else:
            # Si no hay historial, crear uno básico con valores finales
            historial = {
                'epocas': list(range(1, resultado['epocas_completadas'] + 1)),
                'errores_train': [resultado['error_final_train']],
                'errores_val': [resultado['error_final_val']],
                'precisiones_train': [resultado['precision_final_train']],
                'precisiones_val': [resultado['precision_final_val']]
            }
        
        # 5. Evaluar en test
        metricas_test = entrenador.evaluar(X_test, y_test)
        
        # 6. Compilar resultados
        resultado_completo = {
            'exito': True,
            'epocas_completadas': resultado['epocas_completadas'],
            'mejor_epoca': resultado['mejor_epoca'],
            'razon_parada': resultado['razon_parada'],
            'fase_parada': resultado['fase_parada'],
            'error_train': resultado['error_final_train'],
            'precision_train': resultado['precision_final_train'],
            'error_val': resultado['error_final_val'],
            'precision_val': resultado['precision_final_val'],
            'mejor_error_val': resultado['mejor_error_val'],
            'error_test': metricas_test['error_global'],
            'precision_test': metricas_test['precision'],
            'gap_train_val': abs(resultado['precision_final_train'] - resultado['precision_final_val']),
            'gap_train_test': abs(resultado['precision_final_train'] - metricas_test['precision']),
        }
        
        return resultado_completo, red, entrenador, historial, metricas_test, resultado
        
    except Exception as e:
        return {
            'exito': False,
            'error': str(e)
        }, None, None, None, None, None


# =================================================================================
# BÚSQUEDA COMPLETA CON GUARDADO DE MODELOS
# =================================================================================

def ejecutar_busqueda_con_guardado(
    configuraciones: List[Dict], 
    datasets_config: List[Dict],
    output_dir: str = './resultados_hyperparameter_search',
    models_dir: str = './modelos_guardados',
    top_n_por_dataset: int = 5,
    verbose_training: bool = False
):
    """
    Ejecuta la búsqueda completa guardando automáticamente los mejores modelos.
    
    Args:
        configuraciones: Lista de configuraciones a evaluar
        datasets_config: Lista de datasets a utilizar
        output_dir: Directorio para resultados CSV/JSON
        models_dir: Directorio para guardar modelos
        top_n_por_dataset: Número de mejores modelos a guardar por dataset
        verbose_training: Si mostrar progreso detallado de cada entrenamiento
    
    Returns:
        DataFrame con todos los resultados
    """
    from datasets.generacion_datasets import load_dataset_npz
    
    # Crear directorios
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Lista para almacenar todos los resultados
    todos_resultados = []
    
    # Diccionario para guardar modelos temporalmente por dataset
    modelos_por_dataset = {}
    
    print(f"\n{'='*80}")
    print(f"BÚSQUEDA CON GUARDADO AUTOMÁTICO DE MODELOS")
    print(f"{'='*80}")
    print(f"Configuraciones: {len(configuraciones)}")
    print(f"Datasets: {len(datasets_config)}")
    print(f"Top N por dataset: {top_n_por_dataset}")
    print(f"Directorio modelos: {models_dir}")
    print(f"{'='*80}\n")
    
    # Iterar sobre datasets
    for idx_dataset, dataset_info in enumerate(datasets_config, 1):
        print(f"\n{'─'*80}")
        print(f"📁 Dataset {idx_dataset}/{len(datasets_config)}: {dataset_info['nombre']}")
        print(f"{'─'*80}")
        
        dataset_nombre = dataset_info['nombre']
        modelos_por_dataset[dataset_nombre] = []
        
        try:
            # Cargar dataset
            (X_train, y_train, niveles_train,
             X_val, y_val, niveles_val,
             X_test, y_test, niveles_test) = load_dataset_npz(dataset_info['ruta'])
            
            print(f"   ✓ Datos cargados: Train={X_train.shape[0]}, "
                  f"Val={X_val.shape[0]}, Test={X_test.shape[0]}")
            print()
            
            # Iterar sobre configuraciones
            for config in tqdm(configuraciones, 
                             desc=f"Entrenando en {dataset_nombre}",
                             unit="config"):
                
                # Entrenar configuración CON HISTORIAL
                (resultado, red, entrenador, historial, 
                 metricas_test, resultado_entrenamiento) = entrenar_configuracion_con_historial(
                    config, X_train, y_train, X_val, y_val, X_test, y_test,
                    verbose=verbose_training
                )
                
                # Combinar información
                fila = {
                    'dataset_nombre': dataset_info['nombre'],
                    'dataset_tamanio': dataset_info['tamanio_total'],
                    'dataset_pct_train': dataset_info['porcentaje_train'],
                    'dataset_pct_val': dataset_info['porcentaje_val'],
                    'dataset_pct_test': dataset_info['porcentaje_test'],
                    'config_id': config['config_id'],
                    'arquitectura': str(config['arquitectura']),
                    'num_capas_ocultas': config['num_capas_ocultas'],
                    'total_neuronas_ocultas': config['total_neuronas_ocultas'],
                    'activacion': config['activacion'],
                    'learning_rate': config['learning_rate'],
                    'momento': config['momento'],
                    'bias': config['bias'],
                }
                fila.update(resultado)
                
                todos_resultados.append(fila)
                
                # Si el entrenamiento fue exitoso, guardar temporalmente
                if resultado['exito'] and red is not None:
                    modelos_por_dataset[dataset_nombre].append({
                        'config': config,
                        'resultado': resultado,
                        'red': red,
                        'entrenador': entrenador,
                        'historial': historial,
                        'metricas_test': metricas_test,
                        'resultado_entrenamiento': resultado_entrenamiento,
                        'fila': fila
                    })
            
            # ================================================================
            # GUARDAR TOP N MODELOS DE ESTE DATASET
            # ================================================================
            print(f"\n💾 Guardando top {top_n_por_dataset} modelos de {dataset_nombre}...")
            
            # Ordenar por menor error validacion
            modelos_ordenados = sorted(
                modelos_por_dataset[dataset_nombre],
                key=lambda x: x['resultado']['mejor_error_val'],
                reverse=False
            )
            
            # Guardar top N
            for rank, modelo_info in enumerate(modelos_ordenados[:top_n_por_dataset], 1):
                # Crear nombre de archivo
                config_id = modelo_info['config']['config_id']
                precision = modelo_info['resultado']['precision_test']
                
                nombre_modelo = (f"{dataset_nombre}_"
                               f"rank{rank}_"
                               f"config{config_id}_"
                               f"prec{precision:.4f}")
                
                ruta_modelo = os.path.join(models_dir, nombre_modelo)
                
                # Guardar modelo completo
                archivos = ModeloPersistencia.guardar_modelo_completo(
                    ruta=ruta_modelo,
                    red=modelo_info['red'],
                    entrenador=modelo_info['entrenador'],
                    config=modelo_info['config'],
                    resultado_entrenamiento=modelo_info['resultado_entrenamiento'],
                    historial_entrenamiento=modelo_info['historial'],
                    metricas_test=modelo_info['metricas_test'],
                    dataset_info=dataset_info,
                    metadatos_adicionales={
                        'rank_en_dataset': rank,
                        'total_configs_evaluadas': len(configuraciones)
                    }
                )
                
                print(f"   ✓ Rank {rank}: Config {config_id} "
                      f"(P={precision:.4f}) → {nombre_modelo}")
            
            # Liberar memoria
            modelos_por_dataset[dataset_nombre] = []
            
            # Guardar resultados parciales
            df_parcial = pd.DataFrame(todos_resultados)
            archivo_parcial = os.path.join(output_dir, f'resultados_parciales_{timestamp}.csv')
            df_parcial.to_csv(archivo_parcial, index=False)
            
        except FileNotFoundError:
            print(f"   ⚠️  Dataset no encontrado: {dataset_info['ruta']}")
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
    print(f"Resultados: {archivo_final}")
    print(f"Modelos guardados: {models_dir}")
    print(f"Total experimentos: {len(df_resultados)}")
    print(f"{'='*80}\n")
    
    return df_resultados


# =================================================================================
# FUNCIONES DE ANÁLISIS DE MODELOS GUARDADOS
# =================================================================================

def listar_modelos_guardados(directorio: str = './modelos_guardados') -> pd.DataFrame:
    """
    Lista todos los modelos guardados en el directorio.
    
    Args:
        directorio: Directorio donde están los modelos
    
    Returns:
        DataFrame con información de los modelos
    """
    modelos = []
    
    directorio_path = Path(directorio)
    if not directorio_path.exists():
        print(f"⚠️  Directorio no encontrado: {directorio}")
        return pd.DataFrame()
    
    # Buscar archivos de configuración JSON
    for archivo_json in directorio_path.glob('*_config.json'):
        try:
            config = ModeloPersistencia.cargar_configuracion(str(archivo_json))
            
            # Extraer nombre base
            nombre_base = str(archivo_json).replace('_config.json', '')
            
            modelos.append({
                'archivo_base': Path(nombre_base).name,
                'dataset': config['dataset']['nombre'],
                'arquitectura': str(config['arquitectura']['capas']),
                'activacion': config['arquitectura']['activacion'],
                'learning_rate': config['hiperparametros']['learning_rate'],
                'momento': config['hiperparametros']['momento'],
                'precision_test': config['resultados']['precision_test'],
                'error_test': config['resultados']['error_test'],
                'epocas': config['resultados']['epocas_completadas'],
                'gap_train_test': config['resultados']['gap_train_test'],
                'ruta_completa': nombre_base
            })
        except Exception as e:
            print(f"⚠️  Error leyendo {archivo_json}: {e}")
    
    df = pd.DataFrame(modelos)
    
    if not df.empty:
        df = df.sort_values(['dataset', 'precision_test'], ascending=[True, False])
    
    return df

# =================================================================================
# MAIN
# =================================================================================

def main():
    """
    Función principal que ejecuta la búsqueda con guardado de modelos.
    """
    print("\n" + "="*80)
    print("BÚSQUEDA DE HIPERPARÁMETROS CON GUARDADO DE MODELOS")
    print("="*80 + "\n")
    
    # Dir actual
    dir_actual = os.path.dirname(os.path.abspath(__file__))

    # 1. Generar configuraciones
    print("Generando configuraciones...")
    espacio = generar_espacio_hiperparametros()
    configuraciones = generar_configuraciones(espacio, max_configs=500)
    
    # 2. Configurar datasets
    print("\nConfigurando datasets...")
    parent_dir = os.path.dirname(dir_actual)
    dir_datasets = os.path.join(parent_dir, 'datasets')
    datasets = obtener_configuracion_datasets(dir_datasets)
    print(f"✅ {len(datasets)} datasets configurados\n")
    
    # 3. Confirmar
    print(f"{'─'*80}")
    print(f"RESUMEN:")
    print(f"  • Configuraciones a evaluar: {len(configuraciones)}")
    print(f"  • Datasets: {len(datasets)}")
    print(f"  • Experimentos totales: {len(configuraciones) * len(datasets)}")
    print(f"  • Modelos a guardar por dataset: 5")
    print(f"  • Total modelos guardados: {5 * len(datasets)}")
    print(f"  • Tiempo estimado: 7-18 horas")
    print(f"{'─'*80}\n")
    
    respuesta = input("¿Desea continuar? (s/n): ").strip().lower()
    if respuesta != 's':
        print("Búsqueda cancelada.")
        return
    
    output_dir = os.path.join(dir_actual, 'resultados_hyperparameter_search')
    models_dir = os.path.join(dir_actual, 'modelos_guardados')

    # 4. Ejecutar búsqueda
    df_resultados = ejecutar_busqueda_con_guardado(
        configuraciones,
        datasets,
        output_dir=output_dir,
        models_dir=models_dir,
        top_n_por_dataset=5,
        verbose_training=False
    )

    print("\n✅ Proceso completado!")


if __name__ == "__main__":
    main()
