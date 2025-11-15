"""
=================================================================================
SISTEMA DE PERSISTENCIA DE MODELOS MLP
=================================================================================

Este módulo implementa la funcionalidad para guardar y cargar modelos MLP
completos, incluyendo:
- Pesos de matrices
- Vectores de bias
- Hiperparámetros
- Historial de entrenamiento (errores y precisiones)
- Metadatos del modelo

Características:
- Guardado en formato .npz comprimido (eficiente)
- Guardado en formato .json (legible para humanos)
- Carga y restauración completa de modelos
- Extracción de información específica
- Comparación entre modelos

=================================================================================
"""

import numpy as np
import pandas as pd
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import pickle


# =================================================================================
# CLASE: ModelPersistence
# =================================================================================

class ModeloPersistencia:
    """
    Maneja el guardado y carga de modelos MLP completos.
    
    Formatos soportados:
    - .npz: Formato binario comprimido de NumPy (eficiente, recomendado)
    - .pkl: Formato pickle de Python (incluye objetos completos)
    - .json: Formato JSON (solo metadatos e hiperparámetros, no arrays grandes)
    """
    
    @staticmethod
    def guardar_modelo_completo(
        ruta: str,
        red,
        entrenador,
        config: Dict,
        resultado_entrenamiento: Dict,
        historial_entrenamiento: Dict,
        metricas_test: Dict,
        dataset_info: Dict,
        metadatos_adicionales: Optional[Dict] = None
    ):
        """
        Guarda un modelo MLP completo con toda su información.
        
        Args:
            ruta: Ruta donde guardar el modelo (sin extensión)
            red: Instancia de RedNeuronal
            entrenador: Instancia de Entrenador
            config: Diccionario con configuración de hiperparámetros
            resultado_entrenamiento: Resultado del método entrenar()
            historial_entrenamiento: Historial época por época
            metricas_test: Métricas en conjunto de test
            dataset_info: Información del dataset usado
            metadatos_adicionales: Información adicional opcional
        
        Returns:
            Dict con rutas de los archivos guardados
        """
        ruta_base = Path(ruta)
        ruta_base.parent.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        archivos_guardados = {}
        
        # =====================================================================
        # 1. GUARDAR PESOS Y BIASES EN FORMATO .NPZ (RECOMENDADO)
        # =====================================================================
        ruta_npz = str(ruta_base) + '_pesos.npz'
        
        # Preparar diccionario con todos los arrays
        arrays_dict = {
            # Pesos de cada capa
            **{f'pesos_capa_{i}': peso for i, peso in enumerate(red.pesos)},
            # Biases de cada capa
            **{f'bias_capa_{i}': bias for i, bias in enumerate(red.biases)},
        }
        
        # Guardar historial si existe
        if historial_entrenamiento:
            # Validar que exista Y no esté vacío antes de guardar
            if 'errores_train' in historial_entrenamiento and \
               historial_entrenamiento['errores_train'] and \
               len(historial_entrenamiento['errores_train']) > 0:
                arrays_dict['historial_errores_train'] = np.array(
                    historial_entrenamiento['errores_train']
                )
            if 'errores_val' in historial_entrenamiento and \
               historial_entrenamiento['errores_val'] and \
               len(historial_entrenamiento['errores_val']) > 0:
                arrays_dict['historial_errores_val'] = np.array(
                    historial_entrenamiento['errores_val']
                )
            if 'precisiones_train' in historial_entrenamiento and \
               historial_entrenamiento['precisiones_train'] and \
               len(historial_entrenamiento['precisiones_train']) > 0:
                arrays_dict['historial_precisiones_train'] = np.array(
                    historial_entrenamiento['precisiones_train']
                )
            if 'precisiones_val' in historial_entrenamiento and \
               historial_entrenamiento['precisiones_val'] and \
               len(historial_entrenamiento['precisiones_val']) > 0:
                arrays_dict['historial_precisiones_val'] = np.array(
                    historial_entrenamiento['precisiones_val']
                )
        
        # Guardar en formato comprimido
        np.savez_compressed(ruta_npz, **arrays_dict)
        archivos_guardados['pesos_npz'] = ruta_npz
        
        # =====================================================================
        # 2. GUARDAR CONFIGURACIÓN COMPLETA EN JSON
        # =====================================================================
        ruta_json = str(ruta_base) + '_config.json'
        
        config_completa = {
            'timestamp': timestamp,
            'version': '1.0',
            
            # Arquitectura de la red
            'arquitectura': {
                'capas': config['arquitectura'],
                'num_capas_ocultas': config['num_capas_ocultas'],
                'total_neuronas_ocultas': config['total_neuronas_ocultas'],
                'activacion': config['activacion'],
                'bias_inicial': config['bias'],
            },
            
            # Hiperparámetros de entrenamiento
            'hiperparametros': {
                'learning_rate': float(config['learning_rate']),
                'momento': float(config['momento']),
                'min_epocas': int(config['min_epocas']),
                'max_epocas': int(config['max_epocas']),
                'paciencia': int(config['paciencia']),
                'min_delta': float(config['min_delta']),
            },
            
            # Información del dataset
            'dataset': {
                'nombre': dataset_info.get('nombre', 'desconocido'),
                'tamanio_total': dataset_info.get('tamanio_total', 0),
                'porcentaje_train': dataset_info.get('porcentaje_train', 0),
                'porcentaje_val': dataset_info.get('porcentaje_val', 0),
                'porcentaje_test': dataset_info.get('porcentaje_test', 0),
            },
            
            # Resultados del entrenamiento
            'resultados': {
                'epocas_completadas': int(resultado_entrenamiento.get('epocas_completadas', 0)),
                'mejor_epoca': int(resultado_entrenamiento.get('mejor_epoca', 0)),
                'razon_parada': resultado_entrenamiento.get('razon_parada', 'desconocida'),
                'fase_parada': resultado_entrenamiento.get('fase_parada', 'desconocida'),
                
                # Métricas finales de entrenamiento
                'error_train': float(resultado_entrenamiento.get('error_final_train', 0)),
                'precision_train': float(resultado_entrenamiento.get('precision_final_train', 0)),
                
                # Métricas finales de validación
                'error_val': float(resultado_entrenamiento.get('error_final_val', 0)),
                'precision_val': float(resultado_entrenamiento.get('precision_final_val', 0)),
                'mejor_error_val': float(resultado_entrenamiento.get('mejor_error_val', 0)),
                
                # Métricas de test
                'error_test': float(metricas_test.get('error_global', 0)),
                'precision_test': float(metricas_test.get('precision', 0)),
                
                # Análisis de generalización
                'gap_train_val': float(resultado_entrenamiento.get('precision_final_train', 0) - 
                                     resultado_entrenamiento.get('precision_final_val', 0)),
                'gap_train_test': float(resultado_entrenamiento.get('precision_final_train', 0) - 
                                      metricas_test.get('precision', 0)),
            },
            
            # Información del historial (solo estadísticas, no arrays completos)
            'historial_estadisticas': {}
        }
        
        # Agregar estadísticas del historial si existe
        if historial_entrenamiento:
            # Validar errores_train
            if 'errores_train' in historial_entrenamiento and \
               historial_entrenamiento['errores_train'] and \
               len(historial_entrenamiento['errores_train']) > 0:
                errores_train = np.array(historial_entrenamiento['errores_train'])
                config_completa['historial_estadisticas']['error_train'] = {
                    'min': float(np.min(errores_train)),
                    'max': float(np.max(errores_train)),
                    'media': float(np.mean(errores_train)),
                    'final': float(errores_train[-1]),
                    'num_epocas': len(errores_train)
                }
            
            # Validar errores_val
            if 'errores_val' in historial_entrenamiento and \
               historial_entrenamiento['errores_val'] and \
               len(historial_entrenamiento['errores_val']) > 0:
                errores_val = np.array(historial_entrenamiento['errores_val'])
                config_completa['historial_estadisticas']['error_val'] = {
                    'min': float(np.min(errores_val)),
                    'max': float(np.max(errores_val)),
                    'media': float(np.mean(errores_val)),
                    'final': float(errores_val[-1]),
                    'num_epocas': len(errores_val)
                }
        
        # Agregar metadatos adicionales si existen
        if metadatos_adicionales:
            config_completa['metadatos_adicionales'] = metadatos_adicionales
        
        # Guardar JSON
        with open(ruta_json, 'w', encoding='utf-8') as f:
            json.dump(config_completa, f, indent=2, ensure_ascii=False)
        
        archivos_guardados['config_json'] = ruta_json
        
        # =====================================================================
        # 3. GUARDAR OBJETO COMPLETO EN PICKLE
        # =====================================================================
        ruta_pkl = str(ruta_base) + '_completo.pkl'
        
        objeto_completo = {
            'red_estado': {
                'capas': red.capas,
                'bias_inicial': red.bias_inicial,
                'pesos': red.pesos,
                'biases': red.biases,
            },
            'entrenador_estado': {
                'coef_aprendizaje': entrenador.coef_aprendizaje,
                'momento': entrenador.momento,
            },
            'config': config,
            'resultado_entrenamiento': resultado_entrenamiento,
            'historial_entrenamiento': historial_entrenamiento,
            'metricas_test': metricas_test,
            'dataset_info': dataset_info,
            'metadatos_adicionales': metadatos_adicionales,
            'timestamp': timestamp,
        }
        
        with open(ruta_pkl, 'wb') as f:
            pickle.dump(objeto_completo, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        archivos_guardados['completo_pkl'] = ruta_pkl
        
        return archivos_guardados
    
    @staticmethod
    def cargar_pesos_y_biases(ruta_npz: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Carga solo los pesos y biases desde un archivo .npz
        
        Args:
            ruta_npz: Ruta al archivo .npz
        
        Returns:
            Tupla (pesos, biases) con listas de arrays de NumPy
        """
        data = np.load(ruta_npz)
        
        # Extraer pesos
        pesos = []
        i = 0
        while f'pesos_capa_{i}' in data:
            pesos.append(data[f'pesos_capa_{i}'])
            i += 1
        
        # Extraer biases
        biases = []
        i = 0
        while f'bias_capa_{i}' in data:
            biases.append(data[f'bias_capa_{i}'])
            i += 1
        
        return pesos, biases
    
    @staticmethod
    def cargar_historial(ruta_npz: str) -> Dict[str, np.ndarray]:
        """
        Carga el historial de entrenamiento desde un archivo .npz
        
        Args:
            ruta_npz: Ruta al archivo .npz
        
        Returns:
            Diccionario con arrays del historial
        """
        data = np.load(ruta_npz)
        
        historial = {}
        
        if 'historial_errores_train' in data:
            historial['errores_train'] = data['historial_errores_train']
        if 'historial_errores_val' in data:
            historial['errores_val'] = data['historial_errores_val']
        if 'historial_precisiones_train' in data:
            historial['precisiones_train'] = data['historial_precisiones_train']
        if 'historial_precisiones_val' in data:
            historial['precisiones_val'] = data['historial_precisiones_val']
        
        return historial
    
    @staticmethod
    def cargar_configuracion(ruta_json: str) -> Dict:
        """
        Carga la configuración completa desde un archivo JSON
        
        Args:
            ruta_json: Ruta al archivo JSON
        
        Returns:
            Diccionario con toda la configuración
        """
        with open(ruta_json, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    @staticmethod
    def cargar_modelo_completo(ruta_pkl: str) -> Dict:
        """
        Carga el objeto completo del modelo desde pickle
        
        Args:
            ruta_pkl: Ruta al archivo .pkl
        
        Returns:
            Diccionario con todo el estado del modelo
        """
        with open(ruta_pkl, 'rb') as f:
            return pickle.load(f)
    
    @staticmethod
    def restaurar_red_neuronal(ruta_base: str):
        """
        Restaura una instancia de RedNeuronal desde archivos guardados
        
        Args:
            ruta_base: Ruta base (sin extensiones) donde están los archivos
        
        Returns:
            Tupla (red, config) con la red restaurada y su configuración
        """
        from MLP import RedNeuronal, FuncionActivacion
        
        # Cargar configuración
        config = ModeloPersistencia.cargar_configuracion(ruta_base + '_config.json')
        
        # Crear red con arquitectura correcta
        red = RedNeuronal(
            capas=config['arquitectura']['capas'],
            bias=config['arquitectura']['bias_inicial']
        )
        
        # Cargar pesos y biases
        pesos, biases = ModeloPersistencia.cargar_pesos_y_biases(ruta_base + '_pesos.npz')
        
        # Establecer pesos y biases
        red.pesos = pesos
        red.biases = biases
        
        # Configurar función de activación
        activacion = config['arquitectura']['activacion']
        red.funcion, red.derivada = FuncionActivacion.obtener(activacion)
        
        return red, config


# =================================================================================
# FUNCIONES DE EXTRACCIÓN DE INFORMACIÓN
# =================================================================================

def extraer_informacion_modelo(ruta_base: str, verbose: bool = True) -> Dict:
    """
    Extrae toda la información de un modelo guardado de forma organizada.
    
    Args:
        ruta_base: Ruta base del modelo (sin extensiones)
        verbose: Si mostrar información en consola
    
    Returns:
        Diccionario con toda la información extraída
    """
    info = {}
    
    # 1. Cargar configuración
    config = ModeloPersistencia.cargar_configuracion(ruta_base + '_config.json')
    info['configuracion'] = config
    
    # 2. Cargar pesos y biases
    pesos, biases = ModeloPersistencia.cargar_pesos_y_biases(ruta_base + '_pesos.npz')
    info['pesos'] = pesos
    info['biases'] = biases
    
    # 3. Cargar historial
    historial = ModeloPersistencia.cargar_historial(ruta_base + '_pesos.npz')
    info['historial'] = historial
    
    # 4. Calcular estadísticas de pesos
    info['estadisticas_pesos'] = {}
    for i, peso in enumerate(pesos):
        info['estadisticas_pesos'][f'capa_{i}'] = {
            'forma': peso.shape,
            'min': float(np.min(peso)),
            'max': float(np.max(peso)),
            'media': float(np.mean(peso)),
            'std': float(np.std(peso)),
            'num_parametros': int(peso.size)
        }
    
    # 5. Calcular estadísticas de biases
    info['estadisticas_biases'] = {}
    for i, bias in enumerate(biases):
        info['estadisticas_biases'][f'capa_{i}'] = {
            'forma': bias.shape,
            'min': float(np.min(bias)),
            'max': float(np.max(bias)),
            'media': float(np.mean(bias)),
            'std': float(np.std(bias)),
            'num_parametros': int(bias.size)
        }
    
    # 6. Contar parámetros totales
    total_params = sum(p.size for p in pesos) + sum(b.size for b in biases)
    info['total_parametros'] = total_params
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"INFORMACIÓN DEL MODELO")
        print(f"{'='*70}")
        print(f"\n📐 Arquitectura: {config['arquitectura']['capas']}")
        print(f"🎯 Activación: {config['arquitectura']['activacion']}")
        print(f"📊 Total parámetros: {total_params:,}")
        print(f"\n🎓 Entrenamiento:")
        print(f"   Épocas: {config['resultados']['epocas_completadas']}")
        print(f"   Precisión Test: {config['resultados']['precision_test']:.4f}")
        print(f"   Error Test: {config['resultados']['error_test']:.6f}")
        print(f"\n💾 Dataset: {config['dataset']['nombre']}")
        print(f"{'='*70}\n")
    
    return info


def exportar_pesos_a_txt(ruta_base: str, ruta_salida: str):
    """
    Exporta los pesos a un archivo de texto legible.
    
    Args:
        ruta_base: Ruta base del modelo
        ruta_salida: Ruta del archivo de texto de salida
    """
    pesos, biases = ModeloPersistencia.cargar_pesos_y_biases(ruta_base + '_pesos.npz')
    config = ModeloPersistencia.cargar_configuracion(ruta_base + '_config.json')
    
    with open(ruta_salida, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("PESOS Y BIASES DE RED NEURONAL MLP\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Arquitectura: {config['arquitectura']['capas']}\n")
        f.write(f"Activación: {config['arquitectura']['activacion']}\n")
        f.write(f"Dataset: {config['dataset']['nombre']}\n")
        f.write(f"Precisión Test: {config['resultados']['precision_test']:.4f}\n\n")
        
        # Escribir pesos
        for i, peso in enumerate(pesos):
            f.write(f"\n{'-'*80}\n")
            f.write(f"PESOS - Capa {i} → Capa {i+1}\n")
            f.write(f"Forma: {peso.shape}\n")
            f.write(f"{'-'*80}\n\n")
            
            for fila_idx, fila in enumerate(peso):
                f.write(f"Neurona {fila_idx}: ")
                f.write(np.array2string(fila, precision=6, separator=', ',
                                       suppress_small=True, max_line_width=200))
                f.write("\n")
        
        # Escribir biases
        for i, bias in enumerate(biases):
            f.write(f"\n{'-'*80}\n")
            f.write(f"BIASES - Capa {i+1}\n")
            f.write(f"Forma: {bias.shape}\n")
            f.write(f"{'-'*80}\n\n")
            f.write(np.array2string(bias, precision=6, separator=', ',
                                   suppress_small=True))
            f.write("\n")

        f.write("PESOS:")
        f.write(str(pesos))
        f.write("BIAS:")
        f.write(str(biases))
    
    print(f"✅ Pesos exportados a: {ruta_salida}")


# =================================================================================
# INTEGRACIÓN CON BÚSQUEDA DE HIPERPARÁMETROS
# =================================================================================

def guardar_top_configuraciones_por_dataset(
    df_resultados: pd.DataFrame,
    directorio_salida: str,
    top_n: int = 5
):
    """
    Guarda las top N configuraciones por cada dataset.
    
    IMPORTANTE: Esta función debe ejecutarse DESPUÉS de entrenar,
    cuando aún se tienen los modelos en memoria.
    
    Args:
        df_resultados: DataFrame con resultados de la búsqueda
        directorio_salida: Directorio donde guardar los modelos
        top_n: Número de mejores configuraciones a guardar por dataset
    
    Note:
        Esta es una función de referencia. En la práctica, debes
        guardar los modelos durante el entrenamiento en la función
        entrenar_configuracion().
    """
    Path(directorio_salida).mkdir(parents=True, exist_ok=True)
    
    # Filtrar solo experimentos exitosos
    df_ok = df_resultados[df_resultados['exito'] == True].copy()
    
    # Por cada dataset
    for dataset_nombre in df_ok['dataset_nombre'].unique():
        df_dataset = df_ok[df_ok['dataset_nombre'] == dataset_nombre]
        
        # Obtener top N
        top_configs = df_dataset.nlargest(top_n, 'precision_test')
        
        print(f"\nDataset: {dataset_nombre}")
        print(f"Top {top_n} configuraciones:")
        for idx, row in top_configs.iterrows():
            print(f"  Config {row['config_id']}: Precisión = {row['precision_test']:.4f}")
    
    print(f"\n⚠️  NOTA: Los modelos deben guardarse DURANTE el entrenamiento.")
    print(f"   Modifica entrenar_configuracion() para incluir el guardado.")


# =================================================================================
# EJEMPLO DE USO
# =================================================================================

if __name__ == "__main__":
    print("Persistencia de modelos en archivos")
    # Dir actual
    dir_actual = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(dir_actual, 'modelos_guardados')
    model_dir = os.path.join(models_dir, 'dataset_1000_val10_rank1_config224_prec0.9697')
    dir_txt = os.path.join(dir_actual, 'datos.txt')
    extraer_informacion_modelo(model_dir)
    exportar_pesos_a_txt(model_dir, dir_txt)
