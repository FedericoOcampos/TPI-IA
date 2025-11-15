"""
=================================================================================
GENERADOR DE EXCEL - TOP 5 CONFIGURACIONES POR DATASET
=================================================================================
Genera un archivo Excel con 9 hojas (una por cada dataset).
Cada hoja contiene las mejores 5 configuraciones dispuestas horizontalmente.

Estructura:
- 9 hojas: Una por cada combinación de tamaño y % validación
  * Tamaños: 100, 500, 1000 patrones
  * Validación: 10%, 20%, 30%
- Por hoja: Top 5 configuraciones (rank 1 a 5) en columnas
- Contenido: Configuración + Historial de errores (train y val)
- Excluye: Pesos, biases, historial de precisiones
=================================================================================
"""

import numpy as np
import pandas as pd
import os
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import json
from typing import Dict, List, Tuple

class GeneradorExcelTop5:
    """Genera Excel con 9 hojas, cada una con top 5 configuraciones."""
    
    # Colores para formato
    COLOR_HEADER = "366092"  # Azul oscuro
    COLOR_SUBHEADER = "4472C4"  # Azul medio
    COLOR_DATA = "D9E1F2"  # Azul claro
    COLOR_HISTORIAL = "E7E6E6"  # Gris claro
    
    def __init__(self, carpeta_modelos: str = "modelos_guardados"):
        """
        Inicializa el generador.
        
        Args:
            carpeta_modelos: Ruta a la carpeta con archivos .npz y .json
        """
        self.carpeta = Path(carpeta_modelos)
        self.modelos_por_dataset = {}
        
    def cargar_todos_los_modelos(self) -> int:
        """
        Carga todos los archivos .npz y .json, organizándolos por dataset.
        
        Returns:
            Número total de modelos cargados
        """
        archivos_npz = sorted(self.carpeta.glob("*_pesos.npz"))
        
        print(f"📁 Buscando archivos en: {self.carpeta}")
        print(f"✅ Encontrados {len(archivos_npz)} archivos .npz\n")
        
        for archivo_npz in archivos_npz:
            try:
                # Extraer información del nombre
                nombre = archivo_npz.stem.replace('_pesos', '')
                partes = nombre.split('_')
                
                # Parsear nombre: dataset_100_val10_rank1_config165_prec1.0000
                dataset_size = partes[1]
                val_porcentaje = partes[2].replace('val', '')
                rank = int(partes[3].replace('rank', ''))
                config_id = partes[4].replace('config', '')
                
                # Clave del dataset: "100_10" (tamaño_validación)
                dataset_key = f"{dataset_size}_{val_porcentaje}"
                
                # Cargar datos del .npz
                datos_npz = np.load(archivo_npz, allow_pickle=True)
                
                # Cargar configuración del .json
                archivo_json = archivo_npz.parent / (nombre + '_config.json')
                with open(archivo_json, 'r', encoding='utf-8') as f:
                    config_json = json.load(f)
                
                # Crear entrada del modelo
                modelo = {
                    'rank': rank,
                    'dataset_size': dataset_size,
                    'val_porcentaje': val_porcentaje,
                    'config_id': config_id,
                    'archivo_base': nombre,
                    'npz': datos_npz,
                    'config': config_json
                }
                
                # Organizar por dataset
                if dataset_key not in self.modelos_por_dataset:
                    self.modelos_por_dataset[dataset_key] = []
                
                self.modelos_por_dataset[dataset_key].append(modelo)
                
            except Exception as e:
                print(f"⚠️  Error cargando {archivo_npz.name}: {e}")
        
        # Ordenar cada dataset por rank
        for key in self.modelos_por_dataset:
            self.modelos_por_dataset[key].sort(key=lambda x: x['rank'])
        
        total = sum(len(modelos) for modelos in self.modelos_por_dataset.values())
        print(f"✅ Cargados {total} modelos en {len(self.modelos_por_dataset)} datasets")
        
        # Mostrar resumen
        for dataset_key in sorted(self.modelos_por_dataset.keys()):
            size, val = dataset_key.split('_')
            cantidad = len(self.modelos_por_dataset[dataset_key])
            print(f"   Dataset {size} patrones, {val}% val: {cantidad} modelos")
        
        print()
        return total
    
    def extraer_info_configuracion(self, modelo: Dict) -> Dict:
        """
        Extrae información relevante de la configuración.
        
        Args:
            modelo: Diccionario con información del modelo
        
        Returns:
            Diccionario con información formateada
        """
        config = modelo['config']
        
        info = {
            # Identificación
            'Rank': modelo['rank'],
            'Config ID': modelo['config_id'],
            'Dataset Size': modelo['dataset_size'],
            'Val %': modelo['val_porcentaje'],
            
            # Arquitectura
            'Capas': str(config['arquitectura']['capas']),
            'Activación': config['arquitectura']['activacion'],
            'Bias Inicial': config['arquitectura']['bias_inicial'],
            'Num Capas Ocultas': config['arquitectura']['num_capas_ocultas'],
            'Total Neuronas': config['arquitectura']['total_neuronas_ocultas'],
            
            # Hiperparámetros
            'Learning Rate': config['hiperparametros']['learning_rate'],
            'Momento': config['hiperparametros']['momento'],
            'Min Épocas': config['hiperparametros']['min_epocas'],
            'Max Épocas': config['hiperparametros']['max_epocas'],
            'Paciencia': config['hiperparametros']['paciencia'],
            'Min Delta': config['hiperparametros']['min_delta'],
            
            # Resultados de entrenamiento
            'Épocas Completadas': config['resultados']['epocas_completadas'],
            'Mejor Época': config['resultados']['mejor_epoca'],
            'Razón Parada': config['resultados']['razon_parada'],
            'Fase Parada': config['resultados']['fase_parada'],
            
            # Métricas finales
            'Error Train': config['resultados']['error_train'],
            'Precisión Train': config['resultados']['precision_train'],
            'Error Val': config['resultados']['error_val'],
            'Precisión Val': config['resultados']['precision_val'],
            'Mejor Error Val': config['resultados']['mejor_error_val'],
            'Error Test': config['resultados']['error_test'],
            'Precisión Test': config['resultados']['precision_test'],
            'Gap Train-Val': config['resultados']['gap_train_val'],
            
            # Dataset info
            'Dataset Nombre': config['dataset']['nombre'],
            'Train %': config['dataset']['porcentaje_train'],
            'Test %': config['dataset']['porcentaje_test'],
        }
        
        return info
    
    def extraer_historiales(self, modelo: Dict) -> Dict:
        """
        Extrae los historiales de errores del modelo.
        
        Args:
            modelo: Diccionario con información del modelo
        
        Returns:
            Diccionario con arrays de historiales
        """
        npz = modelo['npz']
        
        historiales = {}
        
        # Historial de errores de entrenamiento
        if 'historial_errores_train' in npz:
            historiales['errores_train'] = npz['historial_errores_train']
        else:
            historiales['errores_train'] = np.array([])
        
        # Historial de errores de validación
        if 'historial_errores_val' in npz:
            historiales['errores_val'] = npz['historial_errores_val']
        else:
            historiales['errores_val'] = np.array([])
        
        return historiales
    
    def crear_hoja_dataset(self, wb: Workbook, dataset_key: str, modelos: List[Dict]):
        """
        Crea una hoja con las top 5 configuraciones de un dataset.
        
        Args:
            wb: Workbook de openpyxl
            dataset_key: Clave del dataset (ej: "100_10")
            modelos: Lista de modelos del dataset (ya ordenados por rank)
        """
        size, val = dataset_key.split('_')
        nombre_hoja = f"Dataset_{size}_val{val}"
        
        ws = wb.create_sheet(nombre_hoja)
        
        print(f"   Creando hoja: {nombre_hoja}")
        
        # ====================================================================
        # SECCIÓN 1: TÍTULO Y ENCABEZADOS
        # ====================================================================
        
        # Título principal
        ws.merge_cells('A1:F1')
        titulo = ws['A1']
        titulo.value = f"TOP 5 CONFIGURACIONES - Dataset {size} patrones, {val}% validación"
        titulo.font = Font(bold=True, size=14, color="FFFFFF")
        titulo.fill = PatternFill(start_color=self.COLOR_HEADER, end_color=self.COLOR_HEADER, fill_type="solid")
        titulo.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[1].height = 25
        
        # ====================================================================
        # SECCIÓN 2: CONFIGURACIONES (HORIZONTAL)
        # ====================================================================
        
        fila_actual = 3
        
        # Encabezados de columnas para las 5 configuraciones
        ws['A' + str(fila_actual)] = "Parámetro"
        ws['A' + str(fila_actual)].font = Font(bold=True, color="FFFFFF")
        ws['A' + str(fila_actual)].fill = PatternFill(start_color=self.COLOR_SUBHEADER, 
                                                        end_color=self.COLOR_SUBHEADER, fill_type="solid")
        ws['A' + str(fila_actual)].alignment = Alignment(horizontal='center', vertical='center')
        
        col_inicio = 2  # Columna B
        for i, modelo in enumerate(modelos[:5]):  # Top 5
            col_letra = get_column_letter(col_inicio + i)
            celda = ws[col_letra + str(fila_actual)]
            celda.value = f"Rank {modelo['rank']} (Config {modelo['config_id']})"
            celda.font = Font(bold=True, color="FFFFFF")
            celda.fill = PatternFill(start_color=self.COLOR_SUBHEADER, 
                                     end_color=self.COLOR_SUBHEADER, fill_type="solid")
            celda.alignment = Alignment(horizontal='center', vertical='center')
            ws.column_dimensions[col_letra].width = 18
        
        fila_actual += 1
        
        # Extraer información de cada modelo
        infos = [self.extraer_info_configuracion(m) for m in modelos[:5]]
        
        # Escribir cada parámetro en una fila
        parametros_a_mostrar = list(infos[0].keys()) if infos else []
        
        for parametro in parametros_a_mostrar:
            # Nombre del parámetro en columna A
            ws['A' + str(fila_actual)] = parametro
            ws['A' + str(fila_actual)].font = Font(bold=True)
            ws['A' + str(fila_actual)].fill = PatternFill(start_color=self.COLOR_DATA, 
                                                          end_color=self.COLOR_DATA, fill_type="solid")
            ws['A' + str(fila_actual)].alignment = Alignment(horizontal='left', vertical='center')
            
            # Valores para cada configuración
            for i, info in enumerate(infos):
                col_letra = get_column_letter(col_inicio + i)
                celda = ws[col_letra + str(fila_actual)]
                valor = info.get(parametro, '')
                
                # Formatear valores numéricos
                if isinstance(valor, float):
                    if 'error' in parametro.lower():
                        celda.value = f"{valor:.6f}"
                    elif 'precisión' in parametro.lower() or 'precision' in parametro.lower():
                        celda.value = f"{valor:.4f}"
                    else:
                        celda.value = f"{valor:.4f}"
                else:
                    celda.value = str(valor)
                
                celda.alignment = Alignment(horizontal='center', vertical='center')
            
            fila_actual += 1
        
        # Ajustar ancho de columna A
        ws.column_dimensions['A'].width = 25
        
        # ====================================================================
        # SECCIÓN 3: HISTORIALES DE ERRORES
        # ====================================================================
        
        fila_actual += 2
        
        # Título de sección
        ws.merge_cells(f'A{fila_actual}:F{fila_actual}')
        subtitulo = ws[f'A{fila_actual}']
        subtitulo.value = "HISTORIALES DE ERRORES"
        subtitulo.font = Font(bold=True, size=12, color="FFFFFF")
        subtitulo.fill = PatternFill(start_color=self.COLOR_SUBHEADER, 
                                     end_color=self.COLOR_SUBHEADER, fill_type="solid")
        subtitulo.alignment = Alignment(horizontal='center', vertical='center')
        
        fila_actual += 2
        
        # Encabezado de historiales
        ws['A' + str(fila_actual)] = "Época"
        ws['A' + str(fila_actual)].font = Font(bold=True)
        ws['A' + str(fila_actual)].fill = PatternFill(start_color=self.COLOR_HISTORIAL, 
                                                       end_color=self.COLOR_HISTORIAL, fill_type="solid")
        
        # Encabezados para cada configuración (Error Train y Error Val)
        for i, modelo in enumerate(modelos[:5]):
            # Error Train
            col_train = col_inicio + i * 2
            col_letra_train = get_column_letter(col_train)
            celda_train = ws[col_letra_train + str(fila_actual)]
            celda_train.value = f"R{modelo['rank']}: Err Train"
            celda_train.font = Font(bold=True, size=9)
            celda_train.fill = PatternFill(start_color=self.COLOR_HISTORIAL, 
                                          end_color=self.COLOR_HISTORIAL, fill_type="solid")
            celda_train.alignment = Alignment(horizontal='center', vertical='center')
            ws.column_dimensions[col_letra_train].width = 15
            
            # Error Val
            col_val = col_inicio + i * 2 + 1
            col_letra_val = get_column_letter(col_val)
            celda_val = ws[col_letra_val + str(fila_actual)]
            celda_val.value = f"R{modelo['rank']}: Err Val"
            celda_val.font = Font(bold=True, size=9)
            celda_val.fill = PatternFill(start_color=self.COLOR_HISTORIAL, 
                                        end_color=self.COLOR_HISTORIAL, fill_type="solid")
            celda_val.alignment = Alignment(horizontal='center', vertical='center')
            ws.column_dimensions[col_letra_val].width = 15
        
        fila_actual += 1
        
        # Extraer historiales
        historiales = [self.extraer_historiales(m) for m in modelos[:5]]
        
        # Determinar número máximo de épocas
        max_epocas = max(
            max(len(h['errores_train']), len(h['errores_val'])) 
            for h in historiales
        )
        
        # Escribir datos de historiales
        for epoca in range(max_epocas):
            # Número de época
            ws['A' + str(fila_actual)] = epoca + 1
            ws['A' + str(fila_actual)].alignment = Alignment(horizontal='center', vertical='center')
            
            # Datos de cada configuración
            for i, hist in enumerate(historiales):
                # Error Train
                col_train = col_inicio + i * 2
                if epoca < len(hist['errores_train']):
                    ws[get_column_letter(col_train) + str(fila_actual)] = f"{hist['errores_train'][epoca]:.6f}"
                
                # Error Val
                col_val = col_inicio + i * 2 + 1
                if epoca < len(hist['errores_val']):
                    ws[get_column_letter(col_val) + str(fila_actual)] = f"{hist['errores_val'][epoca]:.6f}"
            
            fila_actual += 1
        
        # Aplicar bordes a toda la hoja
        thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        for row in ws.iter_rows(min_row=3, max_row=fila_actual-1, 
                               min_col=1, max_col=col_inicio + 9):
            for cell in row:
                if cell.value is not None:
                    cell.border = thin_border
        
        print(f"      ✅ Hoja creada con {len(modelos)} configuraciones")
    
    def generar_excel(self, nombre_archivo: str = "top_5_configuraciones_por_dataset.xlsx"):
        """
        Genera el archivo Excel completo con 9 hojas.
        
        Args:
            nombre_archivo: Nombre del archivo Excel de salida
        """
        print("\n" + "="*70)
        print("GENERANDO ARCHIVO EXCEL")
        print("="*70 + "\n")
        
        # Crear workbook
        wb = Workbook()
        
        # Eliminar hoja por defecto
        if 'Sheet' in wb.sheetnames:
            wb.remove(wb['Sheet'])
        
        # Crear una hoja por cada dataset
        for dataset_key in sorted(self.modelos_por_dataset.keys()):
            modelos = self.modelos_por_dataset[dataset_key]
            self.crear_hoja_dataset(wb, dataset_key, modelos)
        
        # Guardar archivo
        ruta_salida = Path(nombre_archivo)
        wb.save(ruta_salida)
        
        print(f"\n{'='*70}")
        print(f"✅ ARCHIVO EXCEL GENERADO EXITOSAMENTE")
        print(f"{'='*70}")
        print(f"📄 Archivo: {ruta_salida.absolute()}")
        print(f"📊 Hojas: {len(wb.sheetnames)}")
        print(f"💾 Tamaño: {ruta_salida.stat().st_size / 1024:.2f} KB")
        print(f"{'='*70}\n")


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """Función principal del script."""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║          GENERADOR DE EXCEL - TOP 5 CONFIGURACIONES POR DATASET             ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Configuración - Usar ruta relativa al script
    dir_actual = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(dir_actual, 'modelos_guardados')
    NOMBRE_ARCHIVO_SALIDA = "top_5_configuraciones_por_dataset.xlsx"
    
    print(f"📂 Directorio del script: {dir_actual}")
    print(f"📁 Buscando modelos en: {models_dir}\n")
    
    # Crear generador
    generador = GeneradorExcelTop5(carpeta_modelos=models_dir)
    
    # Cargar modelos
    total_modelos = generador.cargar_todos_los_modelos()
    
    if total_modelos == 0:
        print("❌ No se encontraron modelos en la carpeta especificada.")
        print(f"   Carpeta buscada: {models_dir}")
        return
    
    # Generar Excel
    generador.generar_excel(nombre_archivo=NOMBRE_ARCHIVO_SALIDA)
    
    print("✅ Proceso completado exitosamente!\n")


if __name__ == "__main__":
    main()