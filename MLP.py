"""
=================================================================================
SISTEMA MODULAR DE RED NEURONAL MULTICAPA (MLP)
=================================================================================

Este módulo implementa una Red Neuronal Artificial (RNA) completamente funcional
con las siguientes características:

- Arquitectura de múltiples capas configurable
- Funciones de activación: sigmoidal y lineal
- Algoritmo de retropropagación (backpropagation)
- Descenso de gradiente con momento
- Estrategia de entrenamiento HÍBRIDA (épocas mínimas + early stopping + máximo)
- Métricas de evaluación: ECM y precisión
- Historial completo de entrenamiento

=================================================================================
"""

import numpy as np
import os
from typing import List, Tuple, Callable, Optional, Dict
from datasets.generacion_datasets import generar_dataset_balanceado, load_dataset_npz


# ============================================================================
# CLASE 1: Funciones de Activación
# ============================================================================
class FuncionActivacion:
    """
    Maneja funciones de activación y sus derivadas.
    
    Las funciones de activación introducen no-linealidad en la red,
    permitiéndole aprender relaciones complejas en los datos.
    
    Funciones disponibles:
        - Sigmoidal: Suaviza las salidas entre 0 y 1
        - Lineal: Sin transformación (usada típicamente en capa de salida)
    """
    
    @staticmethod
    def sigmoidal(x):
        return 1 / (1 + np.exp(-x))
    
    @staticmethod
    def sigmoidal_derivada(y):
        return y * (1 - y)
    
    @staticmethod
    def lineal(x):
        return np.clip(x, -500, 500)
    
    @staticmethod
    def lineal_derivada(y):
        return 1
    
    @classmethod
    def obtener(cls, nombre: str) -> Tuple[Callable, Callable]:
        """
        Obtiene una función de activación y su derivada.
        
        Este método factory facilita la selección de funciones
        de activación de forma dinámica.
        
        Args:
            nombre: Nombre de la función ('sigmoidal' o 'lineal')
        
        Returns:
            Tupla (función, derivada)
        
        Raises:
            ValueError: Si el nombre no es reconocido
        
        Ejemplo:
            >>> funcion, derivada = FuncionActivacion.obtener('sigmoidal')
            >>> resultado = funcion(0.5)
            >>> grad = derivada(resultado)
        """
        if nombre == 'sigmoidal':
            return cls.sigmoidal, cls.sigmoidal_derivada
        elif nombre == 'lineal':
            return cls.lineal, cls.lineal_derivada
        else:
            raise ValueError(f"Función '{nombre}' no reconocida. Use 'sigmoidal' o 'lineal'.")


# ============================================================================
# CLASE 2: Red Neuronal
# ============================================================================
class RedNeuronal:
    """
    Representa la estructura y operaciones básicas de una red neuronal.
    
    Esta clase maneja:
        - Arquitectura de la red (número de capas y neuronas)
        - Pesos sinápticos entre neuronas
        - Propagación hacia adelante (forward)
        - Propagación hacia atrás (backward/backpropagation)
        - Actualización de pesos con gradiente descendente
    
    Arquitectura:
        Input Layer → Hidden Layer(s) → Output Layer
        
    Atributos:
        capas: Lista con número de neuronas por capa
        bias: Valor del término bias
        pesos: Lista de matrices de pesos (una por cada conexión entre capas)
        fnet: Salidas de cada capa en la última propagación
        fpnet: Derivadas de las salidas de cada capa
        errores: Errores calculados en backpropagation
    """
    
    def __init__(self, capas: List[int], bias: float = 0.0):
        """
        Inicializa la estructura de la red neuronal.
        
        Args:
            capas: Lista con número de neuronas por capa.
                   Ejemplo: [100, 20, 10, 3] significa:
                   - Capa de entrada: 100 neuronas
                   - Primera capa oculta: 20 neuronas
                   - Segunda capa oculta: 10 neuronas
                   - Capa de salida: 3 neuronas
            
            bias: Valor del bias (término independiente).
        
        Ejemplo:
            >>> red = RedNeuronal(capas=[100, 20, 3], bias=1.0)
        """
        self.capas = capas
        self.bias = bias  # valor inicial legado
        self.bias_inicial = bias
        self.biases = []  # Vectores de bias por capa
        self.pesos = []  # Matrices de pesos entre capas
        self.pesos_anteriores = []  # Para el término momento
        self.biases_anteriores = []  # Para el término momento del bias
        
        # Resultados de la última propagación (útiles para backprop)
        #[b,d,f]
        self.fnet = []   # Salidas de cada capa (outputs)
        self.fpnet = []  # Derivadas de las salidas
        self.errores = []  # Errores de cada neurona
        
        # Función de activación por defecto: sigmoidal
        self.funcion, self.derivada = FuncionActivacion.obtener('sigmoidal')
    
    def inicializar_pesos(self, pesos_predefinidos: List[np.ndarray] = None,
                          biases_predefinidos: List[np.ndarray] = None):
        """
        Inicializa los pesos de la red utilizando la inicialización Xavier (Glorot).
        
        Los pesos pueden ser:
        1. Aleatorios (usando distribución uniforme de Xavier)
        2. Predefinidos (pasados como argumento)
        
        Args:
            pesos_predefinidos: Lista de matrices de pesos (opcional)
            biases_predefinidos: Lista de vectores de bias (opcional).
        
        Nota sobre dimensiones:
            Para conectar la capa i (con m neuronas) con la capa i+1 (con n neuronas),
            la matriz de pesos tiene forma (n, m).
            Esto permite calcular:
                output = W @ input + bias
            
        Detalles sobre inicialización Xavier:
            Cada peso W_ij se inicializa con una distribución uniforme en el rango:
                [-sqrt(6 / (n_in + n_out)), sqrt(6 / (n_in + n_out))]
            donde:
                n_in  = número de neuronas en la capa de entrada
                n_out = número de neuronas en la capa de salida

        Ejemplo:
            >>> red.inicializar_pesos()
        """

        if pesos_predefinidos is not None:
            # Cargar pesos existentes (se copian para evitar modificar el original)
            self.pesos = [p.copy() for p in pesos_predefinidos]
        else:
            # Inicializar pesos aleatorios con Xavier
            self.pesos = []
            for i in range(len(self.capas) - 1):
                # Obtener dimensiones de la capa actual y siguiente
                n_entrada = self.capas[i]      # Neuronas en capa actual (entrada de esta conexión)
                n_salida = self.capas[i + 1]   # Neuronas en capa siguiente (salida de esta conexión)
                
                # Calcular límite de Xavier
                # Fórmula: límite = sqrt(6 / (n_entrada + n_salida))
                limite_xavier = np.sqrt(6.0 / (n_entrada + n_salida))
                
                # Generar matriz de pesos con distribución uniforme en [-límite, +límite]
                # Forma: (neuronas_siguiente_capa, neuronas_capa_actual)
                peso = np.random.uniform(
                    low=-limite_xavier,
                    high=limite_xavier,
                    size=(n_salida, n_entrada)
                )
                
                self.pesos.append(peso)

        # Inicializar pesos anteriores (para el término de momento)
        # Se establecen en cero porque no hay movimiento previo
        self.pesos_anteriores = [np.zeros_like(p) for p in self.pesos]

        # Inicializar biases
        if biases_predefinidos is not None:
            self.biases = [b.copy() for b in biases_predefinidos]
        else:
            # Crear un vector de bias por cada capa (excepto la entrada)
            self.biases = [
                np.full((self.capas[i + 1],), self.bias_inicial, dtype=float)
                for i in range(len(self.capas) - 1)
            ]
        
        self.biases_anteriores = [np.zeros_like(b) for b in self.biases]
 
    def propagar_adelante(self, entrada: np.ndarray) -> np.ndarray:
        """
        Propagación hacia adelante (Forward Propagation).
        
        Calcula la salida de la red para una entrada dada, propagando
        los valores capa por capa desde la entrada hasta la salida.
        
        Proceso por capa:
            1. net = W @ input + bias  (suma ponderada)
            2. output = f(net)         (función de activación)
            3. derivada = f'(output)   (para backprop posterior)
        
        Args:
            entrada: Vector de entrada (debe tener tamaño = capas[0])
        
        Returns:
            Salida de la red (vector con tamaño = capas[-1])
        
        Side Effects:
            Actualiza self.fnet y self.fpnet con los resultados intermedios
        
        Ejemplo:
            >>> entrada = np.random.rand(100)
            >>> salida = red.propagar_adelante(entrada)
            >>> print(salida.shape)  # (3,) si la capa de salida tiene 3 neuronas
        """
        # Limpiar resultados anteriores
        self.fnet = []
        self.fpnet = []
        
        # Iterar sobre cada capa (excepto la entrada)
        for i, peso in enumerate(self.pesos):
            # Para la primera capa usamos la entrada original,
            # para las demás usamos la salida de la capa anterior
            x = entrada if i == 0 else self.fnet[i-1]
            
            # Calcular suma ponderada: net = W @ x + bias
            net = peso @ x + self.biases[i]
            
            # Aplicar función de activación
            salida = self.funcion(net)
            
            # Calcular derivada (necesaria para backpropagation)
            derivada = self.derivada(salida)
            
            # Guardar resultados para backpropagation
            self.fnet.append(salida)
            self.fpnet.append(derivada)
        
        # Retornar la salida de la última capa
        return self.fnet[-1]
    
    def propagar_atras(self, salida_deseada: np.ndarray):
        """
        Propagación hacia atrás (Backpropagation).
        
        Calcula el error de cada neurona en la red, empezando desde
        la capa de salida y retropropagando hacia las capas ocultas.
        
        Fórmulas:
            - Capa de salida: 
              error = (salida_deseada - salida_real) * f'(salida_real)
            
            - Capas ocultas:
              error = (W_siguiente^T @ error_siguiente) * f'(salida_capa)
        
        Args:
            salida_deseada: Vector con la salida esperada (target)
        
        Side Effects:
            Actualiza self.errores con los errores de cada capa
        
        Nota:
            Esta función debe llamarse DESPUÉS de propagar_adelante,
            ya que usa los valores almacenados en self.fnet y self.fpnet
        """
        self.errores = []
        
        # Recorrer capas desde la salida hacia la entrada
        # (índices: última capa oculta hasta la primera)
        for i in range(len(self.capas) - 2, -1, -1):
            
            if i == len(self.capas) - 2:
                # CAPA DE SALIDA
                # Error = (deseado - obtenido) * derivada
                error = (salida_deseada - self.fnet[i]) * self.fpnet[i]
                self.errores.append(error)
            else:
                # CAPAS OCULTAS
                # Error = propagación del error siguiente * derivada local
                # W^T @ error_sig retropropaga el error a través de los pesos
                error = (self.pesos[i + 1].T @ self.errores[0]) * self.fpnet[i]
                self.errores.insert(0, error)  # Insertar al inicio

    def actualizar_pesos(self, entrada: np.ndarray, coef_aprendizaje: float, 
                        momento: float, usar_momento: bool = True):
        """
        Actualiza pesos y bias usando descenso de gradiente con momento.
        
        El algoritmo de actualización:
            1. Calcular gradiente: ΔW = η * error ⊗ input
            2. Agregar momento: ΔW += α * (W_actual - W_anterior)
            3. Actualizar: W_nuevo = W_actual + ΔW
        
        Args:
            entrada: Patrón de entrada usado en la propagación actual
            coef_aprendizaje: Tasa de aprendizaje (η, eta)
            momento: Coeficiente de momento (α, alpha)
            usar_momento: Si aplicar el término momento
        
        Side Effects:
            Modifica self.pesos/self.biases y sus históricos para momento.
        """
        # Guardar pesos ANTES de modificarlos (para calcular momento)
        pesos_temp = [p.copy() for p in self.pesos]
        biases_temp = [b.copy() for b in self.biases]
        
        # Actualizar cada matriz de pesos y bias
        for i in range(len(self.pesos)):
            # ================================================================
            # ACTUALIZACIÓN DE PESOS
            # ================================================================
            # Obtener las entradas de esta capa
            # Primera capa: usa entrada original
            # Otras capas: usa salida de la capa anterior
            x = entrada if i == 0 else self.fnet[i-1]
            
            # Calcular gradiente: producto externo error ⊗ entrada
            # np.outer crea una matriz donde cada elemento es:
            # gradiente[j,k] = error[j] * entrada[k]
            gradiente = np.outer(self.errores[i], x)
            
            # Término de aprendizaje: η * gradiente
            delta = coef_aprendizaje * gradiente
            
            # Agregar término de momento si está habilitado
            if usar_momento:
                # α * (W_actual - W_anterior) da dirección del movimiento previo
                delta += momento * (self.pesos[i] - self.pesos_anteriores[i])
            
            # Actualizar pesos
            self.pesos[i] += delta

            # ================================================================
            # ACTUALIZACIÓN DE BIAS (NUEVO)
            # ================================================================
            # El gradiente del bias es simplemente el error de la neurona
            # ∂E/∂bias = ∂E/∂net * ∂net/∂bias = error * 1 = error
            delta_bias = coef_aprendizaje * self.errores[i]
            
            if usar_momento:
                delta_bias += momento * (self.biases[i] - self.biases_anteriores[i])
            
            self.biases[i] += delta_bias
        
        # Guardar valores actuales como "anteriores" para próxima iteración
        self.pesos_anteriores = pesos_temp
        self.biases_anteriores = biases_temp
    
    def predecir(self, entrada: np.ndarray) -> np.ndarray:
        """
        Realiza una predicción para una entrada dada.
        
        Este es un wrapper simple de propagar_adelante, usado
        para hacer predicciones después del entrenamiento.
        
        Args:
            entrada: Vector de entrada
        
        Returns:
            Predicción de la red
        
        Ejemplo:
            >>> patron = np.random.rand(100)
            >>> prediccion = red.predecir(patron)
            >>> clase_predicha = np.argmax(prediccion)
        """
        return self.propagar_adelante(entrada)
    
    def obtener_pesos(self) -> List[np.ndarray]:
        """
        Obtiene copias de los parámetros actuales de la red.
        
        Returns:
            Diccionario con listas de matrices de pesos y vectores de bias.
        """
        return {
            'pesos': [p.copy() for p in self.pesos],
            'biases': [b.copy() for b in self.biases],
        }
    
    def establecer_pesos(self, parametros: Dict[str, List[np.ndarray]]):
        """
        Establece los parámetros (pesos y bias) de la red.
        
        Args:
            parametros: Diccionario con claves 'pesos' y 'biases'.
        
        Side Effects:
            Reinicia los históricos usados para el término momento.
        """
        self.pesos = [p.copy() for p in parametros['pesos']]
        self.biases = [b.copy() for b in parametros['biases']]
        
        # Reiniciar históricos
        self.pesos_anteriores = [np.zeros_like(p) for p in self.pesos]
        self.biases_anteriores = [np.zeros_like(b) for b in self.biases]


# ============================================================================
# CLASE 3: Evaluador (métricas y errores)
# ============================================================================
class Evaluador:
    """
    Calcula métricas de error y evaluación.
    
    Esta clase proporciona funciones estáticas para evaluar
    el desempeño de la red durante y después del entrenamiento.
    
    Métricas disponibles:
        - Error Cuadrático Medio (ECM/MSE)
        - Error Global (promedio de ECM por época)
        - Precisión de clasificación
    """
    
    @staticmethod
    def error_cuadratico_medio(salida_real: np.ndarray, 
                               salida_deseada: np.ndarray) -> float:
        """
        Calcula el Error Cuadrático Medio (ECM) para un patrón.
        
        Fórmula: ECM = (1/2) * Σ(deseado - real)²
        
        Args:
            salida_real: Salida obtenida de la red
            salida_deseada: Salida esperada (target)
        
        Returns:
            Error cuadrático medio del patrón
        
        Ejemplo:
            >>> salida_real = np.array([0.8, 0.1, 0.1])
            >>> salida_deseada = np.array([1.0, 0.0, 0.0])
            >>> ecm = Evaluador.error_cuadratico_medio(salida_real, salida_deseada)
        """
        return ((salida_deseada - salida_real) ** 2).sum() / 2
    
    @staticmethod
    def error_global(errores_patrones: np.ndarray) -> float:
        """
        Calcula el Error Global de una época.
        
        El error global es simplemente el promedio de los ECM
        de todos los patrones en el conjunto de datos.
        
        Fórmula: Error_Global = (1/N) * Σ ECM_i
        
        Args:
            errores_patrones: Array con ECM de cada patrón
        
        Returns:
            Error global (promedio)
        
        Ejemplo:
            >>> errores = np.array([0.05, 0.03, 0.08, 0.02])
            >>> error_global = Evaluador.error_global(errores)
            >>> print(f"Error promedio: {error_global:.4f}")
        """
        return errores_patrones.mean()
    
    @staticmethod
    def precision(predicciones: np.ndarray, reales: np.ndarray) -> float:
        """
        Calcula la precisión de clasificación (accuracy).
        
        Proceso:
            1. Convertir predicciones one-hot a índices de clase
            2. Convertir reales one-hot a índices de clase
            3. Calcular porcentaje de coincidencias
        
        Args:
            predicciones: Array 2D de predicciones (N, C)
                         Puede ser one-hot o probabilidades
            reales: Array 2D de valores reales (N, C) en formato one-hot
        
        Returns:
            Precisión (valor entre 0 y 1)
        
        Ejemplo:
            >>> predicciones = np.array([[0.8, 0.1, 0.1],
            ...                          [0.2, 0.7, 0.1],
            ...                          [0.1, 0.2, 0.7]])
            >>> reales = np.array([[1, 0, 0],
            ...                    [0, 1, 0],
            ...                    [0, 0, 1]])
            >>> precision = Evaluador.precision(predicciones, reales)
            >>> print(f"Precisión: {precision:.2%}")  # 100%
        """
        # Convertir one-hot a índices de clase
        pred_clases = np.argmax(predicciones, axis=1)
        real_clases = np.argmax(reales, axis=1)
        
        # Calcular proporción de aciertos
        return (pred_clases == real_clases).mean()


# ============================================================================
# CLASE 4: Historial de Entrenamiento
# ============================================================================
class HistorialEntrenamiento:
    """
    Almacena el historial de métricas durante el entrenamiento.
    
    Permite:
        - Registrar métricas por época
        - Identificar la mejor época
        - Analizar curvas de aprendizaje
        - Detectar overfitting (divergencia train/val)
    
    Attributes:
        errores_entrenamiento: Lista de errores por época (train)
        errores_validacion: Lista de errores por época (val)
        precisiones_entrenamiento: Lista de precisiones (train)
        precisiones_validacion: Lista de precisiones (val)
    """
    
    def __init__(self):
        """Inicializa las listas de historial vacías."""
        self.errores_entrenamiento = []
        self.errores_validacion = []
        self.precisiones_entrenamiento = []
        self.precisiones_validacion = []
    
    def agregar_epoca(self, error_train: float, error_val: float = None,
                     precision_train: float = None, precision_val: float = None):
        """
        Registra las métricas de una época.
        
        Args:
            error_train: Error de entrenamiento
            error_val: Error de validación (opcional)
            precision_train: Precisión de entrenamiento (opcional)
            precision_val: Precisión de validación (opcional)
        
        Ejemplo:
            >>> historial.agregar_epoca(
            ...     error_train=0.05,
            ...     error_val=0.08,
            ...     precision_train=0.95,
            ...     precision_val=0.92
            ... )
        """
        self.errores_entrenamiento.append(error_train)
        
        if error_val is not None:
            self.errores_validacion.append(error_val)
        
        if precision_train is not None:
            self.precisiones_entrenamiento.append(precision_train)
        
        if precision_val is not None:
            self.precisiones_validacion.append(precision_val)
    
    def obtener_mejor_epoca(self, usar_validacion: bool = True) -> int:
        """
        Identifica la época con menor error.
        
        Args:
            usar_validacion: Si True, usa error de validación;
                           si False, usa error de entrenamiento
        
        Returns:
            Índice de la mejor época (base 0)
        
        Ejemplo:
            >>> mejor = historial.obtener_mejor_epoca()
            >>> print(f"Mejor época: {mejor + 1}")
        """
        errores = self.errores_validacion if usar_validacion else self.errores_entrenamiento
        return np.argmin(errores)
    
    def obtener_errores(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Obtiene arrays con errores de train y validación.
        
        Útil para graficar curvas de aprendizaje.
        
        Returns:
            Tupla (errores_train, errores_val)
        
        Ejemplo:
            >>> err_train, err_val = historial.obtener_errores()
            >>> import matplotlib.pyplot as plt
            >>> plt.plot(err_train, label='Train')
            >>> plt.plot(err_val, label='Validation')
            >>> plt.legend()
            >>> plt.show()
        """
        return (np.array(self.errores_entrenamiento), 
                np.array(self.errores_validacion))


# ============================================================================
# CLASE 5: Entrenador (Estrategia Híbrida)
# ============================================================================
class Entrenador:
    """
    Maneja el proceso de entrenamiento de la red neuronal con ESTRATEGIA HÍBRIDA.
    
    ESTRATEGIA HÍBRIDA DE ENTRENAMIENTO:
    =====================================
    
    Combina lo mejor de tres enfoques:
    
    1. ÉPOCAS MÍNIMAS (min_epocas):
       - Garantiza un entrenamiento mínimo inicial
       - Evita paradas prematuras por ruido en validación
       - Permite que la red "encuentre su camino" antes de evaluar convergencia
    
    2. EARLY STOPPING (paciencia + min_delta):
       - Activo DESPUÉS de las épocas mínimas
       - Detiene cuando validación deja de mejorar
       - Previene overfitting automáticamente
       - Restaura los mejores pesos encontrados
    
    3. LÍMITE SUPERIOR (max_epocas):
       - Techo de seguridad para evitar entrenamientos infinitos
       - Protege recursos computacionales
    
    FLUJO DE DECISIÓN:
    ==================
    
    Época 1 → min_epocas:
        - Entrena SIN evaluar early stopping
        - Solo registra métricas
        - Actualiza mejor_error_val cuando hay mejora
    
    Época min_epocas + 1 → max_epocas:
        - ACTIVA early stopping
        - Cuenta épocas sin mejora
        - Si epocas_sin_mejora >= paciencia → PARA y restaura mejores pesos
    
    Si llega a max_epocas:
        - Para de todas formas
        - Restaura mejores pesos encontrados
    
    Esta clase coordina:
        - Loop de épocas con tres fases (mínimo, early stopping, máximo)
        - Propagación adelante/atrás por cada patrón
        - Actualización de pesos
        - Evaluación en validación
        - Detección de mejora con min_delta
        - Registro de historial
        - Guardado y restauración de mejores pesos
    """
    
    def __init__(self, red: RedNeuronal, coef_aprendizaje: float = 0.03, 
                 momento: float = 0.3):
        """
        Inicializa el entrenador.
        
        Args:
            red: Instancia de RedNeuronal a entrenar
            coef_aprendizaje: Tasa de aprendizaje (η)
            momento: Coeficiente de momento (α)
        
        Ejemplo:
            >>> red = RedNeuronal([100, 20, 3])
            >>> red.inicializar_pesos()
            >>> entrenador = Entrenador(red, coef_aprendizaje=0.1, momento=0.5)
        """
        self.red = red
        self.coef_aprendizaje = coef_aprendizaje
        self.momento = momento
        self.evaluador = Evaluador()
        self.historial = HistorialEntrenamiento()
    
    def entrenar(self, X_train: np.ndarray, y_train: np.ndarray,
                X_val: np.ndarray, y_val: np.ndarray,
                min_epocas: int = 100,
                max_epocas: int = 3000,
                paciencia: int = 150,
                min_delta: float = 0.0001,
                verbose: bool = True,
                frecuencia_reporte: int = 100):
        """
        Entrena la red neuronal usando ESTRATEGIA HÍBRIDA.
            
        Args:
            X_train: Datos de entrenamiento (N, features)
            y_train: Etiquetas de entrenamiento (N, clases) one-hot
            X_val: Datos de validación (M, features) - REQUERIDO
            y_val: Etiquetas de validación (M, clases) one-hot - REQUERIDO
            min_epocas: Mínimo de épocas antes de activar early stopping
            max_epocas: Máximo absoluto de épocas (techo de seguridad)
            paciencia: Épocas sin mejora antes de detener (después de min_epocas)
            min_delta: Mejora mínima significativa en error de validación
            error_minimo: Si error_train <= esto, detener inmediatamente
            verbose: Si True, muestra progreso detallado
            frecuencia_reporte: Cada cuántas épocas mostrar progreso
        
        Returns:
            Diccionario con información del entrenamiento:
                - 'epocas_completadas': Total de épocas entrenadas
                - 'mejor_epoca': Época con mejor error de validación
                - 'mejor_error_val': Mejor error de validación encontrado
                - 'error_final_train': Error de entrenamiento al detener
                - 'error_final_val': Error de validación al detener
                - 'precision_final_train': Precisión final en entrenamiento
                - 'precision_final_val': Precisión final en validación
                - 'razon_parada': Por qué se detuvo el entrenamiento
                - 'fase_parada': En qué fase se detuvo (inicial/early_stopping/limite)
        
        Raises:
            ValueError: Si min_epocas >= max_epocas
            ValueError: Si no se proporcionan datos de validación
        
        Ejemplo de uso:
            >>> # Configuración recomendada para tu problema (letras b,d,f)
            >>> resultado = entrenador.entrenar(
            ...     X_train, y_train,
            ...     X_val, y_val,
            ...     min_epocas=100,      # Aprendizaje inicial garantizado
            ...     max_epocas=3000,     # Techo de seguridad
            ...     paciencia=150,       # Tolerante a fluctuaciones
            ...     min_delta=0.0001,    # Filtra ruido numérico
            ...     error_minimo=0.01,   # Objetivo de error
            ...     verbose=True,
            ...     frecuencia_reporte=50
            ... )
            >>> 
            >>> print(f"Mejor época: {resultado['mejor_epoca']}")
            >>> print(f"Razón de parada: {resultado['razon_parada']}")
        """
        # ===================================================================
        # VALIDACIÓN DE PARÁMETROS
        # ===================================================================
        
        if X_val is None or y_val is None:
            raise ValueError(
                "La estrategia híbrida REQUIERE datos de validación (X_val, y_val). "
                "Esta estrategia se basa en monitorear el error de validación."
            )
        
        if min_epocas >= max_epocas:
            raise ValueError(
                f"min_epocas ({min_epocas}) debe ser menor que max_epocas ({max_epocas}). "
                f"Sugerencia: min_epocas debe ser ~10-20% de max_epocas."
            )
        
        # ===================================================================
        # INICIALIZACIÓN DE VARIABLES DE CONTROL
        # ===================================================================
        
        # Control de early stopping
        mejor_error_val = float('inf')      # Inicialmente infinito
        epocas_sin_mejora = 0               # Contador de paciencia
        mejores_pesos = None                # Guardaremos los mejores pesos aquí
        mejor_epoca_idx = 0                 # Índice de la mejor época
        
        # Fase actual del entrenamiento
        fase = "inicial"  # inicial → early_stopping → limite
        
        # ===================================================================
        # MOSTRAR CONFIGURACIÓN
        # ===================================================================
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"{'ESTRATEGIA HÍBRIDA DE ENTRENAMIENTO':^70}")
            print(f"{'='*70}")
            print(f"\n📋 Configuración:")
            print(f"   Fase 1 (Inicial):      Épocas 1 → {min_epocas}")
            print(f"   Fase 2 (Early Stop):   Épocas {min_epocas + 1} → {max_epocas}")
            print(f"   Fase 3 (Límite):       Época {max_epocas}")
            print(f"\n⚙️  Parámetros de Early Stopping:")
            print(f"   Paciencia:             {paciencia} épocas")
            print(f"   Delta mínimo:          {min_delta}")
            print(f"\n🎯 Criterios de parada:")
            print(f"   1. Sin mejora durante {paciencia} épocas (después de época {min_epocas})")
            print(f"   2. Alcanzar época {max_epocas}")
            print(f"{'='*70}\n")
        
        # ===================================================================
        # LOOP PRINCIPAL DE ENTRENAMIENTO
        # ===================================================================
        
        for epoca in range(max_epocas):
            
            # ===============================================================
            # FASE 1: ENTRENAMIENTO (Train Set)
            # ===============================================================
            errores_train = []
            predicciones_train = []
            
            # Iterar sobre cada patrón de entrenamiento
            for i in range(len(X_train)):
                # 1. Propagación hacia adelante
                salida = self.red.propagar_adelante(X_train[i])
                predicciones_train.append(salida)
                
                # 2. Calcular error del patrón
                error = self.evaluador.error_cuadratico_medio(salida, y_train[i])
                errores_train.append(error)
                
                # 3. Propagación hacia atrás (calcular gradientes)
                self.red.propagar_atras(y_train[i])
                
                # 4. Actualizar pesos
                # Nota: El momento se activa después de la época 2
                usar_momento = epoca >= 2
                self.red.actualizar_pesos(
                    X_train[i], 
                    self.coef_aprendizaje, 
                    self.momento, 
                    usar_momento
                )
            
            # Calcular métricas globales de entrenamiento
            error_global_train = self.evaluador.error_global(np.array(errores_train))
            precision_train = self.evaluador.precision(
                np.array(predicciones_train), 
                y_train
            )
            
            # ===============================================================
            # FASE 2: VALIDACIÓN (Validation Set)
            # ===============================================================
            errores_val = []
            predicciones_val = []
            
            # Evaluar en validación (solo forward, sin actualizar pesos)
            for i in range(len(X_val)):
                salida = self.red.predecir(X_val[i])
                predicciones_val.append(salida)
                error = self.evaluador.error_cuadratico_medio(salida, y_val[i])
                errores_val.append(error)
            
            error_global_val = self.evaluador.error_global(np.array(errores_val))
            precision_val = self.evaluador.precision(
                np.array(predicciones_val), 
                y_val
            )
            
            # ===============================================================
            # FASE 3: REGISTRO DE HISTORIAL
            # ===============================================================
            self.historial.agregar_epoca(
                error_global_train, 
                error_global_val,
                precision_train, 
                precision_val
            )
            
            # ===============================================================
            # FASE 4: LÓGICA DE ESTRATEGIA HÍBRIDA
            # ===============================================================
            
            # Calcular cuánto mejoró el error de validación
            mejora = mejor_error_val - error_global_val
            
            # ───────────────────────────────────────────────────────────────
            # 4.1. FASE INICIAL (Épocas 1 → min_epocas)
            # ───────────────────────────────────────────────────────────────
            if epoca < min_epocas:
                fase = "inicial"
                
                # En fase inicial, SOLO guardamos si hay mejora
                # NO contamos épocas sin mejora (early stopping desactivado)
                if error_global_val < mejor_error_val:
                    mejor_error_val = error_global_val
                    mejores_pesos = self.red.obtener_pesos()
                    mejor_epoca_idx = epoca
                    
                    if verbose and epoca > 0:
                        print(f"🔵 Época {epoca + 1} (Inicial): "
                              f"Nueva mejor validación = {error_global_val:.6f}")
            
            # ───────────────────────────────────────────────────────────────
            # 4.2. FASE EARLY STOPPING (Épocas min_epocas+1 → max_epocas)
            # ───────────────────────────────────────────────────────────────
            else:
                fase = "early_stopping"
                
                # Evaluar si hay mejora SIGNIFICATIVA (usando min_delta)
                if mejora > min_delta:
                    # ✓ HAY MEJORA SIGNIFICATIVA
                    mejor_error_val = error_global_val
                    epocas_sin_mejora = 0  # Resetear contador
                    mejores_pesos = self.red.obtener_pesos()
                    mejor_epoca_idx = epoca
                    
                    if verbose:
                        print(f"🟢 Época {epoca + 1} (Early Stop): "
                              f"Nueva mejor validación = {error_global_val:.6f} "
                              f"(mejora: {mejora:.6f})")
                else:
                    # ✗ No hay mejora suficiente
                    epocas_sin_mejora += 1
            
            # ===============================================================
            # FASE 5: MOSTRAR PROGRESO
            # ===============================================================
            if verbose and (epoca + 1) % frecuencia_reporte == 0:
                self._mostrar_progreso(
                    epoca + 1, 
                    error_global_train, 
                    error_global_val,
                    precision_train, 
                    precision_val,
                    fase,
                    epocas_sin_mejora if epoca >= min_epocas else None,
                    paciencia
                )
            
            # ===============================================================
            # FASE 6: CRITERIOS DE PARADA
            # ===============================================================
            
            # ───────────────────────────────────────────────────────────────
            # CRITERIO 1: Early stopping activado (solo después de min_epocas)
            # ───────────────────────────────────────────────────────────────
            if epoca >= min_epocas and epocas_sin_mejora >= paciencia:
                razon = "early_stopping_activado"
                
                # Restaurar mejores pesos encontrados
                if mejores_pesos is not None:
                    self.red.establecer_pesos(mejores_pesos)
                
                if verbose:
                    print(f"\n{'='*70}")
                    print(f"🛑 EARLY STOPPING ACTIVADO")
                    print(f"{'='*70}")
                    print(f"Razón: Sin mejora durante {paciencia} épocas")
                    print(f"Época de parada: {epoca + 1}")
                    print(f"Mejor época: {mejor_epoca_idx + 1}")
                    print(f"Mejor error val: {mejor_error_val:.6f}")
                    print(f"Error val actual: {error_global_val:.6f}")
                    print(f"Restaurando pesos de época {mejor_epoca_idx + 1}")
                    print(f"{'='*70}\n")
                
                return {
                    'epocas_completadas': epoca + 1,
                    'mejor_epoca': mejor_epoca_idx + 1,
                    'mejor_error_val': mejor_error_val,
                    'error_final_train': error_global_train,
                    'error_final_val': error_global_val,
                    'precision_final_train': precision_train,
                    'precision_final_val': precision_val,
                    'razon_parada': razon,
                    'fase_parada': fase
                }
        
        # ───────────────────────────────────────────────────────────────────
        # CRITERIO 2: Límite superior alcanzado (max_epocas)
        # ───────────────────────────────────────────────────────────────────
        razon = "limite_superior_alcanzado"
        fase = "limite"
        
        # Restaurar mejores pesos encontrados
        if mejores_pesos is not None:
            self.red.establecer_pesos(mejores_pesos)
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"⚠️  LÍMITE SUPERIOR ALCANZADO")
            print(f"{'='*70}")
            print(f"Razón: Se alcanzó el máximo de épocas ({max_epocas})")
            print(f"Mejor época: {mejor_epoca_idx + 1}")
            print(f"Mejor error val: {mejor_error_val:.6f}")
            print(f"Error val final: {error_global_val:.6f}")
            print(f"Restaurando pesos de época {mejor_epoca_idx + 1}")
            print(f"{'='*70}\n")
        
        return {
            'epocas_completadas': max_epocas,
            'mejor_epoca': mejor_epoca_idx + 1,
            'mejor_error_val': mejor_error_val,
            'error_final_train': error_global_train,
            'error_final_val': error_global_val,
            'precision_final_train': precision_train,
            'precision_final_val': precision_val,
            'razon_parada': razon,
            'fase_parada': fase
        }
    
    def _mostrar_progreso(self, epoca: int, error_train: float, error_val: float,
                         precision_train: float, precision_val: float,
                         fase: str, epocas_sin_mejora: int = None, 
                         paciencia: int = None):
        """
        Muestra el progreso del entrenamiento en la consola.
        
        Args:
            epoca: Número de época actual
            error_train: Error de entrenamiento
            error_val: Error de validación
            precision_train: Precisión en entrenamiento
            precision_val: Precisión en validación
            fase: Fase actual ('inicial', 'early_stopping', 'limite')
            epocas_sin_mejora: Contador de paciencia actual (None en fase inicial)
            paciencia: Paciencia máxima configurada
        """
        # Determinar emoji según fase
        emoji_fase = {
            'inicial': '🔵',
            'early_stopping': '🟢',
            'limite': '🔴'
        }.get(fase, '⚪')
        
        msg = (f"{emoji_fase} Época {epoca:4d} | "
               f"Train: E={error_train:.6f}, P={precision_train:.2%} | "
               f"Val: E={error_val:.6f}, P={precision_val:.2%}")
        
        # Agregar info de early stopping si aplica
        if epocas_sin_mejora is not None and paciencia is not None:
            msg += f" | Sin mejora: {epocas_sin_mejora}/{paciencia}"
        
        print(msg)
    
    def evaluar(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Evalúa la red en un conjunto de datos.
        
        Realiza predicciones sobre todos los patrones y calcula
        métricas de desempeño sin actualizar pesos.
        
        Args:
            X: Datos de entrada (N, features)
            y: Etiquetas reales (N, clases) one-hot
        
        Returns:
            Diccionario con:
                - 'error_global': Error promedio
                - 'precision': Porcentaje de aciertos
                - 'predicciones': Array con todas las predicciones
        
        Ejemplo:
            >>> metricas = entrenador.evaluar(X_test, y_test)
            >>> print(f"Precisión en test: {metricas['precision']:.2%}")
            >>> print(f"Error en test: {metricas['error_global']:.6f}")
        """
        predicciones = []
        errores = []
        
        for i in range(len(X)):
            pred = self.red.predecir(X[i])
            predicciones.append(pred)
            error = self.evaluador.error_cuadratico_medio(pred, y[i])
            errores.append(error)
        
        return {
            'error_global': self.evaluador.error_global(np.array(errores)),
            'precision': self.evaluador.precision(np.array(predicciones), y),
            'predicciones': np.array(predicciones)
        }


# ============================================================================
# EJEMPLO DE USO
# ============================================================================
if __name__ == "__main__":
    dir_actual = os.path.dirname(os.path.abspath(__file__))
    target_path = os.path.join(dir_actual , 'datasets')

    ruta_completa = os.path.join(target_path, "dataset_500_val30.npz")
    
    try:
        (X_train, y_train, niveles_train,
        X_val, y_val, niveles_val,
        X_test, y_test, niveles_test) = load_dataset_npz(ruta_completa)

    except FileNotFoundError:
        raise FileNotFoundError(
            f"❌ No se encontró el archivo: {ruta_completa}\n"
            f"   Asegúrate de haber generado los datasets primero usando generacion_datasets.py"
        )

    print("="*70)
    print("RED NEURONAL MULTICAPA - ESTRATEGIA HÍBRIDA")
    print("="*70)
    
    # 1. Crear la red
    red = RedNeuronal(capas=[100, 10, 10, 3], bias=0.3)
    red.inicializar_pesos()
    print(f"\n✓ Red creada: {red.capas}")
    
    # 2. Crear el entrenador
    entrenador = Entrenador(red, coef_aprendizaje=0.05, momento=0.3)
    print(f"✓ Entrenador configurado\n")
    
    # 3. Cargar Dataset
    print(f"📊 Dataset:")
    print(f"   Entrenamiento: {X_train.shape}")
    print(f"   Validación:    {X_val.shape}")
    print(f"   Test:          {X_test.shape}\n")
    
    # 4. ENTRENAMIENTO CON ESTRATEGIA HÍBRIDA
    resultado = entrenador.entrenar(
        X_train, y_train,
        X_val, y_val,
        min_epocas=50,       # Fase inicial garantizada
        max_epocas=3000,      # Techo de seguridad
        paciencia=200,        # Tolerancia a fluctuaciones
        min_delta=0.0001,     # Filtro de ruido
        verbose=True,
        frecuencia_reporte=50
    )
    
    # 5. Mostrar resultados del entrenamiento
    print(f"📊 RESUMEN DEL ENTRENAMIENTO:")
    print(f"{'─'*70}")
    for key, value in resultado.items():
        if isinstance(value, float):
            print(f"   {key:25s}: {value:.6f}")
        else:
            print(f"   {key:25s}: {value}")
    print(f"{'─'*70}\n")
    
    # 6. Evaluar en conjunto de test
    print(f"🧪 EVALUACIÓN EN TEST:")
    print(f"{'─'*70}")
    metricas_test = entrenador.evaluar(X_test, y_test)
    print(f"   Error global:  {metricas_test['error_global']:.6f}")
    print(f"   Precisión:     {metricas_test['precision']:.2%}")
    print(f"{'─'*70}\n")
    print(entrenador.historial.errores_entrenamiento)
    
    print("✅ Entrenamiento completado con estrategia híbrida")