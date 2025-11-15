import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, clear_output
import random
import interfaz.red as red
import datasets.generacion_datasets as datasets
from MLP import RedNeuronal, Entrenador


def crear_interfaz():
    """Crea y devuelve la interfaz gráfica del MLP."""

    # --- 1. Creación de la Red ---
    patrones = red.patrones
    mlp = red.instanciar_mlp()

    # --- 2. Funciones internas ---
    def evaluar_patron(patron_matriz):
        resultado = mlp.predecir(patron_matriz.flatten())
        return {'b': resultado[0], 'd': resultado[1], 'f': resultado[2]}

    def dibujar_patron(ax, patron_matriz):
        ax.clear()
        ax.imshow(patron_matriz, cmap='Greys', vmin=0, vmax=1)
        ax.set_xticks(np.arange(-.5, 10, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
        ax.grid(which='minor', color='black', linestyle='-', linewidth=1)
        ax.set_xticks([])
        ax.set_yticks([])

    # --- 3. Creación de Widgets ---
    # Construir opciones legibles: etiqueta -> clave real
    opciones_patrones = {nombre: idx for idx, (nombre, _) in patrones.items()}

    toggle_patrones = widgets.ToggleButtons(
        options=opciones_patrones,
        value=1,  # Valor inicial: clave numérica
        description='',
        button_style='',
    )

    slider_distorsion = widgets.IntSlider(
        value=1,
        min=1,
        max=30,
        step=1,
        description='Distorsión %:',
        orientation='horizontal',
        layout={'width': '400px'}
    )

    boton_evaluar = widgets.Button(
        description='Evaluar',
        button_style='success',
        tooltip='Ejecutar evaluación del patrón',
    )

    grid_output = widgets.Output()
    resultados_output = widgets.Output()

    fig, ax = plt.subplots(figsize=(4, 4))
    plt.ioff()
    plt.close(fig)

    # --- 4. Callbacks ---
    def update_grid(change=None):
        _, patron_base = patrones[toggle_patrones.value]
        porcentaje = slider_distorsion.value
        patron_matriz_actual = datasets.distorsionar_patron(patron_base, porcentaje)

        with grid_output:
            clear_output(wait=True)
            dibujar_patron(ax, patron_matriz_actual)
            display(fig)

        with resultados_output:
            clear_output()

    def on_evaluar_click(b):
        _, patron_base = patrones[toggle_patrones.value]
        porcentaje = slider_distorsion.value
        patron_matriz_actual = datasets.distorsionar_patron(patron_base, porcentaje)
        resultados = evaluar_patron(patron_matriz_actual)
        with resultados_output:
            clear_output(wait=True)
            print("Resultados:")
            print(f"Clase b: {resultados['b']:.2f}")
            print(f"Clase d: {resultados['d']:.2f}")
            print(f"Clase f: {resultados['f']:.2f}")

    toggle_patrones.observe(update_grid, names='value')
    slider_distorsion.observe(update_grid, names='value')
    boton_evaluar.on_click(on_evaluar_click)

    # --- 5. Layout ---
    controles = widgets.VBox([
        toggle_patrones,
        slider_distorsion,
        boton_evaluar,
        resultados_output
    ], layout=widgets.Layout(align_items='center'))

    ui = widgets.VBox([grid_output, controles],
                      layout=widgets.Layout(align_items='center'))

    update_grid()  # Dibuja la grilla inicial

    return ui


def mostrar_ui():
    """Muestra la interfaz interactiva en Colab o Jupyter."""
    ui = crear_interfaz()
    display(ui)


if __name__ == "__main__":
    mostrar_ui()
