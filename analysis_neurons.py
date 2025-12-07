import subprocess
import pandas as pd
import matplotlib.pyplot as plt
import re

def run_training(hidden_size: int) -> float:
    """
    Ejecuta el script de entrenamiento para un tamaño de capa oculta dado
    y devuelve la pérdida de validación final.
    """
    print(f"--- Entrenando con {hidden_size} neuronas ---")
    
    # Comando para ejecutar el script de entrenamiento
    command = [
        "python", 
        "trainRNN.py", 
        "--hidden_size", 
        str(hidden_size)
    ]
    
    # Ejecutar el comando y capturar la salida
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    
    # Buscar la pérdida de validación final en la salida
    output = result.stdout
    match = re.search(r"Final Validation Loss: (\d+\.\d+)", output)
    
    if match:
        loss = float(match.group(1))
        print(f"--- Pérdida de validación final: {loss:.4f} ---")
        return loss
    else:
        print(f"ERROR: No se pudo encontrar la pérdida de validación para {hidden_size} neuronas.")
        print("Salida del script:")
        print(output)
        # Devolver un valor alto para indicar el error
        return float('inf')

def main():
    # Tamaños de capa oculta para probar
    hidden_sizes_to_test = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
    results = []

    # Ejecutar el entrenamiento para cada tamaño
    for size in hidden_sizes_to_test:
        final_loss = run_training(size)
        if final_loss != float('inf'):
            results.append({
                "hidden_size": size,
                "final_validation_loss": final_loss
            })

    # Convertir resultados a un DataFrame de pandas
    results_df = pd.DataFrame(results)
    
    # Guardar los resultados en un archivo CSV
    results_df.to_csv("neuron_analysis_results.csv", index=False)
    print("\nResultados del análisis guardados en 'neuron_analysis_results.csv'")
    print(results_df)

    # Generar y guardar la gráfica
    plt.figure(figsize=(10, 6))
    plt.plot(results_df["hidden_size"], results_df["final_validation_loss"], marker='o', linestyle='-')
    plt.title("Análisis de Neuronas vs. Pérdida de Validación")
    plt.xlabel("Número de Neuronas en la Capa Oculta")
    plt.ylabel("Pérdida de Validación Final (MSE)")
    plt.xticks(hidden_sizes_to_test)
    plt.grid(True)
    plt.savefig("neuron_analysis_plot.png")
    print("Gráfica del análisis guardada en 'neuron_analysis_plot.png'")

if __name__ == "__main__":
    main()
