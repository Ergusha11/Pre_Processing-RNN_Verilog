import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# Check for CUDA availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

FILE_WEIGHT = "weight"

class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, batch_size=1) -> None:
        super(RNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.batch_size = batch_size
        
        self.i2h = nn.Linear(input_size, hidden_size, bias=False)
        self.h2h = nn.Linear(hidden_size, hidden_size, bias=False)
        self.h2o = nn.Linear(hidden_size, output_size, bias=False)
        
    def forward(self, x, hidden_state) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.i2h(x)
        hidden_state = self.h2h(hidden_state)
        hidden_state = torch.tanh(x + hidden_state)
        output = self.h2o(hidden_state)
        return output, hidden_state

    def init_zeros_hidden(self, batch_size = 1) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_size, requires_grad=False).to(device)

def printMetrics(y_true, y_pred, label):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mse = np.mean((y_true - y_pred)**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)

    if ss_tot != 0:
        r2 = 1 - (ss_res / ss_tot)
    else:
        r2 = 0.0

    print(f"\n--- Métricas: {label} ---")
    print(f"  MSE (Error Cuadrático Medio):       {mse:.6f}")
    print(f"  RMSE (Raíz Error Cuadrático Medio): {rmse:.6f}")
    print(f"  MAE (Error Absoluto Medio):         {mae:.6f}")
    print(f"  R² (Coeficiente de Determinación):  {r2:.4f}")

input_size = 1
hidden_size = 1
output_size = 1
batch_size = 1

# Load model
model = RNN(input_size, hidden_size, output_size, batch_size)
# Make sure to load the model to the correct device
modelState = torch.load("rnn_model_1.pth", map_location=device)
model.load_state_dict(modelState)
model.to(device) # Move model to the selected device
model.eval() # Set the model to evaluation mode

print("Arquitectura del modelo")
print(model)

# (Optional) Print model weights - this part can be kept as is
print("Pesos del modelo por capa")
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"\nNombre: {name}")
        print(f"  Shape:  {param.shape}")
        print(f"  Valores (primeros 5 si es grande):\n{param.data.flatten()[:5]}...")

# (Optional) Save weights to file - this part can be kept as is
print("Creando archivos de pesos")
for name, param in model.named_parameters():
    if param.requires_grad:
        filename = os.path.join(FILE_WEIGHT,f"{name.replace('.', '_')}.txt")
        weights = param.data.cpu().numpy()
        np.savetxt(filename, weights, fmt='%.18f')
        print(f"  -> Guardando {name} (Shape: {weights.shape}) en {filename}")

# --- New Evaluation Code ---
print("\n--- Evaluando el modelo con datos sintéticos ---")

# Load the synthetic dataset
try:
    data = pd.read_csv('synthetic_data_normalized_test.csv')
    print("Dataset 'synthetic_data_normalized.csv' cargado exitosamente.")
except FileNotFoundError:
    print("Error: No se encontró el archivo 'synthetic_data_normalized.csv'.")
    exit()

fpga = pd.read_csv('rnn_output.txt',sep=',')

# Prepare data for the model
# The input to the model should be all but the last value
# The target is all but the first value
input_data = data['value'].values[:-1]
target_data = data['value'].values[1:]

# Convert to tensors and move to the correct device
input_tensor = torch.FloatTensor(input_data).view(-1, 1, 1).to(device)

# Evaluate the model
predictions = []
fpgaData = fpga['Output']
hidden = model.init_zeros_hidden(batch_size=1)

with torch.no_grad():
    for i in range(input_tensor.size(0)):
        output, hidden = model(input_tensor[i], hidden)
        predictions.append(output.cpu().numpy().flatten()[0])

# Plotting the results
print("Generando gráfica de predicciones vs datos reales...")
plt.figure(figsize=(18, 10))
plt.plot(target_data, label='Datos Reales (Salida Esperada)')
plt.plot(predictions, label='Predicciones del Modelo', linestyle='--')
plt.plot(fpgaData, label='Predicciones del fpga', linestyle='-.')
plt.title('Evaluación del Modelo RNN en Datos Sintéticos')
plt.xlabel('Time Step')
plt.ylabel('Valor Normalizado')
plt.legend()
plt.grid(True)
plt.savefig('evaluation_plot.png')
print("Gráfica guardada como 'evaluation_plot.png'")
plt.show()


y_true = np.array(target_data)
y_predModel = np.array(predictions)
y_predFPGA = np.array(fpgaData)

min_len = min(len(target_data), len(y_predModel), len(y_predFPGA))

target_trim = y_true[:min_len]
pred_trim = y_predModel[:min_len]
fpga_trim = y_predFPGA[:min_len]

print("\nMetricas por modelo\n")
# 1. Comparar Modelo PyTorch vs Datos Reales
printMetrics(target_trim, pred_trim, "Modelo PyTorch vs Real (Target)")

# 2. Comparar FPGA vs Datos Reales
printMetrics(target_trim, fpga_trim, "FPGA vs Real (Target)")

# 3. Comparar Modelo PyTorch vs FPGA (Para ver la precisión de la implementación hardware)
printMetrics(pred_trim, fpga_trim, "Diferencia Implementación (Modelo vs FPGA)")

print("\nEvaluación completada.")

np.savetxt('EvaluationModel.txt',predictions,fmt='%.6f')
