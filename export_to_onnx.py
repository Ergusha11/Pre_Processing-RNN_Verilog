import torch
import torch.nn as nn

# Define el dispositivo (CPU o GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

input_size = 1
hidden_size = 20
output_size = 1
batch_size = 1

# Inicializa el modelo y carga los pesos
model = RNN(input_size, hidden_size, output_size, batch_size).to(device)
modelState = torch.load("rnn_model_20.pth", map_location=device)
model.load_state_dict(modelState)
model.eval() # Poner el modelo en modo de evaluación es una buena práctica

print("Arquitectura del modelo:")
print(model)

# --- Exportar a ONNX ---
print("\nExportando el modelo a formato ONNX...")

# Crear entradas de ejemplo con las dimensiones correctas
dummy_x = torch.randn(batch_size, input_size, device=device)
dummy_hidden = torch.randn(batch_size, hidden_size, device=device)
dummy_input = (dummy_x, dummy_hidden)

# Definir nombres para las entradas y salidas para mayor claridad en Netron
input_names = ["input_tensor", "hidden_state"]
output_names = ["output_tensor", "new_hidden_state"]

# Exportar el modelo
torch.onnx.export(model,
                  dummy_input,
                  "rnn_model.onnx",
                  verbose=True,
                  input_names=input_names,
                  output_names=output_names)
                  #opset_version=14)

print("\n¡Exportación completa!")
print("Se ha creado el archivo 'rnn_model.onnx'.")
print("Ahora puedes abrir este archivo con Netron para visualizar el modelo.")
