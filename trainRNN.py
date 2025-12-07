import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import argparse  # Importar argparse

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using '{device}' device")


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
    

def create_sequences(data, seq_length):
    xs = []
    ys = []
    for i in range(len(data)-seq_length-1):
        x = data[i:(i+seq_length)]
        y = data[i+seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

# Modificamos la firma para devolver la última pérdida de validación
def train(model: RNN, train_dataloader: DataLoader, val_dataloader: DataLoader, epochs: int, optimizer: optim.Optimizer, loss_fn: nn.Module, hidden_size: int) -> float:
    train_losses = {}
    val_losses = {}
    
    plot_train = []
    plot_val = []
    
    model.to(device)

    for epoch in range(epochs):
        model.train() # Aseguramos modo entrenamiento
        epoch_loss = list()
        for X_batch, y_batch in train_dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            hidden = model.init_zeros_hidden(X_batch.shape[0])
            optimizer.zero_grad()
            
            for i in range(X_batch.shape[1]):
                output, hidden = model(X_batch[:, i, :], hidden)
            
            loss = loss_fn(output, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.item())
        
        avg_train_loss = np.mean(epoch_loss)
        train_losses[epoch] = avg_train_loss
        plot_train.append(avg_train_loss)

        # --- FASE DE VALIDACIÓN ---
        model.eval() # Modo evaluación (apaga dropout, etc.)
        epoch_val_loss = list()
        with torch.no_grad(): # No calculamos gradientes para validar
            for X_val, y_val in val_dataloader:
                X_val = X_val.to(device)
                y_val = y_val.to(device)
                hidden = model.init_zeros_hidden(X_val.shape[0])
                for i in range(X_val.shape[1]):
                    output, hidden = model(X_val[:, i, :], hidden)
                v_loss = loss_fn(output, y_val)
                epoch_val_loss.append(v_loss.item())
        
        avg_val_loss = np.mean(epoch_val_loss)
        val_losses[epoch] = avg_val_loss
        plot_val.append(avg_val_loss)

        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    # Guardar el modelo con un nombre que incluya el número de neuronas
    model_path = f'rnn_model_{hidden_size}.pth'
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    plt.figure(figsize=(10, 5))
    plt.plot(plot_train, label='Training Loss')
    plt.plot(plot_val, label='Validation Loss', linestyle='--')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title(f'Training vs Validation Loss ({hidden_size} neurons)')
    plt.legend()
    plt.grid(True)
    # Guardar el gráfico con un nombre que incluya el número de neuronas
    plot_path = f'loss_comparison_{hidden_size}.png'
    plt.savefig(plot_path)
    print(f"Gráfico de pérdidas guardado como '{plot_path}'")
    
    return avg_val_loss # Devolver la última pérdida de validación

def evaluate(model: RNN, dataloader: DataLoader):
    model.eval()
    all_predictions = []
    all_actuals = []
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            hidden = model.init_zeros_hidden(X_batch.shape[0])
            
            for i in range(X_batch.shape[1]):
                output, hidden = model(X_batch[:, i, :], hidden)
            
            all_predictions.append(output.cpu().numpy())
            all_actuals.append(y_batch.cpu().numpy())

    all_predictions = np.concatenate(all_predictions)
    all_actuals = np.concatenate(all_actuals)

    mse = np.mean((all_predictions - all_actuals)**2)
    mae = np.mean(np.abs(all_predictions - all_actuals))
    rmse = np.sqrt(mse)
    
    ss_total = np.sum((all_actuals - np.mean(all_actuals))**2)
    ss_residual = np.sum((all_actuals - all_predictions)**2)
    r2 = 1 - (ss_residual / ss_total) if ss_total != 0 else 0

    print("\nEvaluation Metrics:")
    print(f"  MSE: {mse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R-squared: {r2:.4f}")


if __name__ == "__main__":
    # --- Argument Parser ---
    parser = argparse.ArgumentParser(description='Train an RNN model with a variable number of hidden neurons.')
    parser.add_argument('--hidden_size', type=int, default=20, help='Number of neurons in the hidden layer.')
    args = parser.parse_args()

    # Hyperparameters
    input_size = 1
    hidden_size = args.hidden_size # Usar el valor del argumento
    output_size = 1
    learning_rate = 0.0015
    epochs = 200
    batch_size = 64
    seq_length = 8

    print(f"--- Starting Training for {hidden_size} hidden neurons ---")

    # Load and preprocess data
    data = pd.read_csv('synthetic_data.csv')
    data_values = data['value'].values.astype(np.float32)
    
    scaler = MinMaxScaler(feature_range=(-1, 1))
    data_normalized = scaler.fit_transform(data_values.reshape(-1, 1))

    X, y = create_sequences(data_normalized, seq_length)

    # No es necesario guardar esto en cada ejecución
    # dataNorma = pd.DataFrame(data_normalized, columns=['value'])
    # dataNorma.to_csv('synthetic_data_normalized.csv', index=False)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    X_train_tensor = torch.from_numpy(X_train).float()
    y_train_tensor = torch.from_numpy(y_train).float()
    X_test_tensor = torch.from_numpy(X_test).float()
    y_test_tensor = torch.from_numpy(y_test).float()

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = RNN(input_size, hidden_size, output_size, batch_size)
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    final_val_loss = train(model, train_dataloader, test_dataloader, epochs, optimizer, loss_fn, hidden_size)

    evaluate(model, test_dataloader)
    
    # Imprimir la pérdida final en un formato parseable
    print(f"Final Validation Loss: {final_val_loss}")
