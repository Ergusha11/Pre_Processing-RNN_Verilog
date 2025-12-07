import numpy as np
import matplotlib.pyplot as plt

# Define range
x = np.linspace(-6, 6, 400)

# Sigmoid
sigmoid = 1 / (1 + np.exp(-x))
sigmoid_derivative = sigmoid * (1 - sigmoid)

# Tanh
tanh = np.tanh(x)
tanh_derivative = 1 - tanh**2

# Plotting
plt.figure(figsize=(16, 8))

# Plot Sigmoid and its derivative
plt.subplot(1, 2, 1)
plt.plot(x, sigmoid, label='Sigmoide $\sigma(x)$', color='blue')
plt.plot(x, sigmoid_derivative, label="Derivada Sigmoide $\sigma'(x)$", color='red', linestyle='--')
plt.title('Función Sigmoide y su Derivada')
plt.xlabel('Eje X')
plt.ylabel('Valor')
plt.grid(True)
plt.legend()
plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)

# Plot Tanh and its derivative
plt.subplot(1, 2, 2)
plt.plot(x, tanh, label='Tangente Hiperbólica $\\tanh(x)$', color='green')
plt.plot(x, tanh_derivative, label="Derivada Tangente Hiperbólica $\tanh'(x)$", color='orange', linestyle='--')
plt.title('Función Tangente Hiperbólica y su Derivada')
plt.xlabel('Eje X')
plt.ylabel('Valor')
plt.grid(True)
plt.legend()
plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)

plt.tight_layout()
plt.savefig('activations_comparison.png')
print("Plot saved as 'activations_comparison.png'")
