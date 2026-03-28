import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)

def gradient_descent(X, y, learning_rate, iterations):
    n = len(y)
    m, b = 0.0, 0.0
    mse_history = []

    for _ in range(iterations):
        y_pred = m * X + b
        error = y - y_pred

        grad_m = -(2/n) * np.sum(X * error)
        grad_b = -(2/n) * np.sum(error)

        m = m - (learning_rate * grad_m)
        b = b - (learning_rate * grad_b)

        mse = np.mean(error**2)
        mse_history.append(mse)

    return m, b, mse_history

iterations = 1000
learning_rates = [0.01, 0.1, 0.8]
resultados = {}

for lr in learning_rates:
    m, b, mse_hist = gradient_descent(X, y, lr, iterations)
    resultados[lr] = {'m': m, 'b': b, 'mse_hist': mse_hist}

plt.figure(figsize=(10, 5))
plt.scatter(X, y, color='blue', label='Datos originales')
plt.plot(X, resultados[0.1]['m'] * X + resultados[0.1]['b'], color='red', label='Línea de regresión (lr=0.1)')
plt.title('Gráfica 1: Datos Originales y Línea de Regresión Final')
plt.legend()
plt.show()

plt.figure(figsize=(10, 5))
for lr in learning_rates:
    plt.plot(range(iterations), resultados[lr]['mse_hist'], label=f'lr={lr}')
plt.title('Gráfica 2: Curva de Aprendizaje (Costo vs. Iteraciones)')
plt.xlabel('Iteraciones')
plt.ylabel('MSE')
plt.ylim(0, 10)
plt.legend()
plt.show()

print("-" * 40)
print("RESULTADOS MATEMÁTICOS")
print("-" * 40)

for lr, data in resultados.items():
    print(f"Tasa de Aprendizaje (lr) = {lr}")
    print(f"  Pendiente (m) final    : {data['m']}")
    print(f"  Intersección (b) final : {data['b']}")
    print(f"  Último Costo (MSE)     : {data['mse_hist'][-1]}")
    print("-" * 40)