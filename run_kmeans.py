import numpy as np
import subprocess
from sklearn.datasets import load_iris

def save_data(filename, X):
    np.savetxt(filename, X, fmt="%.6f", delimiter=' ')

# Synthetic data: 100k points, 3 clusters in 2D
np.random.seed(0)
N = 100000
centers = np.array([[0,0], [10,10], [20,0]])
# Generate blobs around centers
X = np.vstack([np.random.randn(N//3, 2) + centers[i] for i in range(3)])
np.random.shuffle(X)
save_data("synthetic_data.txt", X)

# Real data: Iris dataset (150x4)
iris = load_iris()
X_ir = iris.data
save_data("iris_data.txt", X_ir)

# Run kmeans on synthetic data
print("Synthetic Data Results:")
res_cpu = subprocess.run(["./kmeans_cpu", "synthetic_data.txt", "3", "50"],
                         capture_output=True, text=True)
print(res_cpu.stdout.strip())
res_gpu = subprocess.run(["./kmeans_gpu", "synthetic_data.txt", "3", "50"],
                         capture_output=True, text=True)
print(res_gpu.stdout.strip())

# Run on Iris data
print("Iris Data Results:")
res_cpu = subprocess.run(["./kmeans_cpu", "iris_data.txt", "3", "50"],
                         capture_output=True, text=True)
print(res_cpu.stdout.strip())
res_gpu = subprocess.run(["./kmeans_gpu", "iris_data.txt", "3", "50"],
                         capture_output=True, text=True)
print(res_gpu.stdout.strip())

# Compute and display speedup (GPU vs CPU on Iris)
cpu_time = float(res_cpu.stdout.split()[2])
gpu_time = float(res_gpu.stdout.split()[2])
print(f"Speedup (Iris): {cpu_time/gpu_time:.1f}x")
