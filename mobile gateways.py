!pip install gurobipy matplotlib numpy
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ------------------------- 1. Parameters -------------------------
N_CV = 50
N_MG = 30
r = 700
V_max = 10
DIRECTION_TOLERANCE = 0.4
np.random.seed(42)

# ------------------------- 2. Generate Nodes -------------------------
def generate_nodes(n, axis='x'):
    if axis == 'x':
        x = np.random.normal(1000, 400, n)
        y = np.random.choice([500, 1000, 1500], size=n)
    else:
        y = np.random.normal(1000, 400, n)
        x = np.random.choice([500, 1000, 1500], size=n)
    v = np.clip(np.random.normal(13, 5, n), 0, 25)
    d = np.random.choice([0, np.pi], size=n)
    w = np.clip((np.random.pareto(2, n) + 1) * 3, 1, 10)
    return [{'x': x[i], 'y': y[i], 'v': v[i], 'd': d[i], 'w': w[i]} for i in range(n)]

CVs = generate_nodes(N_CV, 'x')
MGs = generate_nodes(N_MG, 'y')

# ------------------------- 3. Connection Matrix -------------------------
connect_matrix = np.zeros((N_CV, N_MG))
for i in range(N_CV):
    for j in range(N_MG):
        dist = np.hypot(CVs[i]['x'] - MGs[j]['x'], CVs[i]['y'] - MGs[j]['y'])
        if dist <= r and abs(CVs[i]['v'] - MGs[j]['v']) <= V_max and abs(CVs[i]['d'] - MGs[j]['d']) <= DIRECTION_TOLERANCE:
            connect_matrix[i, j] = 1

# ------------------------- 4. COP Algorithm (Heuristic) -------------------------
def solve_COP():
    assigned = [-1] * N_CV
    for i in range(N_CV):
        for j in range(N_MG):
            if connect_matrix[i, j] == 1:
                assigned[i] = j
                break
    connected = sum(1 for a in assigned if a != -1)
    load = sum(CVs[i]['w'] for i in range(N_CV) if assigned[i] != -1)
    return connected, load

# ------------------------- 5. WSA-like Heuristic -------------------------
def solve_WSA_heuristic(alpha=0.7, beta=0.3):
    assigned = [-1] * N_CV
    Y_matrix = np.zeros((N_CV, N_CV))
    for i in range(N_CV):
        best_j = -1
        best_score = float('inf')
        for j in range(N_MG):
            if connect_matrix[i, j] == 1:
                conflicts = sum(1 for ii in range(N_CV) if assigned[ii] == j and i != ii)
                score = alpha * (1 if assigned[i] == -1 else 0) + beta * conflicts * CVs[i]['w']
                if score < best_score:
                    best_score = score
                    best_j = j
        assigned[i] = best_j

    for i1 in range(N_CV):
        for i2 in range(N_CV):
            if assigned[i1] == assigned[i2] and assigned[i1] != -1 and i1 != i2:
                Y_matrix[i1][i2] = 1

    connected = sum(1 for a in assigned if a != -1)
    load = sum(CVs[i1]['w'] * Y_matrix[i1][i2] for i1 in range(N_CV) for i2 in range(N_CV))
    return connected, load

# ------------------------- 6. GTA-like Heuristic -------------------------
def solve_GTA_heuristic():
    wsa_conn1, _ = solve_WSA_heuristic(alpha=1, beta=0)
    _, wsa_load2 = solve_WSA_heuristic(alpha=0, beta=1)

    best_obj = -float('inf')
    best_result = (0, 0)
    for a in np.linspace(0, 1, 11):
        conn, load = solve_WSA_heuristic(alpha=a, beta=1 - a)
        obj = (wsa_conn1 - conn) * (wsa_load2 - load)
        if obj > best_obj:
            best_obj = obj
            best_result = (conn, load)
    return best_result

# ------------------------- 7. Run All Algorithms -------------------------
wsa_conn, wsa_load = solve_WSA_heuristic()
gta_conn, gta_load = solve_GTA_heuristic()
cop_conn, cop_load = solve_COP()

# ------------------------- 8. Plot Results -------------------------
algorithms = ['WSA', 'GTA', 'COP']
cv_values = [wsa_conn, gta_conn, cop_conn]
load_values = [wsa_load, gta_load, cop_load]

fig, axs = plt.subplots(1, 2, figsize=(12, 5))
axs[0].bar(algorithms, cv_values, color=['skyblue', 'lightgreen', 'orange'])
axs[0].set_title('Connected CVs by Algorithm')
axs[0].set_ylabel('Number of CVs')

axs[1].bar(algorithms, load_values, color=['skyblue', 'lightgreen', 'orange'])
axs[1].set_title('Traffic Load on MGs')
axs[1].set_ylabel('Total Load')

plt.suptitle('Gateway Selection Algorithms Comparison (Heuristic Version)')
plt.tight_layout()
plt.show()

# ------------------------- 9. Save to Excel -------------------------
df = pd.DataFrame({
    "Algorithm": algorithms,
    "Connected_CVs": cv_values,
    "Traffic_Load": load_values
})
excel_path = "gateway_selection_results.xlsx"
df.to_excel(excel_path, index=False)
print("📁 Results saved to:", excel_path)

# ------------------------- 10. Final Print -------------------------
print("\n📊 Final Results:")
for name, conn, load in zip(algorithms, cv_values, load_values):
    print(f"{name}: Connected CVs = {conn}, Load = {load:.2f}")
