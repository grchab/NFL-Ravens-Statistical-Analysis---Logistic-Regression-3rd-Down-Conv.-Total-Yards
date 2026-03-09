import pandas as pd
import numpy as np
from numpy.linalg import inv
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.calibration import calibration_curve

# Load dataset
df = pd.read_csv(r"C:\Users\gabra\data\NFL Ravens\Lamar Ravens\Ravens 2018-24\Ravens_2018_2024_3rdDwnCon_TotYds.csv")

# Define features and target
X = df[["ThirdDownPct", "TotalYards"]]
X = sm.add_constant(X)
y = df["WinBinary"]

# Fit logistic regression
model = sm.Logit(y, X).fit()
print(model.summary())
df["PredictedProbability"] = model.predict(X)

# Binned calibration data
df["PredictedBin"] = pd.cut(df["PredictedProbability"], bins=np.arange(0, 1.1, 0.1), include_lowest=True)
calibration = df.groupby("PredictedBin").agg(
    ActualWinRate=("WinBinary", "mean"),
    AvgPredicted=("PredictedProbability", "mean")
).reset_index()

#View results of first 3 games
print("Results from first 3 games:")
df["LogOdds"] = model.predict(X, which="linear")
print(df[["ThirdDownPct", "TotalYards", "LogOdds", "PredictedProbability", "WinBinary"]].head(3))

# Track Newton-Raphon iterations
def run_newton_raphson_until_converged(X, y, tol=1e-6, max_iter=100):
    beta = np.zeros(X.shape[1])
    history = []

    for i in range(max_iter):
        z = X @ beta
        pi = 1 / (1 + np.exp(-z))
        gradient = X.T @ (y - pi)
        W_diag = pi * (1 - pi)
        W = np.diag(W_diag)
        hessian = -X.T @ W @ X
        update = inv(hessian) @ gradient
        beta_new = beta - update

        history.append({
            "Iteration": i + 1,
            "Beta": beta.copy(),
            "Gradient": gradient.copy(),
            "Update (Δβ)": update.copy(),
            "New Beta": beta_new.copy()
        })

        if np.linalg.norm(update) < tol:
            print(f"✅ Converged at iteration {i + 1}")
            break

        beta = beta_new

    return history

print("\n--- Newton-Raphson Manual Iterations ---\n")
X_np = X.values  # Convert to NumPy for matrix math
y_np = y.values

nr_history = run_newton_raphson_until_converged(X_np, y_np)

for step in nr_history:
    print(f"Iteration {step['Iteration']}")
    print("Initial β:", step["Beta"])
    print("Gradient:", step["Gradient"])
    print("Update Δβ:", step["Update (Δβ)"])
    print("New β:", step["New Beta"])
    print()


# 1. SCATTER
plt.figure()
sns.scatterplot(data=df, x="ThirdDownPct", y="TotalYards", hue="WinBinary", palette="coolwarm")
plt.title("Scatter: 3rd Down % vs Total Yards")
plt.xlabel("3rd Down Conversion %")
plt.ylabel("Total Offensive Yards")
plt.show()

# 2. HEATMAP
df["TD_bin"] = pd.cut(df["ThirdDownPct"], bins=5)
df["Yards_bin"] = pd.cut(df["TotalYards"], bins=5)
heatmap_data = df.pivot_table(index="TD_bin", columns="Yards_bin", values="WinBinary", aggfunc="mean")
plt.figure()
sns.heatmap(heatmap_data, annot=True, cmap="Blues", fmt=".2f")
plt.gca().invert_yaxis()
plt.title("Heatmap: Win Rate by Binned Efficiency & Yards")
plt.xlabel("Total Yards (Binned)")
plt.ylabel("3rd Down % (Binned)")
plt.show()

# 3. CALIBRATION CURVE
prob_true, prob_pred = calibration_curve(y, df["PredictedProbability"], n_bins=6)
plt.figure()
plt.plot(prob_pred, prob_true, marker='o', label="Model")
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label="Perfectly Calibrated")
plt.title("Calibration Curve: Predicted vs Actual Win Rate")
plt.xlabel("Predicted Win Probability")
plt.ylabel("Actual Win Rate")
plt.legend()
plt.show()

# 4. Marginal Effect of 3rd Down Efficiency (Hold TotalYards Constant)
# --- Prep ---
cov_matrix = model.cov_params()      # covariance of β's
z_score    = 1.96                    # for 95% CI

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Range & constant
td_range = np.linspace(df["ThirdDownPct"].min(),
                       df["ThirdDownPct"].max(), 100)
mean_ty  = df["TotalYards"].mean()

# Build exog for marginal effect
X_marg_td = pd.DataFrame({
    "const": 1,
    "ThirdDownPct": td_range,
    "TotalYards": mean_ty
})

# 1) Log-odds prediction
linear_pred_td = model.predict(X_marg_td, which="linear")

# 2) SE on log-odds scale
se_td = []
for _, row in X_marg_td.iterrows():
    se_td.append(np.sqrt(row @ cov_matrix.values @ row.T))
se_td = np.array(se_td)

# 3) Sigmoid → probability + CI
pred_prob_td = sigmoid(linear_pred_td)
upper_td     = sigmoid(linear_pred_td +  z_score * se_td)
lower_td     = sigmoid(linear_pred_td -  z_score * se_td)

# 4) Plot
plt.figure(figsize=(8,5))
plt.plot(td_range,     pred_prob_td, color='blue', label='Predicted Win Prob')
plt.fill_between(td_range, lower_td, upper_td, color='blue', alpha=0.3,
                 label='95% Confidence')
plt.title("Marginal Effect of 3rd Down Efficiency")
plt.xlabel("3rd Down Conversion Rate")
plt.ylabel("Win Probability")
plt.ylim(0,1)
plt.legend()
plt.grid(True)
plt.show()


# 5. Marginal Effect of Total Yards (Hold 3rd Down % Constant)
# --- Prep (if not already done) ---
cov_matrix = model.cov_params()
z_score    = 1.96

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Range & constant
ty_range = np.linspace(df["TotalYards"].min(),
                       df["TotalYards"].max(), 100)
mean_td  = df["ThirdDownPct"].mean()

# Build exog for marginal effect
X_marg_ty = pd.DataFrame({
    "const": 1,
    "ThirdDownPct": mean_td,
    "TotalYards": ty_range
})

# 1) Log-odds prediction
linear_pred_ty = model.predict(X_marg_ty, which="linear")

# 2) SE on log-odds scale
se_ty = []
for _, row in X_marg_ty.iterrows():
    se_ty.append(np.sqrt(row @ cov_matrix.values @ row.T))
se_ty = np.array(se_ty)

# 3) Sigmoid → probability + CI
pred_prob_ty = sigmoid(linear_pred_ty)
upper_ty     = sigmoid(linear_pred_ty +  z_score * se_ty)
lower_ty     = sigmoid(linear_pred_ty -  z_score * se_ty)

# 4) Plot
plt.figure(figsize=(8,5))
plt.plot(ty_range,     pred_prob_ty, color='green', label='Predicted Win Prob')
plt.fill_between(ty_range, lower_ty, upper_ty, color='green', alpha=0.3,
                 label='95% Confidence')
plt.title("Marginal Effect of Total Yards")
plt.xlabel("Total Yards")
plt.ylabel("Win Probability")
plt.ylim(0,1)
plt.legend()
plt.grid(True)
plt.show()

# 6. HISTOGRAM OF PREDICTED PROBABILITIES
plt.figure()
sns.histplot(df["PredictedProbability"], bins=10, color="purple")
plt.title("Histogram of Predicted Win Probabilities")
plt.xlabel("Predicted Win Probability")
plt.ylabel("Count of Games")
plt.show()

# 7. CONFUSION MATRIX
df["PredictedClass"] = (df["PredictedProbability"] >= 0.5).astype(int)
cm = confusion_matrix(y, df["PredictedClass"])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Loss", "Win"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix (Threshold = 0.5)")
plt.show()
