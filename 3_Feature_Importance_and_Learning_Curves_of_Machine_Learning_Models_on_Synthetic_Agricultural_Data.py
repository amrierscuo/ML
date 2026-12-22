import os
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import seaborn as sns
import matplotlib.pyplot as plt

features = ['NDVI', 'WSI', 'CCI', 'SRI', 'LFI']

# Generazione del dataset fittizio, stessa logica degli script 1 e 2
def make_data(n_samples):
    X = np.random.normal(loc=[0.6, 0.4, 0.5, 0.3, 0.7], scale=0.1, size=(n_samples, 5))
    y_class = ((X[:, 0] < 0.5) | (X[:, 1] > 0.5) | (X[:, 2] < 0.4)).astype(int)
    X[::10] = np.nan # Una riga su 10 perde tutti e 5 gli indici
    return X, y_class

# Riempimento con la media del solo training set
def fill(X_train, X_test):
    media = np.nanmean(X_train, axis=0)
    return np.where(np.isnan(X_train), media, X_train), np.where(np.isnan(X_test), media, X_test)

# Definizione dei modelli
models = {
    "FLDA": LinearDiscriminantAnalysis(),
    "QDA": QuadraticDiscriminantAnalysis(),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(),
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "Neural Network": make_pipeline(StandardScaler(), MLPClassifier(max_iter=1000)),
}

np.random.seed(42)
os.makedirs('results', exist_ok=True)

# 1. Accuratezza e importanza degli indici, su divisioni diverse degli stessi 200 campioni
n_runs = 30
X, y_class = make_data(200)
accuracies = {name: [] for name in models}
importances = {name: [] for name in models}

for run in range(n_runs):
    X_train, X_test, y_class_train, y_class_test = train_test_split(X, y_class, test_size=0.3, random_state=run, stratify=y_class)
    X_train, X_test = fill(X_train, X_test)
    for name, model in models.items():
        model.fit(X_train, y_class_train)
        accuracies[name].append(model.score(X_test, y_class_test))
        # Quanta accuratezza si perde mescolando i valori di un solo indice
        importances[name].append(permutation_importance(model, X_test, y_class_test, n_repeats=3).importances_mean)

importance_df = pd.DataFrame({name: np.mean(values, axis=0) for name, values in importances.items()}, index=features).T
print("Accuracy lost when one index is shuffled:")
print(importance_df.round(3))

# 2. Il modello migliore è davvero migliore? Test t corretto (Nadeau e Bengio, 2003):
#    le divisioni condividono molti campioni, il test t normale darebbe differenze troppo sicure
best = max(accuracies, key=lambda name: np.mean(accuracies[name]))
comparison = []
for name in models:
    if name == best:
        continue
    diff = np.array(accuracies[best]) - np.array(accuracies[name])
    std_err = np.sqrt((1 / n_runs + len(y_class_test) / len(y_class_train)) * np.var(diff, ddof=1))
    p_value = 2 * t.sf(abs(np.mean(diff) / std_err), n_runs - 1)
    # Bonferroni: con 5 confronti il p-value si moltiplica per 5
    comparison.append((name, np.mean(diff), std_err, min(1, p_value * (len(models) - 1))))

comparison_df = pd.DataFrame(comparison, columns=['Model', 'Difference', 'Standard Error', 'P-value'])
print(f"\nDifference in accuracy between {best} and the other models:")
print(comparison_df)

# 3. Curva di apprendimento: training set sempre più grandi, test su 5000 campioni nuovi
sizes = [50, 100, 200, 500, 1000, 2000]
n_repeats = 5
curves = {name: np.zeros((n_repeats, len(sizes))) for name in models}

for repeat in range(n_repeats):
    X_new, y_new = make_data(5000)
    for k, size in enumerate(sizes):
        X_big, y_big = make_data(size)
        X_train, X_test = fill(X_big, X_new)
        for name, model in models.items():
            model.fit(X_train, y_big)
            curves[name][repeat, k] = model.score(X_test, y_new)

# Probabilità della classe 0: tutte e tre le soglie rispettate, ognuna a una deviazione standard dalla media
p_zero = 0.8413447 ** 3
# Accuratezza massima possibile: sulle righe vuote (1 su 10) si può solo rispondere la classe più comune
ceiling = 0.9 + 0.1 * p_zero

curve_df = pd.DataFrame({name: values.mean(axis=0) for name, values in curves.items()}, index=sizes).T
print("\nAccuracy with larger and larger training sets:")
print(curve_df.round(3))
print(f"Highest possible accuracy: {ceiling:.3f}")

# Grafici
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.heatmap(importance_df, annot=True, fmt='.2f', cmap='Greens', vmin=0, ax=axes[0])
axes[0].set_title('Accuracy Lost When One Index Is Shuffled')
for name, values in curves.items():
    axes[1].errorbar(sizes, values.mean(axis=0), yerr=values.std(axis=0), marker='o', label=name)
axes[1].axhline(ceiling, color='gray', linestyle='--', label='Highest possible')
axes[1].set_xscale('log')
axes[1].set_xticks(sizes, sizes)
axes[1].set_xlabel('Training samples')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Learning Curves')
axes[1].legend(bbox_to_anchor=(1.02, 1), loc='upper left')
axes[1].grid(True)
plt.tight_layout()
plt.savefig('results/3_importance_and_learning_curves.png', dpi=100, bbox_inches='tight')
plt.show()

# Salvataggio delle tabelle e dei dati per la pagina web
importance_df.to_csv('results/3_importance.csv')
comparison_df.to_csv('results/3_comparison.csv', index=False)
curve_df.to_csv('results/3_learning_curves.csv')
data = {
    'features': features,
    'sizes': sizes,
    'ceiling': round(ceiling, 4),
    'baseline': round(max(np.bincount(y_class)) / len(y_class), 4),
    'runs': n_runs,
    'best': best,
    'models': [{
        'name': name,
        'mean': round(float(np.mean(accuracies[name])), 4),
        'std': round(float(np.std(accuracies[name])), 4),
        'importance': importance_df.loc[name].round(4).tolist(),
        'curve': curve_df.loc[name].round(4).tolist(),
    } for name in models],
}
with open('web/results.js', 'w') as f:
    f.write('const RESULTS = ' + json.dumps(data) + ';\n')
