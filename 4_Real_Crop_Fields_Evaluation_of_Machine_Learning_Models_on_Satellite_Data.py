import json
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

# Dati veri: campi agricoli del Noordoostpolder (Paesi Bassi) visti dal satellite il 12 giugno 2025.
# Per ogni campo ci sono 5 indici misurati e la coltura dichiarata dall'agricoltore (vedi data/prepare_fields.py)
features = ['NDVI', 'MSI', 'CIre', 'BSI', 'NIR']
AREA = (5.62, 52.67, 5.84, 52.78) # Longitudine e latitudine
MAP_AREA = (5.649, 52.714, 5.7232, 52.7589) # Parte mostrata nella mappa, circa 5 x 5 km

with open('data/fields.geojson', encoding='utf-8') as f:
    fields = json.load(f)['features']
X = np.array([[field['properties'][name] for name in features] for field in fields])
crops = np.array([field['properties']['crop'] for field in fields])

# Etichette di classe: 1 = patate (Aardappelen), 0 = tutte le altre colture
y_class = np.char.startswith(crops, 'Aardappelen').astype(int)

# Centro di ogni campo
rings = [np.array(field['geometry']['coordinates'][0]) for field in fields]
center = np.array([ring.mean(axis=0) for ring in rings])

# Definizione dei modelli
models = {
    "FLDA": LinearDiscriminantAnalysis(),
    "QDA": make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis()),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(),
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "Neural Network": make_pipeline(StandardScaler(), MLPClassifier(max_iter=1000)),
}

np.random.seed(42)

# 1. L'area è divisa in 12 zone: a turno una zona fa da test e le altre 11 da training.
#    Campi vicini si somigliano, quindi mescolarli darebbe risultati troppo ottimisti
column = ((center[:, 0] - AREA[0]) / (AREA[2] - AREA[0]) * 4).astype(int).clip(0, 3)
row = ((center[:, 1] - AREA[1]) / (AREA[3] - AREA[1]) * 3).astype(int).clip(0, 2)
zone = row * 4 + column
n_zones = 12

accuracies = {}
rows = []
for name, model in models.items():
    y_pred = np.zeros_like(y_class)
    for z in range(n_zones):
        model.fit(X[zone != z], y_class[zone != z])
        y_pred[zone == z] = model.predict(X[zone == z])
    accuracies[name] = np.array([np.mean(y_pred[zone == z] == y_class[zone == z]) for z in range(n_zones)])
    rows.append((name, np.mean(y_pred == y_class), np.std(accuracies[name], ddof=1), np.mean(y_pred[y_class == 1]), np.mean(y_pred[y_class == 0])))
results = pd.DataFrame(rows, columns=['Model', 'Accuracy', 'Std Between Zones', 'Potatoes Found', 'False Potatoes']).set_index('Model')
baseline = 1 - np.mean(y_class) # Rispondere sempre "niente patate"

# 2. Il modello migliore è davvero migliore? Stesso test t corretto dello script 3
best = results['Accuracy'].idxmax()
for name in models:
    diff = accuracies[best] - accuracies[name]
    std_err = np.sqrt((1 / n_zones + 1 / (n_zones - 1)) * np.var(diff, ddof=1))
    results.loc[name, 'P-value'] = np.nan if name == best else min(1, 2 * t.sf(abs(np.mean(diff) / std_err), n_zones - 1) * (len(models) - 1))
print(f"Fields: {len(fields)}, potatoes: {y_class.sum()}, always 'no potatoes': {baseline:.3f}")
print(results.round(3))
results.to_csv('results/4_real_fields.csv')

# 3. Mappa: i modelli imparano da tutti i campi fuori dalla mappa e rispondono su quelli dentro
shown = (center[:, 0] > MAP_AREA[0]) & (center[:, 0] < MAP_AREA[2]) & (center[:, 1] > MAP_AREA[1]) & (center[:, 1] < MAP_AREA[3])
answers = {name: model.fit(X[~shown], y_class[~shown]).predict(X[shown]) for name, model in models.items()}
print(f"\nFields in the map: {shown.sum()}")
for name, answer in answers.items():
    print(f"{name}: {np.sum(answer != y_class[shown])} wrong")

fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
photo = plt.imread('web/satellite.webp')
polygons = [rings[i] for i in np.flatnonzero(shown)]
yellow, blue, wrong_red = '#ffd43b', '#1c4f8f', '#e01e37'
panels = [('Satellite, 12 June 2025', None), ('Declared by the farmers', y_class[shown])] + list(answers.items())
for ax, (title, answer) in zip(axes.flat, panels):
    ax.imshow(photo, extent=(MAP_AREA[0], MAP_AREA[2], MAP_AREA[1], MAP_AREA[3]), aspect='auto')
    if answer is not None:
        wrong = answer != y_class[shown]
        colors = np.where(wrong, wrong_red, np.where(answer == 1, yellow, blue))
        ax.add_collection(PolyCollection(polygons, facecolors=colors, edgecolors='white', linewidths=0.4, alpha=0.85))
        title += f': {wrong.sum()} of {shown.sum()} wrong' if title in models else ''
    ax.set_xlim(MAP_AREA[0], MAP_AREA[2])
    ax.set_ylim(MAP_AREA[1], MAP_AREA[3])
    ax.set_title(title)
    ax.axis('off')
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (yellow, blue, wrong_red)]
fig.legend(handles, ['Potatoes', 'Another crop', 'Wrong answer'], loc='lower center', ncol=3, frameon=False, fontsize=12)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig('results/4_real_fields.png', dpi=90)
plt.show()

# 4. Stessa mappa in GeoJSON (GitHub la mostra su una mappa vera) e dati per la pagina
english = {
    'Aardappelen, poot NAK': 'Seed potatoes', 'Aardappelen, consumptie': 'Potatoes', 'Aardappelen, bestrijdingsmaatregel AM': 'Potatoes',
    'Uien, gele zaai-': 'Onions', 'Uien, zilver-': 'Onions', 'Uien, rode zaai-': 'Onions', 'Uien, poot en plant, 1e jaars': 'Onions',
    'Tarwe, winter-': 'Winter wheat', 'Tarwe, zomer-': 'Spring wheat', 'Gerst, winter-': 'Winter barley', 'Gerst, zomer-': 'Spring barley',
    'Bieten, suiker-': 'Sugar beet', 'Witlofwortel, productie': 'Chicory', 'Witlofwortel, zaden en opkweekmateriaal': 'Chicory', 'Winterpeen, productie': 'Carrots',
    'Tulp, bloembollen en -knollen': 'Tulips', 'Lelie, bloembollen en -knollen': 'Lilies', 'Pioenroos, droogbloemen': 'Peonies', 'Pioenroos, overige bloemkwekerijgewassen': 'Peonies',
    'Grasland, tijdelijk': 'Grass', 'Grasland, blijvend': 'Grass', 'Engels raaigras, graszaad': 'Ryegrass', 'Vlas, vezel-': 'Flax', 'Mais, snij-': 'Maize',
    'Luzerne': 'Alfalfa', 'Sojabonen': 'Soybeans', 'Bonen, veld- (onder andere duiven-, paarden-, wierbonen)': 'Field beans',
    'Erwten (droog te oogsten)': 'Peas', 'Erwten, groene/gele (groen te oogsten)': 'Peas', 'Bladrammenas': 'Fodder radish', 'Knolselderij, productie': 'Celeriac',
    'Koolzaad, zomer (incl. boterzaad)': 'Rapeseed', 'Koolzaad, winter (incl. boterzaad)': 'Rapeseed', 'Japanse haver': 'Black oats', 'Blauwmaanzaad': 'Poppy seed',
    'Vruchtbomen, onderstammen, open grond': 'Fruit trees',
}
# Toglie i punti che non cambiano la forma del contorno (algoritmo di Douglas-Peucker)
def simplify(points, tolerance=1.5):
    a, b = points[0], points[-1]
    length = np.hypot(*(b - a))
    offset = points - a
    if length == 0: # Contorno chiuso: conta la distanza dal primo punto
        distance = np.hypot(offset[:, 0], offset[:, 1])
    else:
        distance = np.abs(offset[:, 0] * (b - a)[1] - offset[:, 1] * (b - a)[0]) / length
    k = np.argmax(distance)
    if distance[k] <= tolerance:
        return [a, b]
    return simplify(points[:k + 1], tolerance)[:-1] + simplify(points[k:], tolerance)

map_features, page_fields = [], []
for k, i in enumerate(np.flatnonzero(shown)):
    right = answers[best][k] == y_class[i]
    crop = english.get(crops[i], str(crops[i]))
    fill = wrong_red if not right else yellow if y_class[i] else blue
    properties = {'Declared crop': crop, **{name: 'Potatoes' if answer[k] else 'Another crop' for name, answer in answers.items()}, 'fill': fill, 'fill-opacity': 0.6, 'stroke': '#ffffff', 'stroke-width': 1}
    map_features.append({'type': 'Feature', 'properties': properties, 'geometry': fields[i]['geometry']})
    # Nella pagina: posizione da 0 a 1000 dentro la fotografia, senza i punti allineati con i vicini
    points = np.column_stack([(rings[i][:, 0] - MAP_AREA[0]) / (MAP_AREA[2] - MAP_AREA[0]), (MAP_AREA[3] - rings[i][:, 1]) / (MAP_AREA[3] - MAP_AREA[1])]) * 1000
    kept = simplify(points)[:-1]
    page_fields.append([crop, int(y_class[i]), ''.join(str(answer[k]) for answer in answers.values()), X[i].round(2).tolist(), 'M' + 'L'.join(f'{x:.0f} {y:.0f}' for x, y in kept) + 'Z'])
with open('results/4_map.geojson', 'w', encoding='utf-8') as f:
    f.write('{"type": "FeatureCollection", "features": [\n' + ',\n'.join(json.dumps(x) for x in map_features) + '\n]}\n')

page = {'fields': len(fields), 'zones': n_zones, 'baseline': round(float(baseline), 4), 'features': features,
        'models': [{'name': name, 'accuracy': round(float(row['Accuracy']), 4), 'std': round(float(row['Std Between Zones']), 4), 'found': round(float(row['Potatoes Found']), 4)} for name, row in results.iterrows()],
        'map': page_fields}
with open('web/fields.js', 'w', encoding='utf-8') as f:
    f.write('const FIELDS = ' + json.dumps(page) + ';\n')
