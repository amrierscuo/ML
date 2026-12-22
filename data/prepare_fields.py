# Scarica i dati veri e crea data/fields.geojson e web/satellite.webp (i due file sono già nel repository).
# Serve anche: pip install rasterio pillow
import os
import json
import urllib.request
import numpy as np
import rasterio
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds, transform_geom
from rasterio.windows import from_bounds as window_from_bounds

AREA = (5.62, 52.67, 5.84, 52.78) # Noordoostpolder, Paesi Bassi (longitudine e latitudine)
MAP_AREA = (5.649, 52.714, 5.7232, 52.7589) # Parte mostrata nella mappa, circa 5 x 5 km
FIELDS_URL = 'https://api.pdok.nl/rvo/gewaspercelen/ogc/v1/collections/brpgewas/items?f=json&limit=1000&bbox=' + ','.join(map(str, AREA))
IMAGE_URL = 'https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/sentinel-2-c1-l2a/31/U/FU/2025/6/S2A_T31UFU_20250612T103656_L2A/'
bands = {'blue': 'B02', 'green': 'B03', 'red': 'B04', 'rededge': 'B05', 'nir': 'B08', 'swir': 'B11', 'scl': 'SCL'}

# 1. Campi con la coltura dichiarata dagli agricoltori
fields = []
url = FIELDS_URL
while url:
    page = json.load(urllib.request.urlopen(url, timeout=60))
    fields += page['features']
    url = next((link['href'] for link in page['links'] if link['rel'] == 'next'), None)
fields = [f for f in fields if f['properties']['category'] in ('Bouwland', 'Grasland')] # Seminativi e prati
print(f"Fields: {len(fields)}")

# 2. Immagine Sentinel-2 del 12 giugno 2025: si legge solo la zona che serve, non tutta l'immagine
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
image = {}
for name, band in bands.items():
    with rasterio.open(IMAGE_URL + band + '.tif') as src:
        crs = src.crs
        bounds = [round(v / 20) * 20 for v in transform_bounds('EPSG:4326', crs, *AREA)]
        shape = (int(bounds[3] - bounds[1]) // 10, int(bounds[2] - bounds[0]) // 10) # 10 metri per pixel
        image[name] = src.read(1, window=window_from_bounds(*bounds, src.transform), out_shape=shape)
    print(name, image[name].shape)
transform = from_bounds(*bounds, shape[1], shape[0])
scl = image.pop('scl')
image = {name: values * 0.0001 - 0.1 for name, values in image.items()} # Da numeri interi a riflettanza
blue, green, red, rededge, nir, swir = image.values()

# 3. Indici: gli stessi temi dei dati sintetici, ma misurati
indices = {
    'NDVI': (nir - red) / (nir + red),                                         # Quantità di vegetazione
    'MSI': swir / nir,                                                         # Stress idrico
    'CIre': nir / rededge - 1,                                                 # Clorofilla
    'BSI': ((swir + red) - (nir + blue)) / ((swir + red) + (nir + blue)),      # Suolo nudo
    'NIR': nir,                                                                # Densità delle foglie
}

# 4. Media di ogni indice dentro ogni campo, senza i pixel del bordo che contengono anche il campo vicino
shapes = [(transform_geom('EPSG:4326', crs, f['geometry']), i + 1) for i, f in enumerate(fields)]
labels = rasterize(shapes, out_shape=shape, transform=transform, dtype='int32')
inside = labels.copy()
for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
        inside[np.roll(labels, (dy, dx), (0, 1)) != labels] = 0
inside[[0, -1]] = 0
inside[:, [0, -1]] = 0
inside[(scl != 4) & (scl != 5)] = 0 # Solo vegetazione e suolo: niente nuvole, ombre o acqua
count = np.bincount(inside.ravel(), minlength=len(fields) + 1)

features = []
means = {name: np.bincount(inside.ravel(), values.ravel(), len(fields) + 1) / np.maximum(count, 1) for name, values in indices.items()}
for i, field in enumerate(fields, 1):
    if count[i] < 40: # Troppo piccolo per avere una media affidabile
        continue
    rings = [[[round(x, 5), round(y, 5)] for x, y, *_ in ring] for ring in field['geometry']['coordinates']]
    properties = {'crop': field['properties']['gewas'], **{name: round(float(values[i]), 4) for name, values in means.items()}}
    features.append({'type': 'Feature', 'properties': properties, 'geometry': {'type': 'Polygon', 'coordinates': rings}})
with open('data/fields.geojson', 'w', encoding='utf-8') as f:
    f.write('{"type": "FeatureCollection", "features": [\n' + ',\n'.join(json.dumps(x, ensure_ascii=False) for x in features) + '\n]}\n')
print(f"Fields saved: {len(features)}")

# 5. Fotografia della zona della mappa, con longitudine e latitudine come assi
size = 900
photo = np.zeros((3, size, size))
for k, values in enumerate((red, green, blue)):
    reproject(values, photo[k], src_transform=transform, src_crs=crs, dst_transform=from_bounds(*MAP_AREA, size, size), dst_crs='EPSG:4326', resampling=rasterio.enums.Resampling.cubic)
photo = np.clip(photo / 0.22, 0, 1) ** 0.7
Image.fromarray((photo.transpose(1, 2, 0) * 255).astype('uint8')).save('web/satellite.webp', quality=88)
