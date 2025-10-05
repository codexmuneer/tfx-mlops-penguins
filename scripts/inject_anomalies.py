import pandas as pd, numpy as np, os
src = os.path.join('data', 'penguins.csv')
dst = os.path.join('data', 'penguins_anomalous.csv')
if not os.path.exists(src):
    print('Place your penguins.csv in data/ and re-run this script.')
    raise SystemExit(1)
df = pd.read_csv(src)
# introduce missing values
df.loc[df.sample(frac=0.05).index, 'culmen_length_mm'] = np.nan
# introduce wrong types in flipper_length_mm
idx = df.sample(frac=0.03).index
df.loc[idx, 'flipper_length_mm'] = 'unknown'
# out of range body_mass_g
idx2 = df.sample(frac=0.02).index
df.loc[idx2, 'body_mass_g'] = df['body_mass_g'] * 1000
df.to_csv(dst, index=False)
print('Anomalous CSV written to', dst)
