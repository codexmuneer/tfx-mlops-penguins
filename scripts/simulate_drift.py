import pandas as pd, os
src = os.path.join('data', 'penguins.csv')
dst = os.path.join('data', 'penguins_drifted.csv')
if not os.path.exists(src):
    print('Place your penguins.csv in data/ and re-run this script.')
    raise SystemExit(1)
df = pd.read_csv(src)
# shift flipper length upward for a random half of rows
idx = df.sample(frac=0.5).index
df.loc[idx, 'flipper_length_mm'] = df.loc[idx, 'flipper_length_mm'] + 10.0
df.to_csv(dst, index=False)
print('Drifted CSV written to', dst)
