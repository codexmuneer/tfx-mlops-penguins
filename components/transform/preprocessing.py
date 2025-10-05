import tensorflow as tf
import tensorflow_transform as tft

# Feature names (as per user's CSV sample)
NUMERIC_FEATURES = [
    'culmen_length_mm',
    'culmen_depth_mm',
    'flipper_length_mm',
    'body_mass_g'
]
CATEGORICAL_FEATURES = [
    'island',
    'sex'
]
LABEL_KEY = 'species'  # species are strings like 'Adelie', 'Gentoo', 'Chinstrap'

def _scale_numeric(x):
    # safe scaling: fill missing with 0 then scale to z-score
    x = tf.cast(x, tf.float32)
    return tft.scale_to_z_score(x)

def preprocessing_fn(inputs):
    outputs = {}
    # Numeric scaling
    for key in NUMERIC_FEATURES:
        # replace missing with 0.0 before scaling (tft handles stddev)
        x = inputs.get(key)
        outputs[key + '_scaled'] = _scale_numeric(x)

    # Categorical: compute vocab and map to ids (including label)
    for key in CATEGORICAL_FEATURES:
        outputs[key + '_id'] = tft.compute_and_apply_vocabulary(inputs[key], num_oov_buckets=1)

    # Label: convert species string to integer ids
    # We map species -> id via compute_and_apply_vocabulary
    outputs[LABEL_KEY] = tft.compute_and_apply_vocabulary(inputs[LABEL_KEY], top_k=None)

    return outputs
