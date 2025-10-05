import os
import tensorflow as tf
import tensorflow_transform as tft

def _input_fn(file_pattern, tf_transform_output, batch_size=32, is_training=True):
    """Creates a tf.data dataset reading TFRecords of transformed examples."""
    transformed_feature_spec = tf_transform_output.transformed_feature_spec().copy()
    label_key = 'species'
    # label will be an int64 scalar after tft.compute_and_apply_vocabulary
    if label_key in transformed_feature_spec:
        label_spec = transformed_feature_spec.pop(label_key)
    else:
        raise ValueError('Label key not found in transformed spec: {}'.format(label_key))

    def _parse_example(example_proto):
        return tf.io.parse_single_example(example_proto, transformed_feature_spec)

    dataset = tf.data.TFRecordDataset(tf.io.gfile.glob(file_pattern))
    dataset = dataset.map(lambda x: tf.io.parse_single_example(x, tf_transform_output.transformed_feature_spec()), num_parallel_calls=tf.data.AUTOTUNE)

    def _to_features_and_label(record):
        label = tf.cast(record.pop(label_key), tf.int32)
        # convert to dense tensors of expected shapes: many features are scalar
        features = {}
        for k, spec in record.items():
            # parse scalar values into correct shape (some specs are VarLenFeature)
            features[k] = tf.reshape(tf.cast(record[k], tf.float32), [-1]) if isinstance(spec, tf.io.FixedLenFeature) else tf.cast(record[k].values, tf.float32)
        return features, label

    dataset = dataset.map(_to_features_and_label, num_parallel_calls=tf.data.AUTOTUNE)
    if is_training:
        dataset = dataset.shuffle(1000).repeat()
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset

def _build_keras_model():
    # Input layers matching transformed feature names
    inputs = {}
    # numeric features scaled: name ends with _scaled
    numeric_names = ['culmen_length_mm_scaled','culmen_depth_mm_scaled','flipper_length_mm_scaled','body_mass_g_scaled']
    for name in numeric_names:
        inputs[name] = tf.keras.layers.Input(shape=(1,), name=name, dtype=tf.float32)
    # categorical ids
    inputs['island_id'] = tf.keras.layers.Input(shape=(1,), name='island_id', dtype=tf.int32)
    inputs['sex_id'] = tf.keras.layers.Input(shape=(1,), name='sex_id', dtype=tf.int32)

    # embeddings for categorical
    island_emb = tf.keras.layers.Embedding(input_dim=20, output_dim=4)(inputs['island_id'])
    island_emb = tf.keras.layers.Flatten()(island_emb)
    sex_emb = tf.keras.layers.Embedding(input_dim=5, output_dim=2)(inputs['sex_id'])
    sex_emb = tf.keras.layers.Flatten()(sex_emb)

    concat = tf.keras.layers.Concatenate()( [
        inputs['culmen_length_mm_scaled'],
        inputs['culmen_depth_mm_scaled'],
        inputs['flipper_length_mm_scaled'],
        inputs['body_mass_g_scaled'],
        island_emb,
        sex_emb
    ] )
    x = tf.keras.layers.Dense(64, activation='relu')(concat)
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    outputs = tf.keras.layers.Dense(3, activation='softmax')(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model

def run_fn(fn_args):
    """run_fn called by TFX Trainer. Trains and exports a Keras model."""
    tf_transform_output = tft.TFTransformOutput(fn_args.transform_output)
    train_files = fn_args.train_files or []
    eval_files = fn_args.eval_files or []

    train_dataset = _input_fn(file_pattern=train_files, tf_transform_output=tf_transform_output, batch_size=32, is_training=True)
    eval_dataset = _input_fn(file_pattern=eval_files, tf_transform_output=tf_transform_output, batch_size=32, is_training=False)

    model = _build_keras_model()

    # Use steps_per_epoch computed from fn_args
    steps_per_epoch = int(fn_args.train_steps) if getattr(fn_args, 'train_steps', None) else 100
    validation_steps = int(fn_args.eval_steps) if getattr(fn_args, 'eval_steps', None) else 10

    model.fit(train_dataset, epochs=5, steps_per_epoch=steps_per_epoch, validation_data=eval_dataset, validation_steps=validation_steps)

    # Save model as SavedModel for serving
    model.save(fn_args.serving_model_dir, save_format='tf')
