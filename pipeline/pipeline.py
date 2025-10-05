import os
from tfx.orchestration import pipeline
from tfx.orchestration import metadata
from tfx.components import CsvExampleGen, StatisticsGen, SchemaGen, ExampleValidator, Transform, Trainer, Evaluator, Pusher
from tfx.proto import trainer_pb2, pusher_pb2
from tfx.utils.dsl_utils import external_input
from tfx.proto import example_gen_pb2
from tfx.proto import evaluator_pb2 as evaluator_pb2_proto
from pipeline.configs import DATA_ROOT, PIPELINE_ROOT, METADATA_PATH, SERVING_MODEL_DIR, TFX_TEMP_DIR

def create_pipeline(pipeline_name='penguin_tfx_pipeline', csv_input_base=DATA_ROOT):
    examples = external_input(csv_input_base)
    example_gen = CsvExampleGen(input=examples)

    statistics_gen = StatisticsGen(examples=example_gen.outputs['examples'])
    schema_gen = SchemaGen(statistics=statistics_gen.outputs['statistics'])
    example_validator = ExampleValidator(statistics=statistics_gen.outputs['statistics'],
                                         schema=schema_gen.outputs['schema'])

    transform = Transform(examples=example_gen.outputs['examples'],
                          schema=schema_gen.outputs['schema'],
                          module_file=os.path.join(os.path.dirname(__file__), '..', 'components', 'transform', 'preprocessing.py'))

    trainer = Trainer(module_file=os.path.join(os.path.dirname(__file__), '..', 'components', 'trainer', 'trainer.py'),
                      examples=transform.outputs['transformed_examples'],
                      transform_graph=transform.outputs['transform_graph'],
                      schema=schema_gen.outputs['schema'],
                      train_args=trainer_pb2.TrainArgs(num_steps=2000),
                      eval_args=trainer_pb2.EvalArgs(num_steps=200))

    # Simple Evaluator with slicing by 'island'
    from tensorflow_model_analysis import config as tfma_config
    eval_config = tfma_config.EvalConfig(
        model_specs=[tfma_config.ModelSpec(label_key='species')],
        slicing_specs=[tfma_config.SlicingSpec(), tfma_config.SlicingSpec(feature_keys=['island'])]
    )

    evaluator = Evaluator(examples=example_gen.outputs['examples'],
                          model=trainer.outputs['model'],
                          eval_config=eval_config)

    pusher = Pusher(model=trainer.outputs['model'],
                    model_blessing=evaluator.outputs['blessing'],
                    push_destination=pusher_pb2.PushDestination(
                        filesystem=pusher_pb2.PushDestination.Filesystem(base_directory=SERVING_MODEL_DIR)
                    ))

    metadata_connection_config = metadata.sqlite_metadata_connection_config(METADATA_PATH)

    return pipeline.Pipeline(
        pipeline_name=pipeline_name,
        pipeline_root=PIPELINE_ROOT,
        components=[
            example_gen, statistics_gen, schema_gen, example_validator, transform, trainer, evaluator, pusher
        ],
        enable_cache=True,
        metadata_connection_config=metadata_connection_config,
        beam_pipeline_args=["--direct_running_mode=multi_threading", "--direct_num_workers=0"],
    )
