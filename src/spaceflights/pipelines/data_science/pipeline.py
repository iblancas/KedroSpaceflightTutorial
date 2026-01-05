from kedro.pipeline import Node, Pipeline

from .nodes import evaluate_model, split_data, train_model


def create_pipeline(**kwargs) -> Pipeline:
    base_pipline = Pipeline(
        [
            Node(
                func=split_data,
                inputs=["model_input_table", "params:model_options"],
                outputs=["X_train", "X_test", "y_train", "y_test"],
                name="split_data_node",
            ),
            Node(
                func=train_model,
                inputs=["X_train", "y_train"],
                outputs="regressor",
                name="train_model_node",
            ),
            Node(
                func=evaluate_model,
                inputs=["regressor", "X_test", "y_test"],
                outputs="metrics",
                name="evaluate_model_node",
            ),
        ]
    )
    # Pipeline that considers all features
    full_pipeline = Pipeline(
        nodes=base_pipline,
        inputs="model_input_table",
        namespace="full_modelling_pipeline",
    )
    # Pipeline that only considers a reduced subset of the features
    reduced_pipeline = Pipeline(
        nodes=base_pipline,
        inputs="model_input_table",
        namespace="reduced_modelling_pipeline",
    )

    return full_pipeline + reduced_pipeline
