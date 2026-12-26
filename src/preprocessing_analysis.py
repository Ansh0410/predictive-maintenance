from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def build_pipeline(estimator, scaling=False):

    scaler = (
        StandardScaler()
        if scaling
        else "passthrough"
    )

    pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        ("scaler", scaler),

        ("classifier", estimator)
    ])

    return pipeline