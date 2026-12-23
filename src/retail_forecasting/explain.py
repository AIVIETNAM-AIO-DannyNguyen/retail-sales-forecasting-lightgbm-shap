import numpy as np
import pandas as pd

def explain_tree_model(model, X_test: pd.DataFrame, output_dir):
    """Compute global SHAP importance and one local explanation; requires shap."""
    import shap
    output_dir.mkdir(parents=True, exist_ok=True)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X_test)
    if isinstance(values, list):
        values = values[0]
    base_value = float(np.ravel(explainer.expected_value)[0])
    mean_abs = pd.Series(np.abs(values).mean(axis=0), index=X_test.columns)
    ranking = mean_abs.sort_values(ascending=False)
    ranking.rename("mean_abs_shap").to_csv(output_dir / "global_shap.csv")

    # SHAP additivity is checked on the model's prediction scale (log revenue).
    prediction_log = model.predict(X_test)
    reconstructed = base_value + np.asarray(values).sum(axis=1)
    max_error = float(np.abs(reconstructed - prediction_log).max())

    return {
        "base_value_log": base_value,
        "top_features": ranking.head(12).to_dict(),
        "max_additivity_error": max_error,
        "n_test_rows_explained": int(len(X_test)),
    }
