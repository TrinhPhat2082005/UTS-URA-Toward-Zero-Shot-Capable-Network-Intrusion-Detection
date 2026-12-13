"""SHAP waterfall of one alert [I1]."""


def save_waterfall(shap_vector, model_input, feature_names, proba, out_png, base_value=0.0):
    """Draw the 11 largest contributions and the rest as one bar. The value next to each feature name is the scaled
    input of the model, which is what the contribution explains; raw values are in the flow record."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    expl = shap.Explanation(
        values=shap_vector,
        base_values=float(base_value),
        data=model_input,
        feature_names=list(feature_names),
    )
    plt.figure(figsize=(7.5, 5))
    shap.plots.waterfall(expl, max_display=12, show=False)
    plt.title(f"Layer 1 attribution (p_attack = {proba:.3f})", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close("all")
    return out_png
