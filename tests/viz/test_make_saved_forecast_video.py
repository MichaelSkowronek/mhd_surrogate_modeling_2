from make_saved_forecast_video import panel_labels


def test_a_models_forecasts_are_numbered_only_if_it_has_several():
    forecasts = [
        {"model": "latent_flow", "member": 0},
        {"model": "latent_flow", "member": 1},
        {"model": "hankel_dmd", "member": 0},
        {"model": "dmd", "member": 0},
    ]

    assert panel_labels(forecasts) == [
        "flow matching, sample 1",
        "flow matching, sample 2",
        "Hankel DMD",
        "dmd",
    ]
