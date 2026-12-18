from pathlib import Path

from explore_data import without_test_dataset


def test_the_test_datasets_file_is_left_out_and_only_it():
    paths = [Path("data/raw") / f"sim_{i}.npy" for i in (1, 5, 50)]

    assert without_test_dataset(paths, "sim_5") == [paths[0], paths[2]]
