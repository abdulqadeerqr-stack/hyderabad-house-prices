import sys
from pathlib import Path

import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import NOT_AMENITIES, build, load, project_groups
from predict import make_row


@pytest.fixture(scope="module")
def listings():
    return load()


def test_cleaning(listings):
    assert not listings.duplicated().any()
    assert listings[listings.columns.difference(NOT_AMENITIES)].isin([0, 1]).all().all()


def test_no_project_is_in_both_train_and_test(listings):
    groups = project_groups(listings)
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(listings, groups=groups))
    assert not set(groups.iloc[train]) & set(groups.iloc[test])


def test_bigger_homes_cost_more_and_new_locations_work(listings):
    model = build(Ridge()).fit(listings.drop(columns="Price"), listings["Price"])
    small = make_row(listings, 1000, 2, "Kondapur")
    large = make_row(listings, 2000, 2, "Kondapur")
    assert model.predict(large)[0] > model.predict(small)[0] > 0
    assert model.predict(small.assign(Location="Somewhere new"))[0] > 0


@pytest.mark.parametrize("change", [
    {"area": 0}, {"location": "Atlantis"}, {"amenities": ["Helipad"]},
])
def test_bad_input_is_rejected(listings, change):
    values = {"area": 1000, "bedrooms": 2, "location": "Kondapur"} | change
    with pytest.raises(ValueError):
        make_row(listings, **values)
