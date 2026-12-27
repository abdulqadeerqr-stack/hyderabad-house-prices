"""Example: python predict.py --area 1500 --bedrooms 3 --location Kondapur --amenities LiftAvailable CarParking"""
import argparse

import joblib

from model import HERE, NOT_AMENITIES, load


def make_row(listings, area, bedrooms, location, resale=False, amenities=()):
    known = listings.columns.difference(NOT_AMENITIES)
    if area <= 0 or bedrooms <= 0:
        raise ValueError("Area and bedrooms must be above zero.")
    if location not in set(listings["Location"]):
        raise ValueError(f"Unknown location: {location}")
    if unknown := set(amenities) - set(known):
        raise ValueError(f"Unknown amenities: {', '.join(sorted(unknown))}. Choose from: {', '.join(known)}")
    row = listings.drop(columns="Price").head(1).copy()
    row[known] = 0
    row[list(amenities)] = 1
    row["Area"], row["No. of Bedrooms"], row["Location"], row["Resale"] = area, bedrooms, location, int(resale)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimate a Hyderabad house price.")
    parser.add_argument("--area", type=int, required=True, help="square feet")
    parser.add_argument("--bedrooms", type=int, required=True)
    parser.add_argument("--location", required=True)
    parser.add_argument("--resale", action="store_true")
    parser.add_argument("--amenities", nargs="*", default=[])
    args = parser.parse_args()
    if not (HERE / "model.joblib").exists():
        parser.error("model.joblib not found. Run python model.py first.")
    try:
        row = make_row(load(), args.area, args.bedrooms, args.location, args.resale, args.amenities)
    except ValueError as error:
        parser.error(str(error))
    price = joblib.load(HERE / "model.joblib").predict(row)[0]
    print(f"Estimated price: Rs {price / 1e5:.1f} lakh")
