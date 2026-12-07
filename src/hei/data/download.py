"""Download the public Hotel Booking Demand dataset (Antonio, Almeida & Nunes, 2019).

Source paper: "Hotel booking demand datasets", Data in Brief 22 (2019) 41-49.
Mirror used: TidyTuesday 2020-02-11 (identical to the Kaggle version).
"""
import urllib.request

from hei.config import HOTEL_BOOKINGS_FILE, HOTEL_BOOKINGS_URL


def download(force: bool = False) -> None:
    if HOTEL_BOOKINGS_FILE.exists() and not force:
        print(f"Already present: {HOTEL_BOOKINGS_FILE}")
        return
    print(f"Downloading {HOTEL_BOOKINGS_URL} ...")
    urllib.request.urlretrieve(HOTEL_BOOKINGS_URL, HOTEL_BOOKINGS_FILE)
    print(f"Saved to {HOTEL_BOOKINGS_FILE}")


if __name__ == "__main__":
    download()
