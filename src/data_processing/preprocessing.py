import pandas as pd

RAW_FILE = "household_power_consumption.txt"


def get_price(h):
    if h < 6:
        return 1.0
    if h < 17:
        return 1.5
    if h < 23:
        return 2.5
    return 1.0


def load_data(path):
    df = pd.read_csv(path, sep=";", na_values=["?"], low_memory=False)
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df.sort_values("datetime").set_index("datetime")
    return df


def to_hourly(df):
    hourly = df["Global_active_power"].resample("h").sum(min_count=60) / 60
    hourly = hourly.dropna().rename("consumption_kwh").to_frame()
    hourly["hour"] = hourly.index.hour
    hourly["price"] = hourly["hour"].apply(get_price)
    return hourly


def typical_day(hourly):
    day = hourly.groupby("hour")["consumption_kwh"].mean().reset_index()
    day["price"] = day["hour"].apply(get_price)
    return day


if __name__ == "__main__":
    df = load_data(RAW_FILE)
    hourly = to_hourly(df)
    day = typical_day(hourly)
    hourly.to_csv("hourly_energy.csv")
    day.to_csv("energy_day_24h.csv", index=False)
    print(hourly.shape)
    print(day)
