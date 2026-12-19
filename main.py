"""
WORLD CLASS SMART GYM – AI-BASED CROWD PREDICTION
Proiect demonstrativ pentru disciplina Matematică – ASE, CSIE.

IMPORTANT: datele folosite sunt simulate în scop educațional. Nu sunt
statistici oficiale World Class și nu provin din sistemele companiei.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "attendance_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_data():
    """Încarcă datele simulate din fișierul CSV."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Nu găsesc {DATA_FILE}. Verifică dacă ai descărcat tot repository-ul."
        )
    return pd.read_csv(DATA_FILE)


def build_features(df):
    """Construiește matricea X folosită în regresia liniară."""
    hour = df["hour"].to_numpy(dtype=float)
    weekend = df["is_weekend"].to_numpy(dtype=float)
    evening = df["is_evening_peak"].to_numpy(dtype=float)
    lunch = df["is_lunch_peak"].to_numpy(dtype=float)
    monday = (df["day_of_week"].to_numpy() == 0).astype(float)
    friday = (df["day_of_week"].to_numpy() == 4).astype(float)

    # Coloanele matricei: termen liber, ora, ora^2, weekend,
    # vârf de seară, vârf de prânz, luni și vineri.
    X = np.column_stack([
        np.ones(len(df)), hour, hour ** 2, weekend,
        evening, lunch, monday, friday
    ])
    return X


def calculate_metrics(y_real, y_pred):
    """Calculează MAE, RMSE și R^2 pentru evaluarea modelului."""
    errors = y_real - y_pred
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0
    return mae, rmse, r2


def occupancy_label(value):
    """Transformă numărul estimat de persoane într-o categorie ușor de citit."""
    if value < 35:
        return "Redusă"
    if value < 65:
        return "Moderată"
    return "Ridicată"


def save_charts(test_df, y_test, y_pred, weekly_predictions):
    """Salvează graficele rezultate în folderul outputs/."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Grafic 1: valori reale și estimate pe setul de test.
    plt.figure(figsize=(10, 5))
    sample = min(72, len(y_test))
    plt.plot(np.arange(sample), y_test[:sample], label="Valori reale")
    plt.plot(np.arange(sample), y_pred[:sample], label="Predicții model")
    plt.title("World Class Smart Gym – valori reale vs. predicții")
    plt.xlabel("Observații din setul de test")
    plt.ylabel("Număr de persoane")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "real_vs_predicted.png", dpi=150)
    plt.close()

    # Grafic 2: aglomerația medie estimată pentru fiecare oră.
    hourly = weekly_predictions.groupby("hour")["predicted_people"].mean()
    plt.figure(figsize=(10, 5))
    plt.bar(hourly.index, hourly.values)
    plt.title("Aglomerația medie estimată în funcție de oră")
    plt.xlabel("Ora")
    plt.ylabel("Număr estimat de persoane")
    plt.xticks(range(0, 24))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "average_crowd_by_hour.png", dpi=150)
    plt.close()


def main():
    print("=" * 68)
    print(" WORLD CLASS SMART GYM – AI-BASED CROWD PREDICTION")
    print("=" * 68)
    print("NOTĂ: Proiect didactic bazat pe date simulate, nu pe date oficiale.\n")

    df = load_data()
    X = build_features(df)
    y = df["visitors"].to_numpy(dtype=float)

    # Împărțire cronologică: primele 80% pentru antrenare,
    # ultimele 20% pentru testare.
    split_index = int(0.8 * len(df))
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    # REGRESIE LINIARĂ prin metoda celor mai mici pătrate (OLS).
    # beta = (X^T X)^(-1) X^T y; lstsq rezolvă numeric problema.
    beta, _, rank, singular_values = np.linalg.lstsq(X_train, y_train, rcond=None)
    y_pred = X_test @ beta

    mae, rmse, r2 = calculate_metrics(y_test, y_pred)

    print("1. ALGEBRĂ LINIARĂ – MODELUL MATEMATIC")
    print(f"Dimensiunea matricei X_train: {X_train.shape[0]} x {X_train.shape[1]}")
    print(f"Rangul matricei X_train: {rank}")
    print("Coeficienții modelului:")
    for index, value in enumerate(beta):
        print(f"  beta_{index} = {value:.4f}")

    print("\n2. STATISTICĂ DESCRIPTIVĂ")
    print(f"Număr de observații: {len(df)}")
    print(f"Număr mediu de vizitatori: {np.mean(y):.2f}")
    print(f"Deviația standard: {np.std(y, ddof=1):.2f}")
    print(f"Valoarea minimă observată: {np.min(y):.0f}")
    print(f"Valoarea maximă observată: {np.max(y):.0f}")

    print("\n3. EVALUAREA MODELULUI")
    print(f"MAE  = {mae:.2f} persoane")
    print(f"RMSE = {rmse:.2f} persoane")
    print(f"R^2  = {r2:.4f}")

    # Predicții pentru fiecare zi a unei săptămâni viitoare.
    future_rows = []
    for day in range(7):
        for hour in range(6, 23):
            future_rows.append({
                "day_of_week": day,
                "hour": hour,
                "is_weekend": int(day >= 5),
                "is_evening_peak": int(17 <= hour <= 20),
                "is_lunch_peak": int(12 <= hour <= 14),
            })
    future_df = pd.DataFrame(future_rows)
    future_X = build_features(future_df)
    future_df["predicted_people"] = np.maximum(0, future_X @ beta)
    future_df["crowd_level"] = future_df["predicted_people"].apply(occupancy_label)

    print("\n4. RECOMANDARE PENTRU UTILIZATOR")
    best_time = future_df.loc[future_df["predicted_people"].idxmin()]
    busiest_time = future_df.loc[future_df["predicted_people"].idxmax()]
    print(
        f"Interval estimat mai liber: ziua {int(best_time['day_of_week']) + 1}, "
        f"ora {int(best_time['hour'])}:00 "
        f"(~{best_time['predicted_people']:.0f} persoane)."
    )
    print(
        f"Interval estimat mai aglomerat: ziua {int(busiest_time['day_of_week']) + 1}, "
        f"ora {int(busiest_time['hour'])}:00 "
        f"(~{busiest_time['predicted_people']:.0f} persoane)."
    )
    print("\nNivelurile de aglomerație sunt orientative:")
    print("  Redusă: sub 35 persoane | Moderată: 35–64 | Ridicată: 65+")

    future_df.to_csv(OUTPUT_DIR / "weekly_predictions.csv", index=False)
    save_charts(df.iloc[split_index:], y_test, y_pred, future_df)

    print("\n5. FIȘIERE GENERATE")
    print(f"Grafice și predicții salvate în: {OUTPUT_DIR}")
    print("Rulare încheiată cu succes.")
    print("=" * 68)


if __name__ == "__main__":
    main()
