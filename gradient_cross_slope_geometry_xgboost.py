# """
# Geometry-based Gradient & Crossfall Prediction
# - BallTree matching (haversine)
# - Per-fold (video) cross-validation
# - Using XGBoost Regressor
# """
#
# import os
# import json
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
#
# from sklearn.dummy import DummyRegressor
# from sklearn.metrics import mean_squared_error
# from sklearn.model_selection import train_test_split
# from sklearn.neighbors import BallTree
# import joblib
#
# from xgboost import XGBRegressor
#
# # ---------------- CONFIG ----------------
# DATA_DIR = r"C:\Users\KarriBhavya\PycharmProjects\Gradient_cross_Slope_geometry\data_1"
# GEOM_PATH = os.path.join(DATA_DIR, "geometry.csv")
#
# ALL_JSONS = [
#     "10009~Juno App WW Geometry Test~LonrixTestVideos~4518~video_4944342144.json",
#     "10009~Juno App WW Geometry Test~LonrixTestVideos~4518~video_5399854598.json",
#     "10009~Juno App WW Geometry Test~LonrixTestVideos~4518~video_7608442085.json",
#     "1002~Hamilton~Lonrix Test Videos~115~Video_1756692526.json"
# ]
#
# MAIN_RESULTS_DIR = "results_geo_xgboost"
#
# ROLL_WINDOW_FRAMES = 20
# MAX_DISTANCE_METERS = 50
# RANDOM_STATE = 42
# TRAIN_TEST_SPLIT_RATIO = 0.3
#
#
# # ---------------- HELPERS ----------------
# def log(msg):
#     print(f"\n===== {msg} =====")
#
#
# def ensure_dir(path):
#     os.makedirs(path, exist_ok=True)
#     return path
#
#
# def load_geometry(path):
#     headers = [
#         "ID", "networkID", "sectionName", "locFrom", "locTo", "lane",
#         "measDate", "gradient", "crossfall", "RAMMID", "latitude", "longitude"
#     ]
#     df = pd.read_csv(path, header=None, names=headers)
#     df["gradient"] = pd.to_numeric(df["gradient"], errors="coerce")
#     df["crossfall"] = pd.to_numeric(df["crossfall"], errors="coerce")
#     df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
#     df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
#     df.dropna(subset=["gradient", "crossfall", "latitude", "longitude"], inplace=True)
#     df.reset_index(drop=True, inplace=True)
#     return df
#
#
# def load_json_fast(path):
#     with open(path, "r", encoding="utf-8") as f:
#         data = json.load(f)
#
#     rows = []
#     for rec in data:
#         acc = rec.get("accelerometer")
#         if not acc:
#             continue
#
#         acc_arr = np.array([[a.get("x", 0), a.get("y", 0), a.get("z", 0)] for a in acc])
#
#         gyro = rec.get("gyroscope", [])
#         gyro_arr = np.array([[g.get("x", 0), g.get("y", 0), g.get("z", 0)] for g in gyro]) \
#             if gyro else np.zeros((1, 3))
#
#         rows.append({
#             "MT": rec.get("MT"),
#             "lat": rec.get("lat"),
#             "lon": rec.get("lon"),
#             "speed": float(rec.get("speed", 0)),
#             "ax": float(acc_arr[:, 0].mean()),
#             "ay": float(acc_arr[:, 1].mean()),
#             "az": float(acc_arr[:, 2].mean()),
#             "gz": float(gyro_arr[:, 2].mean()) if gyro_arr.size else 0.0
#         })
#
#     return pd.DataFrame(rows)
#
#
# def match_accel_to_geometry_fast(accel_df, geom_df, max_dist):
#     if accel_df.empty or geom_df.empty:
#         return pd.DataFrame()
#
#     accel_coords = np.radians(accel_df[["lat", "lon"]].values)
#     geom_coords = np.radians(geom_df[["latitude", "longitude"]].values)
#
#     tree = BallTree(geom_coords, metric="haversine")
#
#     dist, idx = tree.query(accel_coords, k=1)
#     dist_m = dist[:, 0] * 6371000.0
#
#     rows = []
#     for i, d in enumerate(dist_m):
#         if d < max_dist:
#             g = geom_df.iloc[idx[i][0]]
#             a = accel_df.iloc[i]
#             rows.append({
#                 "lat": a["lat"], "lon": a["lon"],
#                 "ax": a["ax"], "ay": a["ay"], "az": a["az"], "gz": a["gz"],
#                 "speed": a["speed"],
#                 "gradient": g["gradient"],
#                 "crossfall": g["crossfall"]
#             })
#
#     return pd.DataFrame(rows)
#
#
# # ---------------- MODEL TRAINING (XGBOOST) ----------------
# def train_xgboost_with_eval(train_df, out_dir):
#     ensure_dir(out_dir)
#
#     X = train_df[["ax", "ay", "az", "gz", "speed"]]
#     y_g = train_df["gradient"]
#     y_c = train_df["crossfall"]
#
#     # internal split
#     Xtr_g, Xte_g, ytr_g, yte_g = train_test_split(
#         X, y_g, test_size=TRAIN_TEST_SPLIT_RATIO, random_state=RANDOM_STATE
#     )
#     Xtr_c, Xte_c, ytr_c, yte_c = train_test_split(
#         X, y_c, test_size=TRAIN_TEST_SPLIT_RATIO, random_state=RANDOM_STATE
#     )
#
#     # -------- XGBoost Models --------
#     params = dict(
#         n_estimators=500,
#         learning_rate=0.05,
#         max_depth=8,
#         subsample=0.8,
#         colsample_bytree=0.8,
#         objective="reg:squarederror",
#         random_state=RANDOM_STATE,
#         n_jobs=4
#     )
#
#     xgb_g = XGBRegressor(**params)
#     xgb_c = XGBRegressor(**params)
#
#     xgb_g.fit(Xtr_g, ytr_g)
#     xgb_c.fit(Xtr_c, ytr_c)
#
#     # evaluate
#     pred_g = xgb_g.predict(Xte_g)
#     pred_c = xgb_c.predict(Xte_c)
#
#     grad_rmse = np.sqrt(mean_squared_error(yte_g, pred_g))
#     cross_rmse = np.sqrt(mean_squared_error(yte_c, pred_c))
#
#     grad_corr = np.corrcoef(yte_g, pred_g)[0, 1]
#     cross_corr = np.corrcoef(yte_c, pred_c)[0, 1]
#
#     metrics = pd.DataFrame([{
#         "gradient_rmse": grad_rmse,
#         "gradient_corr": grad_corr,
#         "crossfall_rmse": cross_rmse,
#         "crossfall_corr": cross_corr
#     }])
#
#     metrics.to_csv(os.path.join(out_dir, "train_metrics.csv"), index=False)
#
#     # retrain on full data
#     xgb_g_full = XGBRegressor(**params)
#     xgb_c_full = XGBRegressor(**params)
#
#     xgb_g_full.fit(X, y_g)
#     xgb_c_full.fit(X, y_c)
#
#     model_dir = os.path.join(out_dir, "models_xgboost")
#     ensure_dir(model_dir)
#
#     joblib.dump(xgb_g_full, os.path.join(model_dir, "xgboost_gradient.joblib"))
#     joblib.dump(xgb_c_full, os.path.join(model_dir, "xgboost_crossfall.joblib"))
#
#     return xgb_g_full, xgb_c_full, metrics
#
#
# # ---------------- PER-FRAME PREDICTION ----------------
# def predict_per_frame(model_g, model_c, df_rows, out_csv):
#     preds_g = []
#     preds_c = []
#
#     for i in range(len(df_rows)):
#         w = df_rows.iloc[max(0, i - ROLL_WINDOW_FRAMES): i + 1]
#         feat = w[["ax", "ay", "az", "gz", "speed"]].mean().to_frame().T
#
#         try:
#             preds_g.append(model_g.predict(feat)[0])
#             preds_c.append(model_c.predict(feat)[0])
#         except:
#             preds_g.append(np.nan)
#             preds_c.append(np.nan)
#
#     out = pd.DataFrame({
#         "MT": df_rows["MT"],
#         "lat": df_rows["lat"],
#         "lon": df_rows["lon"],
#         "predicted_gradient": preds_g,
#         "predicted_crossfall": preds_c
#     })
#
#     out.to_csv(out_csv, index=False)
#     return out
#
#
# # ---------------- TEST EVALUATION ----------------
# def evaluate_test(test_df, model_g, model_c, out_dir):
#     X = test_df[["ax", "ay", "az", "gz", "speed"]]
#     y_g = test_df["gradient"].values
#     y_c = test_df["crossfall"].values
#
#     pred_g = model_g.predict(X)
#     pred_c = model_c.predict(X)
#
#     grad_rmse = np.sqrt(mean_squared_error(y_g, pred_g))
#     cross_rmse = np.sqrt(mean_squared_error(y_c, pred_c))
#
#     grad_corr = np.corrcoef(y_g, pred_g)[0, 1]
#     cross_corr = np.corrcoef(y_c, pred_c)[0, 1]
#
#     metrics = pd.DataFrame([{
#         "test_gradient_rmse": grad_rmse,
#         "test_gradient_corr": grad_corr,
#         "test_crossfall_rmse": cross_rmse,
#         "test_crossfall_corr": cross_corr
#     }])
#
#     metrics.to_csv(os.path.join(out_dir, "test_metrics.csv"), index=False)
#
#     return metrics
#
#
# # ---------------- MAIN (K-FOLD) ----------------
# def main():
#     ensure_dir(MAIN_RESULTS_DIR)
#
#     geom_df = load_geometry(GEOM_PATH)
#
#     K = len(ALL_JSONS)
#
#     for fold_idx in range(K):
#         TEST_JSON = ALL_JSONS[fold_idx]
#         TRAIN_JSONS = [p for i, p in enumerate(ALL_JSONS) if i != fold_idx]
#
#         log(f"FOLD {fold_idx + 1}/{K}")
#
#         fold_dir = os.path.join(MAIN_RESULTS_DIR, f"fold_{fold_idx + 1}")
#         train_dir = ensure_dir(os.path.join(fold_dir, "train_results"))
#         test_dir = ensure_dir(os.path.join(fold_dir, "test_results"))
#
#         # ---------------- TRAIN ----------------
#         train_matches = []
#
#         for fname in TRAIN_JSONS:
#             df_rows = load_json_fast(os.path.join(DATA_DIR, fname))
#             matched = match_accel_to_geometry_fast(df_rows, geom_df, MAX_DISTANCE_METERS)
#             if not matched.empty:
#                 train_matches.append(matched)
#
#         train_df = pd.concat(train_matches, ignore_index=True)
#
#         model_g, model_c, train_metrics = train_xgboost_with_eval(train_df, train_dir)
#
#         # ---------------- PER-FRAME TRAIN PREDICTIONS ----------------
#         perframe_dir = ensure_dir(os.path.join(train_dir, "perframe"))
#
#         for fname in TRAIN_JSONS:
#             df_rows = load_json_fast(os.path.join(DATA_DIR, fname))
#             out_csv = os.path.join(
#                 perframe_dir,
#                 f"{os.path.splitext(fname)[0]}_train_perframe.csv"
#             )
#             predict_per_frame(model_g, model_c, df_rows, out_csv)
#
#         # ---------------- TEST ----------------
#         df_test_rows = load_json_fast(os.path.join(DATA_DIR, TEST_JSON))
#         matched_test = match_accel_to_geometry_fast(df_test_rows, geom_df, MAX_DISTANCE_METERS)
#
#         test_metrics = evaluate_test(matched_test, model_g, model_c, test_dir)
#
#         # ---------------- PER-FRAME TEST PREDICTIONS ----------------
#         perframe_test = ensure_dir(os.path.join(test_dir, "perframe"))
#         out_test_csv = os.path.join(
#             perframe_test,
#             f"{os.path.splitext(TEST_JSON)[0]}_test_perframe.csv"
#         )
#         predict_per_frame(model_g, model_c, df_test_rows, out_test_csv)
#
#     log("ALL FOLDS COMPLETED")
#
#
# if __name__ == "__main__":
#     main()

""""
Geometry-based Gradient & Crossfall Prediction
- BallTree matching (haversine)+2.5s MEAN SMOOTHING (CENTER-ALIGNED)
- Per-fold cross-validation:
    train on K-1 videos, test on 1 video
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBRegressor

from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import BallTree
import joblib

# ---------------- CONFIG ----------------
DATA_DIR = r"C:\Users\KarriBhavya\PycharmProjects\gradient_crossfall_extratrees_regression\data_1"
GEOM_PATH = os.path.join(DATA_DIR, "ground_truth_10009(in).csv")

ALL_JSONS = [
    "10009~Juno App WW Geometry Test~LonrixTestVideos~4518~video_4944342144.json",
    "10009~Juno App WW Geometry Test~LonrixTestVideos~4518~video_5399854598.json",
    "10009~Juno App WW Geometry Test~LonrixTestVideos~4518~video_7608442085.json",
]

MAIN_RESULTS_DIR = "results_xgb_2.5smooth_2"

# parameters
ROLL_WINDOW_FRAMES = 20
MAX_DISTANCE_METERS = 50
RANDOM_STATE = 42
TRAIN_TEST_SPLIT_RATIO = 0.3
SMOOTHING_SAMPLES = 125


def log(msg):
    print(f"\n===== {msg} =====")

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def load_geometry(path):
    df = pd.read_csv(path)
    df["gradient"] = pd.to_numeric(df["gradient"], errors="coerce")
    df["crossfall"] = pd.to_numeric(df["crossfall"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df.dropna(subset=["gradient", "crossfall", "latitude", "longitude"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def load_json_fast(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for rec in data:
        acc = rec.get("accelerometer")
        if not acc:
            continue
        acc_arr = np.array([[a.get("x", 0),0.0 , a.get("z", 0)] for a in acc])
        gyro = rec.get("gyroscope", [])
        gyro_arr = np.array([[g.get("x", 0), g.get("y", 0), g.get("z", 0)] for g in gyro]) if gyro else np.zeros((1,3))
        rows.append({
            "MT": rec.get("MT"),
            "lat": rec.get("lat"),
            "lon": rec.get("lon"),
            "speed": float(rec.get("speed", 0)),
            "ax": float(acc_arr[:,0].mean()) if acc_arr.size else 0.0,
            # "ay": float(acc_arr[:,1].mean()) if acc_arr.size else 0.0,
            "az": float(acc_arr[:,2].mean()) if acc_arr.size else 0.0,
            "gz": float(gyro_arr[:,2].mean()) if gyro_arr.size else 0.0
        })
    return pd.DataFrame(rows)

def apply_2p5s_centered_smoothing(df):
    """
    Apply 2.5s center-aligned rolling mean to sensor signals only.
    """
    if df is None or df.empty:
        return df

    for c in ["ax","az", "gz", "speed"]:
        if c in df.columns:
            df[c] = (
                df[c]
                .rolling(SMOOTHING_SAMPLES, center=True, min_periods=1)
                .mean()
            )
    return df

def match_accel_to_geometry_fast(accel_df, geom_df, max_dist):
    """
    For each accel row, find nearest geometry point (haversine) using BallTree.
    Return only matched rows where distance < max_dist (meters).
    """
    if accel_df.empty or geom_df.empty:
        return pd.DataFrame(columns=["MT","lat","lon","ax","az","gz","speed","gradient","crossfall"])

    accel_coords = np.radians(accel_df[["lat", "lon"]].dropna().values)
    geom_coords = np.radians(geom_df[["latitude", "longitude"]].dropna().values)
    tree = BallTree(geom_coords, metric="haversine")
    dist, idx = tree.query(accel_coords, k=1)
    dist_m = dist[:,0] * 6371000.0

    rows = []
    for i, d in enumerate(dist_m):
        if d < max_dist:
            g = geom_df.iloc[idx[i][0]]
            a = accel_df.iloc[i]
            rows.append({
                "MT": a["MT"],
                "lat": a["lat"], "lon": a["lon"],
                "ax": a["ax"], "az": a["az"], "gz": a["gz"],
                "speed": a["speed"],
                "gradient": g["gradient"],
                "crossfall": g["crossfall"]
            })
    return pd.DataFrame(rows)

def train_xgb_with_eval(train_df, out_dir):

    ensure_dir(out_dir)
    if train_df.empty:
        raise ValueError("train_df is empty — cannot train.")

    X = train_df[["ax","az","gz","speed"]]
    y_g = train_df["gradient"]
    y_c = train_df["crossfall"]

    # internal split for training metrics
    Xtr_g, Xte_g, ytr_g, yte_g = train_test_split(X, y_g, test_size=TRAIN_TEST_SPLIT_RATIO, random_state=RANDOM_STATE)
    Xtr_c, Xte_c, ytr_c, yte_c = train_test_split(X, y_c, test_size=TRAIN_TEST_SPLIT_RATIO, random_state=RANDOM_STATE)

    xgb_g = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    xgb_c = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    xgb_g.fit(Xtr_g, ytr_g)
    xgb_c.fit(Xtr_c, ytr_c)

    # dummy baselines
    dum_g = DummyRegressor(strategy="mean").fit(Xtr_g, ytr_g)
    dum_c = DummyRegressor(strategy="mean").fit(Xtr_c, ytr_c)

    # evaluate on Xte
    pred_g = xgb_g.predict(Xte_g)
    pred_c = xgb_c.predict(Xte_c)
    pred_dg = dum_g.predict(Xte_g)
    pred_dc = dum_c.predict(Xte_c)

    grad_rmse = np.sqrt(mean_squared_error(yte_g, pred_g))
    cross_rmse = np.sqrt(mean_squared_error(yte_c, pred_c))
    grad_dummy_rmse = np.sqrt(mean_squared_error(yte_g, pred_dg))
    cross_dummy_rmse = np.sqrt(mean_squared_error(yte_c, pred_dc))
    grad_rrmse = grad_rmse / (grad_dummy_rmse + 1e-12)
    cross_rrmse = cross_rmse / (cross_dummy_rmse + 1e-12)
    grad_corr = np.corrcoef(yte_g, pred_g)[0,1] if len(yte_g)>1 else np.nan
    cross_corr = np.corrcoef(yte_c, pred_c)[0,1] if len(yte_c)>1 else np.nan

    metrics = pd.DataFrame([{
        "gradient_rmse": grad_rmse,
        "gradient_dummy_rmse": grad_dummy_rmse,
        "gradient_rrmse": grad_rrmse,
        "gradient_corr": grad_corr,
        "crossfall_rmse": cross_rmse,
        "crossfall_dummy_rmse": cross_dummy_rmse,
        "crossfall_rrmse": cross_rrmse,
        "crossfall_corr": cross_corr,
        "train_samples": len(train_df)
    }])

    metrics.to_csv(os.path.join(out_dir, "train_metrics.csv"), index=False)

    # Now re-train on full training data for final models
    xgb_g_full = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        min_child_weight=10,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    xgb_c_full = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        min_child_weight=10,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    xgb_g_full.fit(X, y_g)
    xgb_c_full.fit(X, y_c)

    # save models
    models_dir = os.path.join(out_dir, "models_xgb")
    ensure_dir(models_dir)
    joblib.dump(xgb_g_full, os.path.join(models_dir, "xgb_gradient.joblib"))
    joblib.dump(xgb_c_full, os.path.join(models_dir, "xgb_crossfall.joblib"))

    #  plots (true vs pred on internal Xte)
    plots_dir = os.path.join(out_dir, "plots")
    ensure_dir(plots_dir)
    try:
        plt.figure(figsize=(6,4))
        plt.scatter(yte_g, pred_g, alpha=0.5)
        plt.xlabel("True gradient"); plt.ylabel("Predicted gradient"); plt.title("Gradient (train internal test)")
        plt.tight_layout(); plt.savefig(os.path.join(plots_dir, "gradient_true_vs_pred.png")); plt.close()

        plt.figure(figsize=(6,4))
        plt.scatter(yte_c, pred_c, alpha=0.5)
        plt.xlabel("True crossfall"); plt.ylabel("Predicted crossfall"); plt.title("Crossfall (train internal test)")
        plt.tight_layout(); plt.savefig(os.path.join(plots_dir, "crossfall_true_vs_pred.png")); plt.close()
    except Exception:
        pass


    return xgb_g_full, xgb_c_full, metrics


def predict_per_frame(model_g, model_c, df_rows, out_csv):
    """
    Per-frame rolling-window prediction saved to CSV.
    df_rows: raw JSON->rows dataframe (columns: MT, lat, lon, speed, ax, az, gz)
    """
    if df_rows is None or df_rows.empty:
        pd.DataFrame().to_csv(out_csv, index=False)
        return pd.DataFrame()

    preds_g = []
    preds_c = []
    for i in range(len(df_rows)):
        w = df_rows.iloc[max(0, i-ROLL_WINDOW_FRAMES): i+1]
        feat = w[["ax","az","gz","speed"]].mean().to_frame().T
        try:
            pg = model_g.predict(feat)[0]
            pc = model_c.predict(feat)[0]
        except Exception:
            pg = np.nan; pc = np.nan
        preds_g.append(pg)
        preds_c.append(pc)

    out_dict = {
        "MT": df_rows["MT"],
        "lat": df_rows["lat"],
        "lon": df_rows["lon"],
        "predicted_gradient": preds_g,
        "predicted_crossfall": preds_c
    }

    # add ground truth if present
    if "gradient" in df_rows.columns:
        out_dict["gt_gradient"] = df_rows["gradient"]

    if "crossfall" in df_rows.columns:
        out_dict["gt_crossfall"] = df_rows["crossfall"]

    out = pd.DataFrame(out_dict)
    out.to_csv(out_csv, index=False)

    return out


def evaluate_test(matched_test_df, model_g, model_c, test_dir):
    """
    matched_test_df: rows with ax,az,gz,speed,gradient,crossfall
    compute metrics and save test_metrics.csv
    """
    ensure_dir(test_dir)
    if matched_test_df.empty:
        pd.DataFrame().to_csv(os.path.join(test_dir, "test_metrics.csv"), index=False)
        return pd.DataFrame()

    Xtest = matched_test_df[["ax","az","gz","speed"]]
    y_g = matched_test_df["gradient"].values
    y_c = matched_test_df["crossfall"].values

    pred_g = model_g.predict(Xtest)
    pred_c = model_c.predict(Xtest)

    # dummy baselines fitted on test
    dum_g = DummyRegressor(strategy="mean").fit(Xtest, y_g)
    dum_c = DummyRegressor(strategy="mean").fit(Xtest, y_c)
    pred_dg = dum_g.predict(Xtest)
    pred_dc = dum_c.predict(Xtest)

    grad_rmse = np.sqrt(mean_squared_error(y_g, pred_g))
    cross_rmse = np.sqrt(mean_squared_error(y_c, pred_c))
    grad_dummy_rmse = np.sqrt(mean_squared_error(y_g, pred_dg))
    cross_dummy_rmse = np.sqrt(mean_squared_error(y_c, pred_dc))
    grad_rrmse = grad_rmse / (grad_dummy_rmse + 1e-12)
    cross_rrmse = cross_rmse / (cross_dummy_rmse + 1e-12)
    grad_corr = np.corrcoef(y_g, pred_g)[0,1] if len(y_g)>1 else np.nan
    cross_corr = np.corrcoef(y_c, pred_c)[0,1] if len(y_c)>1 else np.nan

    metrics = pd.DataFrame([{
        "test_gradient_rmse": grad_rmse,
        "test_gradient_dummy_rmse": grad_dummy_rmse,
        "test_gradient_rrmse": grad_rrmse,
        "test_gradient_corr": grad_corr,
        "test_crossfall_rmse": cross_rmse,
        "test_crossfall_dummy_rmse": cross_dummy_rmse,
        "test_crossfall_rrmse": cross_rrmse,
        "test_crossfall_corr": cross_corr,
        "test_samples": len(matched_test_df)
    }])

    metrics.to_csv(os.path.join(test_dir, "test_metrics.csv"), index=False)


    plots_dir = os.path.join(test_dir, "plots"); ensure_dir(plots_dir)
    try:
        plt.figure(figsize=(6,4)); plt.scatter(y_g, pred_g, alpha=0.5)
        plt.xlabel("True gradient"); plt.ylabel("Predicted gradient"); plt.title("Gradient (test)")
        plt.tight_layout(); plt.savefig(os.path.join(plots_dir, "gradient_true_vs_pred.png")); plt.close()

        plt.figure(figsize=(6,4)); plt.scatter(y_c, pred_c, alpha=0.5)
        plt.xlabel("True crossfall"); plt.ylabel("Predicted crossfall"); plt.title("Crossfall (test)")
        plt.tight_layout(); plt.savefig(os.path.join(plots_dir, "crossfall_true_vs_pred.png")); plt.close()
    except Exception:
        pass

    return metrics

# ---------------- MAIN (K-fold over videos) ----------------
def main():
    ensure_dir(MAIN_RESULTS_DIR)
    geom_df = load_geometry(GEOM_PATH)

    K = len(ALL_JSONS)
    if K < 2:
        raise ValueError("Need at least 2 JSON files in ALL_JSONS for cross-validation.")

    for fold_idx in range(K):
        TEST_JSON = ALL_JSONS[fold_idx]
        TRAIN_JSONS = [p for i,p in enumerate(ALL_JSONS) if i != fold_idx]

        log(f"FOLD {fold_idx+1}/{K}")
        print("  Train JSONs:", TRAIN_JSONS)
        print("  Test JSON:", TEST_JSON)

        fold_dir = os.path.join(MAIN_RESULTS_DIR, f"fold_{fold_idx+1}")
        train_dir = os.path.join(fold_dir, "train_results"); ensure_dir(train_dir)
        test_dir = os.path.join(fold_dir, "test_results"); ensure_dir(test_dir)

        # --- TRAIN MATCHING ---
        train_matches = []
        for fname in TRAIN_JSONS:
            path = os.path.join(DATA_DIR, fname)
            print(f"\nProcessing TRAIN file: {fname}")
            # df_rows = load_json_fast(path)
            df_rows = apply_2p5s_centered_smoothing(
                load_json_fast(path)
            )

            print("  MT rows:", len(df_rows))
            matched = match_accel_to_geometry_fast(df_rows, geom_df, MAX_DISTANCE_METERS)
            print(" Matched samples:", len(matched))
            if not matched.empty:
                train_matches.append(matched)

            # Save per-frame placeholder later after training

        if not train_matches:
            print("No training matches in this fold — skipping.")
            continue

        train_df = pd.concat(train_matches, ignore_index=True)
        print("\nTotal training matched samples:", len(train_df))

        # train and evaluate
        rf_g, rf_c, train_metrics = train_xgb_with_eval(train_df, train_dir)
        print("Saved training metrics to:", os.path.join(train_dir, "train_metrics.csv"))

        # Save per-frame predictions for each train JSON
        perframe_train_dir = os.path.join(train_dir, "perframe"); ensure_dir(perframe_train_dir)
        for fname in TRAIN_JSONS:
            path = os.path.join(DATA_DIR, fname)
            # df_rows = load_json_fast(path)
            df_rows = apply_2p5s_centered_smoothing(
                load_json_fast(path)
            )

            base = os.path.splitext(fname)[0]
            out_csv = os.path.join(perframe_train_dir, f"{base}_train_perframe.csv")
            print(f"  Saving train per-frame predictions for {fname} -> {out_csv}")
            # predict_per_frame(rf_g, rf_c, df_rows, out_csv)
            matched_train_pf = match_accel_to_geometry_fast(
                df_rows, geom_df, MAX_DISTANCE_METERS
            )

            predict_per_frame(
                rf_g,
                rf_c,
                matched_train_pf,
                out_csv
            )

        # --- TESTING ---
        print(f"\nProcessing TEST file for fold: {TEST_JSON}")
        test_path = os.path.join(DATA_DIR, TEST_JSON)
        # df_test_rows = load_json_fast(test_path)
        df_test_rows = apply_2p5s_centered_smoothing(
            load_json_fast(test_path)
        )

        print(" MT rows (test):", len(df_test_rows))

        matched_test = match_accel_to_geometry_fast(df_test_rows, geom_df, MAX_DISTANCE_METERS)
        print(" Matched samples (test):", len(matched_test))

        # Evaluate on matched test
        test_metrics = evaluate_test(matched_test, rf_g, rf_c, test_dir)
        print("Saved test metrics to:", os.path.join(test_dir, "test_metrics.csv"))

        # Save per-frame test predictions
        perframe_test_dir = os.path.join(test_dir, "perframe"); ensure_dir(perframe_test_dir)
        out_test_csv = os.path.join(perframe_test_dir, f"{os.path.splitext(TEST_JSON)[0]}_test_perframe.csv")
        # predict_per_frame(rf_g, rf_c, df_test_rows, out_test_csv)
        predict_per_frame(
            rf_g,
            rf_c,
            matched_test,
            out_test_csv
        )

        print(f"Saved test per-frame to: {out_test_csv}")

    log("ALL FOLDS COMPLETED")

if __name__ == "__main__":
    main()
