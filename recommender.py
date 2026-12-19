import numpy as np

def topsis_recommend(zones, prefs):
    max_price = max(float(prefs.get("max_price", 15.0)), 0.1)
    max_walk = max(float(prefs.get("max_walk", 15.0)), 0.1)
    needs_ev = bool(prefs.get("needs_ev", False))
    w = np.array([
        float(prefs.get("w_price", 0.30)), float(prefs.get("w_walk", 0.30)),
        float(prefs.get("w_avail", 0.25)), float(prefs.get("w_ev", 0.15)),
    ], dtype=float)
    w = w / w.sum() if w.sum() > 0 else np.array([0.3, 0.3, 0.25, 0.15])
    eligible, matrix = [], []
    for z in zones:
        if z["predicted_free_30m"] <= 0 or (needs_ev and z["ev_spots"] <= 0):
            continue
        if z["price_per_hour"] > max_price or z["walk_min"] > max_walk:
            continue
        matrix.append([
            z["price_per_hour"] / max_price, z["walk_min"] / max_walk,
            min(1.0, z["predicted_free_30m"] / max(1.0, z["total_spots"] * 0.35)),
            min(1.0, z["ev_spots"] / 10.0) if needs_ev else 0.5,
        ])
        eligible.append(z)
    if not eligible:
        return []
    M = np.array(matrix, dtype=float)
    norms = np.linalg.norm(M, axis=0); norms[norms == 0] = 1.0
    R = (M / norms) * w
    ideal_best = np.array([R[:, 0].min(), R[:, 1].min(), R[:, 2].max(), R[:, 3].max()])
    ideal_worst = np.array([R[:, 0].max(), R[:, 1].max(), R[:, 2].min(), R[:, 3].min()])
    d_best = np.linalg.norm(R - ideal_best, axis=1)
    d_worst = np.linalg.norm(R - ideal_worst, axis=1)
    scores = d_worst / np.maximum(d_best + d_worst, 1e-9)
    ranked = []
    for z, s in zip(eligible, scores):
        item = dict(z)
        item["topsis_score"] = round(float(s), 4)
        item["reason"] = f"{z['price_per_hour']} MAD/h • {z['walk_min']} min • {z['predicted_free_30m']} libres (t+30m)"
        ranked.append(item)
    ranked.sort(key=lambda x: x["topsis_score"], reverse=True)
    return ranked

def dynamic_pricing_suggestions(zones, target_occ=0.80):
    out = []
    for z in zones:
        pred_occ = 1.0 - (z["predicted_free_30m"] / max(1, z["total_spots"]))
        delta = pred_occ - target_occ
        factor = round(min(1.45, 1.0 + delta * 0.8), 2) if delta > 0.12 else (round(max(0.75, 1.0 + delta * 0.4), 2) if delta < -0.25 else 1.0)
        action = "Hausse anti-saturation" if factor > 1.0 else ("Tarif incitatif" if factor < 1.0 else "Stable")
        out.append({"code": z["code"], "name": z["name"], "current_price": z["price_per_hour"], "suggested_price": round(z["price_per_hour"] * factor, 2), "factor": factor, "action": action})
    return out
