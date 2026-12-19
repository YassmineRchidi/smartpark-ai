import csv
import io
from datetime import datetime
import joblib
import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request

from database import AssignmentLog, DriverFeedback, ParkingZone, SessionLocal, init_db
from optimizer import solve_batch_mpc
from recommender import dynamic_pricing_suggestions, topsis_recommend
from train_dl_model import OccupancyPredictorMLP

app = Flask(__name__)
init_db()

model = OccupancyPredictorMLP()
model.load_state_dict(torch.load("models/occupancy_mlp.pth", map_location=torch.device("cpu")))
model.eval()
scaler = joblib.load("models/occ_scaler.pkl")

ZONE_META = {
    "P1": {"secure": True, "security_label": "Sécurisé 24/7 • Caméras + Gardien", "prefix": "A", "bus_ok": False, "covered": True},
    "P2": {"secure": True, "security_label": "Sécurisé • Vidéosurveillance", "prefix": "B", "bus_ok": True, "covered": False},
    "P3": {"secure": False, "security_label": "Standard • Éclairé", "prefix": "C", "bus_ok": False, "covered": False},
    "P4": {"secure": True, "security_label": "Sécurisé 24/7 • Couvert + Barrière", "prefix": "D", "bus_ok": True, "covered": True},
    "P5": {"secure": True, "security_label": "Sécurisé • Relais P+R gardé", "prefix": "R", "bus_ok": True, "covered": False},
}


def parse_schedule_context(start_at_str=None, fallback_hour=18.0, fallback_weekend=0):
    if start_at_str:
        try:
            dt = datetime.fromisoformat(start_at_str)
            return dt, dt.hour + dt.minute / 60.0, (1 if dt.weekday() >= 5 else 0)
        except ValueError:
            pass
    return None, float(fallback_hour), int(fallback_weekend)


def haversine_walk_min(lat1, lon1, lat2, lon2):
    r = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    km = 2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return max(1, int(round(km * 12)))


def predict_zones_multi_horizon(
    db, hour=18.0, is_weekend=0, event_factor=0.3, rain=0.0, eta_min=30.0, target_lat=None, target_lon=None
):
    zones = db.query(ParkingZone).order_by(ParkingZone.code).all()
    eta_hours = max(0.0, float(eta_min)) / 60.0
    out = []

    for z in zones:
        occ_now = 1.0 - (z.free_spots / max(1, z.total_spots))
        horizons = {}
        for label, h_step, weight in [("15m", 0.25, 0.55), ("30m", 0.5, 1.0), ("60m", 1.0, 1.35)]:
            feats = np.array([[
                ((hour + h_step) % 24.0) / 24.0,
                is_weekend,
                occ_now,
                min(1.0, event_factor * weight),
                rain,
            ]])
            with torch.no_grad():
                pred_occ = float(model(torch.tensor(scaler.transform(feats), dtype=torch.float32)).item())
            horizons[label] = {
                "occ_pct": round(pred_occ * 100, 1),
                "free_spots": max(0, int(round((1.0 - pred_occ) * z.total_spots))),
            }

        eta_weight = 0.5 + min(1.0, eta_hours) * 0.75
        feats_eta = np.array([[
            ((hour + eta_hours) % 24.0) / 24.0,
            is_weekend,
            occ_now,
            min(1.0, event_factor * eta_weight),
            rain,
        ]])
        with torch.no_grad():
            pred_occ_eta = float(model(torch.tensor(scaler.transform(feats_eta), dtype=torch.float32)).item())

        free_eta = max(0, int(round((1.0 - pred_occ_eta) * z.total_spots)))
        reliability_eta = round(min(99.0, max(10.0, (free_eta / max(1.0, z.total_spots * 0.25)) * 100)), 1)
        sat_risk = round(min(100.0, 0.5 * horizons["30m"]["occ_pct"] + 0.5 * horizons["60m"]["occ_pct"]), 1)

        if z.free_spots <= 0 or free_eta <= 0 or sat_risk >= 85.0:
            busy_status = "BUSY"
        elif sat_risk >= 65.0 or z.free_spots <= max(5, int(z.total_spots * 0.08)):
            busy_status = "TENDU"
        else:
            busy_status = "DISPONIBLE"

        gate_wait_min = int(round(max(0.0, (occ_now - 0.65) * 28.0 + event_factor * 6.0)))
        walk_min = haversine_walk_min(target_lat, target_lon, z.lat, z.lon) if (target_lat is not None and target_lon is not None) else int(round(z.walk_min))
        meta = ZONE_META.get(z.code, {"secure": False, "security_label": "Standard", "prefix": "Z", "bus_ok": False, "covered": False})

        item = z.to_dict(predicted_free=horizons["30m"]["free_spots"])
        item["walk_min"] = walk_min
        item["horizons"] = horizons
        item["predicted_occ_eta"] = round(pred_occ_eta * 100, 1)
        item["predicted_free_eta"] = free_eta
        item["reliability_eta"] = reliability_eta
        item["saturation_risk"] = sat_risk
        item["busy_status"] = busy_status
        item["gate_wait_min"] = gate_wait_min
        item["is_secure"] = meta["secure"]
        item["security_label"] = meta["security_label"]
        item["covered"] = meta["covered"]
        item["bus_ok"] = meta["bus_ok"]
        item["spot_prefix"] = meta["prefix"]
        out.append(item)
    return out


@app.route("/")
def landing():
    return render_template("landing.html")


@app.route("/driver")
def driver_view():
    return render_template("driver.html")


@app.route("/operator")
def operator_view():
    return render_template("operator.html")


@app.route("/api/state")
def state():
    start_at = request.args.get("start_at")
    eta_min = float(request.args.get("eta_min", 30.0))
    _, hour, is_weekend = parse_schedule_context(start_at, float(request.args.get("hour", 18)), int(request.args.get("is_weekend", 0)))
    lat = request.args.get("lat", type=float)
    lon = request.args.get("lon", type=float)
    with SessionLocal() as db:
        zones = predict_zones_multi_horizon(
            db, hour, is_weekend,
            float(request.args.get("event_factor", 0.3)),
            float(request.args.get("rain", 0)),
            eta_min, lat, lon,
        )
        return jsonify({"zones": zones, "pricing": dynamic_pricing_suggestions(zones)})


@app.route("/api/driver/recommendations", methods=["POST"])
def driver_recommendations():
    body = request.json or {}
    schedule = body.get("schedule", {})
    prefs = body.get("prefs", {})
    loc = body.get("location", {})

    start_at = schedule.get("start_at")
    duration_hours = max(0.5, float(schedule.get("duration_hours", 2.0)))
    eta_min = max(0.0, float(schedule.get("eta_min", 30.0)))
    vehicle_type = str(prefs.get("vehicle_type", "voiture")).lower()
    max_price = float(prefs.get("max_price", 15))
    max_walk = float(prefs.get("max_walk", 20))
    secure_only = bool(prefs.get("secure_only", False))
    covered_only = bool(prefs.get("covered_only", False))
    needs_ev = vehicle_type == "ev" or bool(prefs.get("needs_ev", False))

    _, hour, is_weekend = parse_schedule_context(start_at, 18.0, 0)

    with SessionLocal() as db:
        zones = predict_zones_multi_horizon(
            db, hour, is_weekend,
            float(body.get("event_factor", 0.3)),
            float(body.get("rain", 0.0)),
            eta_min,
            loc.get("lat"),
            loc.get("lon"),
        )

    ranked = topsis_recommend(zones, {
        "max_price": max_price,
        "max_walk": max_walk,
        "needs_ev": needs_ev,
    })

    candidates = []
    for idx, z in enumerate(ranked):
        if secure_only and not z["is_secure"]:
            continue
        if covered_only and not z["covered"]:
            continue
        if vehicle_type == "bus" and not z["bus_ok"]:
            continue
        tag = "EV" if vehicle_type == "ev" else ("PMR" if vehicle_type == "pmr" else ("BUS" if vehicle_type == "bus" else z["spot_prefix"]))
        spot_num = max(1, (z["total_spots"] - z["free_spots"] + idx + 1))
        total_cost = round(z["price_per_hour"] * duration_hours, 2)
        door_to_door_min = int(round(eta_min * 0.35 + z["gate_wait_min"] + z["walk_min"]))

        candidates.append({
            **z,
            "rank": idx + 1,
            "spot_code": f"{tag}-{spot_num:02d}",
            "est_total_cost": total_cost,
            "door_to_door_min": door_to_door_min,
            "park_and_ride_tip": "Relais P5 conseillé si l'attente barrière dépasse 12 min." if z["busy_status"] != "DISPONIBLE" else None,
        })

    # Inclure aussi les zones BUSY en fin de liste avec alerte explicite pour transparence
    busy_zones = [
        {
            **z,
            "rank": len(candidates) + i + 1,
            "spot_code": "PLEIN",
            "est_total_cost": round(z["price_per_hour"] * duration_hours, 2),
            "door_to_door_min": int(round(eta_min * 0.35 + z["gate_wait_min"] + z["walk_min"])),
            "blocked_reason": "Zone BUSY / saturation prévue ou contraintes non satisfaites",
        }
        for i, z in enumerate(zones)
        if z["code"] not in {c["code"] for c in candidates}
    ]

    return jsonify({
        "recommendations": candidates,
        "busy_zones": busy_zones,
        "start_at": start_at,
        "duration_hours": duration_hours,
    })


@app.route("/api/driver/confirm", methods=["POST"])
def driver_confirm():
    body = request.json or {}
    zone_code = str(body.get("zone_code", ""))
    spot_code = str(body.get("spot_code", "A-01"))
    start_at = body.get("start_at")
    duration_hours = max(0.5, float(body.get("duration_hours", 2.0)))
    prefs = body.get("prefs", {})

    dt_parsed, _, _ = parse_schedule_context(start_at, 18.0, 0)
    with SessionLocal() as db:
        zone = db.query(ParkingZone).filter(ParkingZone.code == zone_code).first()
        if not zone:
            return jsonify({"error": "Zone introuvable"}), 404
        if zone.free_spots <= 0:
            return jsonify({"error": "Zone BUSY : plus de place disponible"}), 409

        is_immediate = True
        if dt_parsed is not None:
            is_immediate = ((dt_parsed - datetime.now()).total_seconds() / 3600.0) <= 2.0
        if is_immediate:
            zone.free_spots -= 1

        log = AssignmentLog(
            start_at=start_at or datetime.now().strftime("%Y-%m-%dT%H:%M"),
            duration_hours=duration_hours,
            vehicle_id=str(prefs.get("vehicle_type", "VOITURE")).upper(),
            spot_code=spot_code,
            needs_ev=1 if prefs.get("vehicle_type") == "ev" else 0,
            max_price=float(prefs.get("max_price", 15)),
            max_walk=float(prefs.get("max_walk", 20)),
            assigned_zone_id=zone.id,
            objective_score=float(body.get("score", 0.8)),
            status="CONFIRMED",
        )
        db.add(log)
        db.commit()
        return jsonify({
            "assignment_id": log.id,
            "status": "CONFIRMED",
            "zone_code": zone.code,
            "zone_name": zone.name,
            "spot_code": spot_code,
            "free_spots_left": zone.free_spots,
        })


@app.route("/api/driver/cancel", methods=["POST"])
def driver_cancel():
    body = request.json or {}
    assignment_id = int(body.get("assignment_id", 0))
    with SessionLocal() as db:
        log = db.query(AssignmentLog).filter(AssignmentLog.id == assignment_id).first()
        if not log:
            return jsonify({"error": "Réservation introuvable"}), 404
        if log.status != "CANCELLED":
            log.status = "CANCELLED"
            if log.assigned_zone_id:
                zone = db.query(ParkingZone).filter(ParkingZone.id == log.assigned_zone_id).first()
                if zone and zone.free_spots < zone.total_spots:
                    zone.free_spots += 1
            db.commit()
        return jsonify({"assignment_id": log.id, "status": log.status})


@app.route("/api/recommend_and_assign", methods=["POST"])
def recommend_and_assign():
    body = request.json or {}
    ctx = body.get("context", {})
    prefs = body.get("prefs", {})
    batch_size = max(1, min(int(body.get("batch_size", 6)), 20))
    batch = [
        {
            "vehicle_id": f"VEH-{i+1:02d}",
            "needs_ev": bool(prefs.get("needs_ev", False)),
            "max_price": float(prefs.get("max_price", 15)),
            "max_walk": float(prefs.get("max_walk", 15)),
            "priority": 1.4 if i == 0 else 1.0,
        }
        for i in range(batch_size)
    ]
    with SessionLocal() as db:
        zones = predict_zones_multi_horizon(db, float(ctx.get("hour", 18)), int(ctx.get("is_weekend", 0)), float(ctx.get("event_factor", 0.3)), float(ctx.get("rain", 0)))
        opt = solve_batch_mpc(batch, zones)
        return jsonify({"ranked_recommendations": topsis_recommend(zones, prefs)[:5], "assignments": opt["assignments"], "benchmark": opt["benchmark"], "pricing": dynamic_pricing_suggestions(zones)})


@app.route("/api/step_dynamics", methods=["POST"])
def step_dynamics():
    body = request.json or {}
    rng = np.random.default_rng()
    with SessionLocal() as db:
        for z in db.query(ParkingZone).all():
            z.free_spots = int(np.clip(z.free_spots + int(rng.integers(-6, 7)), 0, z.total_spots))
        db.commit()
        zones = predict_zones_multi_horizon(db, float(body.get("hour", 18)), int(body.get("is_weekend", 0)), float(body.get("event_factor", 0.3)), float(body.get("rain", 0)))
        return jsonify({"zones": zones, "pricing": dynamic_pricing_suggestions(zones)})


@app.route("/api/apply_pricing", methods=["POST"])
def apply_pricing():
    with SessionLocal() as db:
        zones = predict_zones_multi_horizon(db)
        sug = {s["code"]: s["suggested_price"] for s in dynamic_pricing_suggestions(zones)}
        for z in db.query(ParkingZone).all():
            if z.code in sug:
                z.price_per_hour = sug[z.code]
        db.commit()
    return jsonify({"status": "Tarifs appliqués", "prices": sug})


@app.route("/api/feedback", methods=["POST"])
def feedback():
    body = request.json or {}
    with SessionLocal() as db:
        db.add(DriverFeedback(assignment_id=int(body["assignment_id"]), zone_code=str(body["zone_code"]), verdict=1 if int(body.get("verdict", 1)) >= 0 else -1))
        db.commit()
    return jsonify({"status": "Feedback enregistré"})


@app.route("/api/history")
def history():
    with SessionLocal() as db:
        rows = db.query(AssignmentLog).order_by(AssignmentLog.id.desc()).limit(30).all()
        return jsonify([
            {
                "id": r.id,
                "start_at": r.start_at or r.created_at.strftime("%Y-%m-%d %H:%M"),
                "duration_hours": r.duration_hours,
                "vehicle_id": r.vehicle_id,
                "spot_code": r.spot_code or "—",
                "zone": r.zone.code if r.zone else "—",
                "score": r.objective_score,
                "status": r.status,
            }
            for r in rows
        ])


@app.route("/api/export.csv")
def export_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "start_at", "duration_hours", "vehicle_id", "spot_code", "zone", "score", "status"])
    with SessionLocal() as db:
        for r in db.query(AssignmentLog).order_by(AssignmentLog.id.desc()).all():
            w.writerow([r.id, r.start_at or "", r.duration_hours, r.vehicle_id, r.spot_code or "", r.zone.code if r.zone else "", r.objective_score, r.status])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=smartpark_assignments.csv"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
