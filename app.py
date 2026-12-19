import csv, io, joblib, numpy as np, torch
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

def predict_zones_multi_horizon(db, hour=18.0, is_weekend=0, event_factor=0.3, rain=0.0):
    zones = db.query(ParkingZone).order_by(ParkingZone.code).all()
    out = []
    for z in zones:
        occ_now = 1.0 - (z.free_spots / max(1, z.total_spots))
        horizons = {}
        for label, h_step, weight in [("15m", 0.25, 0.55), ("30m", 0.5, 1.0), ("60m", 1.0, 1.35)]:
            feats = np.array([[(hour + h_step) % 24.0 / 24.0, is_weekend, occ_now, min(1.0, event_factor * weight), rain]])
            with torch.no_grad():
                pred_occ = float(model(torch.tensor(scaler.transform(feats), dtype=torch.float32)).item())
            horizons[label] = {"occ_pct": round(pred_occ * 100, 1), "free_spots": max(0, int(round((1.0 - pred_occ) * z.total_spots)))}
        item = z.to_dict(predicted_free=horizons["30m"]["free_spots"])
        item["horizons"] = horizons
        item["saturation_risk"] = round(min(100.0, 0.5 * horizons["30m"]["occ_pct"] + 0.5 * horizons["60m"]["occ_pct"]), 1)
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
    with SessionLocal() as db:
        zones = predict_zones_multi_horizon(db, float(request.args.get("hour", 18)), int(request.args.get("is_weekend", 0)), float(request.args.get("event_factor", 0.3)), float(request.args.get("rain", 0)))
        return jsonify({"zones": zones, "pricing": dynamic_pricing_suggestions(zones)})

@app.route("/api/recommend_and_assign", methods=["POST"])
def recommend_and_assign():
    body = request.json or {}; ctx = body.get("context", {}); prefs = body.get("prefs", {})
    batch_size = max(1, min(int(body.get("batch_size", 6)), 20))
    batch = [{"vehicle_id": f"VEH-{i+1:02d}", "needs_ev": bool(prefs.get("needs_ev", False)) if i == 0 else (i % 3 == 0 and bool(prefs.get("needs_ev", False))), "max_price": float(prefs.get("max_price", 15)), "max_walk": float(prefs.get("max_walk", 15)), "priority": 1.4 if i == 0 else 1.0} for i in range(batch_size)]
    with SessionLocal() as db:
        zones = predict_zones_multi_horizon(db, float(ctx.get("hour", 18)), int(ctx.get("is_weekend", 0)), float(ctx.get("event_factor", 0.3)), float(ctx.get("rain", 0)))
        opt = solve_batch_mpc(batch, zones)
        first = (opt["assignments"] or [{}])[0]
        zone_obj = None
        if first.get("assigned_zone"):
            zone_obj = db.query(ParkingZone).filter(ParkingZone.code == first["assigned_zone"]).first()
            if zone_obj and zone_obj.free_spots > 0:
                zone_obj.free_spots -= 1
        log = AssignmentLog(vehicle_id=batch[0]["vehicle_id"], needs_ev=1 if prefs.get("needs_ev") else 0, max_price=float(prefs.get("max_price", 15)), max_walk=float(prefs.get("max_walk", 15)), assigned_zone_id=zone_obj.id if zone_obj else None, objective_score=float(first.get("score", 0.0)), status="ASSIGNED" if zone_obj else "WAITLIST")
        db.add(log); db.commit()
        return jsonify({"assignment_id": log.id, "ranked_recommendations": topsis_recommend(zones, prefs)[:5], "assignments": opt["assignments"], "benchmark": opt["benchmark"], "pricing": dynamic_pricing_suggestions(zones)})

@app.route("/api/step_dynamics", methods=["POST"])
def step_dynamics():
    body = request.json or {}; rng = np.random.default_rng()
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
        return jsonify([{"id": r.id, "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S"), "vehicle_id": r.vehicle_id, "zone": r.zone.code if r.zone else "—", "score": r.objective_score, "status": r.status} for r in rows])

@app.route("/api/export.csv")
def export_csv():
    buf = io.StringIO(); w = csv.writer(buf); w.writerow(["id", "created_at", "vehicle_id", "zone", "score", "status"])
    with SessionLocal() as db:
        for r in db.query(AssignmentLog).order_by(AssignmentLog.id.desc()).all():
            w.writerow([r.id, r.created_at.isoformat(), r.vehicle_id, r.zone.code if r.zone else "", r.objective_score, r.status])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=smartpark_assignments.csv"})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
