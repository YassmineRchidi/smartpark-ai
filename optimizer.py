import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def solve_batch_mpc(requests, zones, alpha_congestion=0.45):
    n_req, n_zone = len(requests), len(zones)
    if n_req == 0 or n_zone == 0:
        return {"assignments": [], "benchmark": {}}

    n_vars = n_req * n_zone
    c = np.zeros(n_vars)
    feasible = np.zeros((n_req, n_zone), dtype=bool)

    for i, r in enumerate(requests):
        for j, z in enumerate(zones):
            idx = i * n_zone + j
            cap_eta = z.get("predicted_free_eta", z["predicted_free_30m"])
            ok = (
                cap_eta > 0
                and (not r.get("needs_ev", False) or z["ev_spots"] > 0)
                and z["price_per_hour"] <= float(r.get("max_price", 25))
                and z["walk_min"] <= float(r.get("max_walk", 25))
            )
            feasible[i, j] = ok
            if not ok:
                c[idx] = 1e6
            else:
                price_n = z["price_per_hour"] / max(float(r.get("max_price", 25)), 1.0)
                walk_n = z["walk_min"] / max(float(r.get("max_walk", 25)), 1.0)
                sat_n = 1.0 - (cap_eta / max(1, z["total_spots"]))
                c[idx] = -float(r.get("priority", 1.0)) * (
                    1.5 - 0.45 * price_n - 0.45 * walk_n - alpha_congestion * sat_n
                )

    rows, lb, ub = [], [], []
    for i in range(n_req):
        row = np.zeros(n_vars)
        row[i * n_zone:(i + 1) * n_zone] = 1.0
        rows.append(row)
        lb.append(0.0)
        ub.append(1.0)

    for j, z in enumerate(zones):
        row = np.zeros(n_vars)
        row[j::n_zone] = 1.0
        rows.append(row)
        lb.append(0.0)
        ub.append(float(max(0, z.get("predicted_free_eta", z["predicted_free_30m"]))))

    res = milp(
        c=c,
        constraints=LinearConstraint(np.vstack(rows), lb, ub),
        integrality=np.ones(n_vars),
        bounds=Bounds(0, 1),
    )

    assignments = []
    rem_cap = {z["code"]: int(z.get("predicted_free_eta", z["predicted_free_30m"])) for z in zones}
    milp_score = milp_assigned = naive_assigned = 0
    naive_walk = 0.0

    for i, r in enumerate(requests):
        chosen = None
        if res.success and res.x is not None:
            for j, z in enumerate(zones):
                if res.x[i * n_zone + j] > 0.5 and feasible[i, j]:
                    chosen = z
                    break
        if chosen:
            sc = float(-c[i * n_zone + zones.index(chosen)])
            milp_score += sc
            milp_assigned += 1
            assignments.append({
                "vehicle_id": r["vehicle_id"],
                "assigned_zone": chosen["code"],
                "assigned_name": chosen["name"],
                "walk_min": chosen["walk_min"],
                "price_per_hour": chosen["price_per_hour"],
                "score": round(sc, 3),
            })
        else:
            assignments.append({
                "vehicle_id": r["vehicle_id"],
                "assigned_zone": None,
                "assigned_name": "File d'attente",
                "walk_min": None,
                "price_per_hour": None,
                "score": 0.0,
            })

        feas = [z for j, z in enumerate(zones) if feasible[i, j] and rem_cap[z["code"]] > 0]
        if feas:
            bn = min(feas, key=lambda z: z["walk_min"])
            rem_cap[bn["code"]] -= 1
            naive_assigned += 1
            naive_walk += bn["walk_min"]

    milp_walk = sum(a["walk_min"] for a in assignments if a["walk_min"] is not None)
    return {
        "assignments": assignments,
        "benchmark": {
            "batch_size": n_req,
            "milp_assigned": milp_assigned,
            "naive_assigned": naive_assigned,
            "milp_objective": round(milp_score, 2),
            "avg_walk_milp": round(milp_walk / max(1, milp_assigned), 2),
            "avg_walk_naive": round(naive_walk / max(1, naive_assigned), 2),
        },
    }
