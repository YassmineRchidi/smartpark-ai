import os
from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

DB_URL = os.getenv("SMARTPARK_DB_URL", "sqlite:///smartpark.db")
engine = create_engine(
    DB_URL,
    connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class ParkingZone(Base):
    __tablename__ = "parking_zones"

    id = Column(Integer, primary_key=True, autoincrement=True)
    code = Column(String(16), unique=True, nullable=False)
    name = Column(String(120), nullable=False)
    total_spots = Column(Integer, nullable=False)
    free_spots = Column(Integer, nullable=False)
    ev_spots = Column(Integer, default=0, nullable=False)
    price_per_hour = Column(Float, nullable=False)
    walk_min = Column(Float, nullable=False)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)

    def to_dict(self, predicted_free=None):
        occ_rate = 1.0 - (self.free_spots / max(1, self.total_spots))
        return {
            "id": self.id,
            "code": self.code,
            "name": self.name,
            "total_spots": self.total_spots,
            "free_spots": self.free_spots,
            "occupancy_rate": round(occ_rate * 100, 1),
            "predicted_free_30m": predicted_free if predicted_free is not None else self.free_spots,
            "ev_spots": self.ev_spots,
            "price_per_hour": self.price_per_hour,
            "walk_min": self.walk_min,
            "lat": self.lat,
            "lon": self.lon,
        }


class AssignmentLog(Base):
    __tablename__ = "assignments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    start_at = Column(String(32), nullable=True)
    duration_hours = Column(Float, default=2.0, nullable=False)
    vehicle_id = Column(String(32), nullable=False)
    spot_code = Column(String(24), nullable=True)
    needs_ev = Column(Integer, default=0, nullable=False)
    max_price = Column(Float, nullable=False)
    max_walk = Column(Float, nullable=False)
    assigned_zone_id = Column(Integer, ForeignKey("parking_zones.id"), nullable=True)
    objective_score = Column(Float, nullable=False)
    status = Column(String(40), default="CONFIRMED", nullable=False)

    zone = relationship("ParkingZone")


class DriverFeedback(Base):
    __tablename__ = "feedbacks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    assignment_id = Column(Integer, ForeignKey("assignments.id"), nullable=False)
    zone_code = Column(String(16), nullable=False)
    verdict = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


SEED_ZONES = [
    ("P1", "Centre Ville - Place Administrative", 120, 18, 12, 8.0, 4.0, 33.8935, -5.5473),
    ("P2", "Gare & Transport", 200, 52, 20, 5.0, 8.5, 33.8980, -5.5540),
    ("P3", "Campus & Bibliothèque", 90, 34, 8, 3.0, 6.0, 33.8550, -5.5420),
    ("P4", "Galerie Commerciale", 160, 11, 16, 10.0, 2.5, 33.8890, -5.5390),
    ("P5", "Périphérie Relais (P+R)", 300, 145, 30, 2.0, 14.0, 33.9050, -5.5650),
]


def init_db():
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        if db.query(ParkingZone).count() == 0:
            for code, name, tot, free, ev, price, walk, lat, lon in SEED_ZONES:
                db.add(ParkingZone(
                    code=code, name=name, total_spots=tot, free_spots=free,
                    ev_spots=ev, price_per_hour=price, walk_min=walk, lat=lat, lon=lon
                ))
            db.commit()
