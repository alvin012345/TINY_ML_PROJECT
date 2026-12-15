"""Lightweight Python HTTP server for the CommuteCarbon Virtual TinyML Device Simulator."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulator.carbon_engine import CarbonConfig, DEFAULT_EMISSION_FACTORS_G_PER_PKM
from simulator.virtual_mcu import SAMPLE_TRIPS_DIR, VirtualMicrocontroller

WEB_DIR = REPO_ROOT / "web"

TRIP_DESCRIPTIONS = {
    "trip_1_walk_car_metro.csv": "Unseen User3: Walk → Car/Auto → Underground Metro (GPS Blackout) → Walk",
    "trip_2_walk_bus_walk.csv": "Unseen User3: Walk → Bus Stop Wait → City Bus → Walk",
    "trip_3_metro_commute.csv": "Unseen User3: Walk → Platform Wait → Rail/Metro → Walk",
    "sample_phyphox_commute.csv": "Phyphox Linear Acc (without g) + Gyroscope Export",
}


class CommuteCarbonState:
    """Shared singleton holding the loaded INT8 TFLite Virtual MCU and sample trip index."""

    def __init__(self):
        self.mcu = VirtualMicrocontroller()

    def list_trips(self) -> list[dict]:
        trips = []
        for csv_path in sorted(SAMPLE_TRIPS_DIR.glob("*.csv")):
            trips.append(
                {
                    "filename": csv_path.name,
                    "label": TRIP_DESCRIPTIONS.get(csv_path.name, csv_path.name),
                    "size_kb": round(csv_path.stat().st_size / 1024.0, 1),
                }
            )
        return trips


def build_handler(state: CommuteCarbonState):
    """Create request handler bound to shared simulator state."""

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB_DIR), **kwargs)

        def log_message(self, format: str, *args) -> None:
            # Keep server stdout concise
            pass

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/health":
                self._send_json({"status": "ok", "runtime": state.mcu.ops})
                return
            if path == "/api/overview":
                self._send_json(
                    {
                        "trips": state.list_trips(),
                        "eval_metrics": state.mcu.eval_metrics,
                        "emission_factors": DEFAULT_EMISSION_FACTORS_G_PER_PKM,
                        "hardware_budget": state.mcu.eval_metrics["hardware_budget"],
                    }
                )
                return
            if path == "/":
                self.path = "/index.html"
            else:
                # Explicitly resolve mime types cleanly for JS/CSS on Windows
                ctype, _ = mimetypes.guess_type(path)
                if ctype:
                    self.extensions_map[Path(path).suffix] = ctype
            super().do_GET()

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json_body()
                variant = body.get("car_auto_variant", "auto_rickshaw")
                if variant not in ("auto_rickshaw", "passenger_car"):
                    raise ValueError(f"Invalid car_auto_variant: {variant}")
                occupancy = max(1, min(6, int(body.get("car_occupancy", 1))))
                cfg = CarbonConfig(car_auto_variant=variant, car_occupancy=occupancy)

                if path == "/api/simulate":
                    filename = os.path.basename(str(body.get("trip", "trip_1_walk_car_metro.csv")))
                    csv_path = SAMPLE_TRIPS_DIR / filename
                    if not csv_path.is_file():
                        self._send_json({"error": f"Unknown trip file: {filename}"}, HTTPStatus.NOT_FOUND)
                        return
                    result = state.mcu.simulate_trip(str(csv_path), carbon_config=cfg)
                    result["trip_name"] = filename
                    self._send_json(result)
                    return

                if path == "/api/upload_phyphox":
                    csv_text = str(body.get("csv_text", ""))
                    filename = str(body.get("filename", "uploaded_phyphox.csv"))
                    if not csv_text.strip():
                        self._send_json({"error": "Empty CSV payload"}, HTTPStatus.BAD_REQUEST)
                        return
                    result = state.mcu.simulate_trip(csv_text, carbon_config=cfg)
                    result["trip_name"] = filename
                    self._send_json(result)
                    return

                self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="CommuteCarbon Virtual TinyML Device Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    state = CommuteCarbonState()
    server = ThreadingHTTPServer((args.host, args.port), build_handler(state))
    print(f"CommuteCarbon Virtual TinyML Server listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
