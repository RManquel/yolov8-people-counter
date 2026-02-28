"""
alert_manager.py
Threshold-based alert system with future integration stubs for
REST API, MQTT, and Webhooks. Designed for 24/7 Jetson edge deployment.
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AlertState:
    active: bool = False
    triggered_at: Optional[float] = None   # Unix timestamp
    triggered_at_count: Optional[int] = None
    total_triggers: int = 0


class AlertManager:
    """
    Monitors NET count against configurable threshold.
    Fires alert callbacks when threshold is reached.
    Extensible: add integrations by registering handlers.
    """

    def __init__(self, cfg: dict):
        a = cfg.get("alert", {})
        self.threshold: int = int(a.get("threshold", 20000))
        self.log_to_console: bool = bool(a.get("log_to_console", True))

        # Colors in BGR
        self.normal_color: tuple = tuple(a.get("normal_color", [0, 255, 0]))
        self.alert_color: tuple = tuple(a.get("alert_color", [0, 0, 255]))

        self.state = AlertState()
        self._handlers: List[Callable[[int], None]] = []
        self._lock = threading.Lock()

        # Register built-in integrations from config
        self._register_integrations(a)

        logger.info(f"[Alert] Manager ready | threshold={self.threshold}")

    # ------------------------------------------------------------------
    # Integration registration
    # ------------------------------------------------------------------

    def register_handler(self, handler: Callable[[int], None]):
        """Register a custom alert handler (called with current net_count)."""
        with self._lock:
            self._handlers.append(handler)
        logger.debug(f"[Alert] Handler registered: {handler.__name__}")

    def _register_integrations(self, cfg: dict):
        """Register optional integration handlers based on config flags."""
        rest = cfg.get("rest_api", {})
        if rest.get("enabled", False):
            self.register_handler(self._make_rest_handler(rest.get("url", "")))

        mqtt_cfg = cfg.get("mqtt", {})
        if mqtt_cfg.get("enabled", False):
            self.register_handler(self._make_mqtt_handler(mqtt_cfg))

        webhook_cfg = cfg.get("webhook", {})
        if webhook_cfg.get("enabled", False):
            self.register_handler(self._make_webhook_handler(webhook_cfg.get("url", "")))

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate(self, net_count: int):
        """
        Call every frame with current NET count.
        Fires alert when threshold first crossed (edge-triggered, not level).
        """
        with self._lock:
            was_active = self.state.active
            should_be_active = net_count >= self.threshold

            if should_be_active and not was_active:
                # Rising edge: trigger alert
                self.state.active = True
                self.state.triggered_at = time.time()
                self.state.triggered_at_count = net_count
                self.state.total_triggers += 1
                self._fire_alert(net_count)

            elif not should_be_active and was_active:
                # Falling edge: clear alert (optional - keep for awareness)
                self.state.active = False
                logger.info(
                    f"[Alert] CLEARED | NET count dropped below threshold "
                    f"({net_count} < {self.threshold})"
                )

    @property
    def is_active(self) -> bool:
        return self.state.active

    @property
    def overlay_color(self) -> tuple:
        """BGR color to use in overlay based on current alert state."""
        return self.alert_color if self.is_active else self.normal_color

    @property
    def status_text(self) -> str:
        return "⚠ ALERTA ACTIVADA" if self.is_active else "NORMAL"

    # ------------------------------------------------------------------
    # Internal firing
    # ------------------------------------------------------------------

    def _fire_alert(self, net_count: int):
        """Dispatch alert event to all registered handlers."""
        msg = (
            f"[Alert] ⚠ THRESHOLD REACHED | "
            f"NET={net_count} >= {self.threshold} | "
            f"Trigger #{self.state.total_triggers}"
        )
        if self.log_to_console:
            logger.warning(msg)

        # Run each handler in a daemon thread to avoid blocking main loop
        for handler in self._handlers:
            t = threading.Thread(target=self._safe_call, args=(handler, net_count), daemon=True)
            t.start()

    @staticmethod
    def _safe_call(handler: Callable, net_count: int):
        """Call handler with error isolation."""
        try:
            handler(net_count)
        except Exception as exc:
            logger.error(f"[Alert] Handler failed: {exc}")

    # ------------------------------------------------------------------
    # Integration stubs (activate via config)
    # ------------------------------------------------------------------

    def _make_rest_handler(self, url: str) -> Callable:
        def rest_alert(net_count: int):
            try:
                import urllib.request, json
                payload = json.dumps({"net_count": net_count, "event": "threshold_reached"})
                req = urllib.request.Request(
                    url, data=payload.encode(), method="POST",
                    headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    logger.info(f"[Alert] REST response: {resp.status}")
            except Exception as exc:
                logger.error(f"[Alert] REST call failed: {exc}")
        rest_alert.__name__ = f"rest_alert({url})"
        return rest_alert

    def _make_mqtt_handler(self, cfg: dict) -> Callable:
        def mqtt_alert(net_count: int):
            try:
                import paho.mqtt.publish as publish  # type: ignore
                import json
                payload = json.dumps({"net_count": net_count, "event": "threshold_reached"})
                publish.single(
                    cfg.get("topic", "people_counter/alert"),
                    payload=payload,
                    hostname=cfg.get("broker", "localhost"),
                    port=int(cfg.get("port", 1883)),
                )
                logger.info("[Alert] MQTT message published.")
            except Exception as exc:
                logger.error(f"[Alert] MQTT publish failed: {exc}")
        mqtt_alert.__name__ = "mqtt_alert"
        return mqtt_alert

    def _make_webhook_handler(self, url: str) -> Callable:
        def webhook_alert(net_count: int):
            try:
                import urllib.request, json
                payload = json.dumps({"net_count": net_count, "event": "threshold_reached"})
                req = urllib.request.Request(
                    url, data=payload.encode(), method="POST",
                    headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    logger.info(f"[Alert] Webhook response: {resp.status}")
            except Exception as exc:
                logger.error(f"[Alert] Webhook call failed: {exc}")
        webhook_alert.__name__ = f"webhook_alert({url})"
        return webhook_alert
