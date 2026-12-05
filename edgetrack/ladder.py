"""Драбина деградації з docs/architecture.md у коді: L1 (перегрів), L3 (немає каналу), L4 (детектор мовчить).

Кожен рівень вмикається за своєю умовою й вимикається з гістерезисом, кожен перехід потрапляє в журнал events
(секунда від старту, рівень, увімкнено чи вимкнено, причина). Дії виконує головний цикл live.run_async:
L1 - стеля частоти детектора (менше роботи CPU - менше тепла), L3 - кадри не відправляються, треки пишуться на карту,
раз на retry_s - спроба перепідключитись, L4 - кадр без рамок і попередження на екрані.
L2 (нижчий бітрейт за втратами в каналі) лишається планом: на цьому стенді RTSP іде на MediaMTX на тій самій платі, і
втрати каналу до браузера кодер не бачить.
"""
from __future__ import annotations

import time

# біти get_throttled "зараз": недостатня напруга, обмежено частоту, троттлінг, м'який ліміт температури
THROTTLED_NOW = 0xF


class Ladder:
    def __init__(self, l1_hot: float = 80.0, l1_cool: float = 70.0, l1_cool_s: float = 30.0, l1_hz: float = 4.0,
                 l4_age: int = 30, l3_retry_s: float = 2.0, l3_ok_s: float = 2.0):
        self.l1_hot, self.l1_cool, self.l1_cool_s, self.l1_hz = l1_hot, l1_cool, l1_cool_s, l1_hz
        self.l4_age, self.l3_retry_s, self.l3_ok_s = l4_age, l3_retry_s, l3_ok_s
        self.on = {"L1": False, "L3": False, "L4": False}
        self.events, self.t0 = [], time.monotonic()
        self._cool_since = self._ok_since = None
        self.last_retry = 0.0
        self.time_in = {k: 0.0 for k in self.on}
        self._t_last = self.t0

    def _set(self, level: str, value: bool, why: str):
        if self.on[level] != value:
            self.on[level] = value
            self.events.append((round(time.monotonic() - self.t0, 2), level, "on" if value else "off", why))
            print(f"[{self.events[-1][0]:7.2f} с] {level} {'увімкнено' if value else 'вимкнено'}: {why}", flush=True)

    def tick(self):
        """Час, проведений у кожному рівні (для звіту)."""
        now = time.monotonic()
        for k, v in self.on.items():
            if v:
                self.time_in[k] += now - self._t_last
        self._t_last = now

    def thermal(self, sample: dict):
        temp, thr = sample.get("temp_c"), sample.get("throttled", 0)
        if temp is None:
            return
        now = time.monotonic()
        if not self.on["L1"]:
            if temp > self.l1_hot or thr & THROTTLED_NOW:
                self._set("L1", True, f"{temp:.1f} °C, throttled {hex(thr)}")
                self._cool_since = None
        elif temp < self.l1_cool and not thr & THROTTLED_NOW:
            self._cool_since = self._cool_since or now
            if now - self._cool_since >= self.l1_cool_s:
                self._set("L1", False, f"{temp:.1f} °C протягом {self.l1_cool_s:.0f} с")
        else:
            self._cool_since = None

    def track_age(self, age_frames: int):
        if age_frames > self.l4_age:
            self._set("L4", True, f"вік треків {age_frames} кадрів")
        elif self.on["L4"]:
            self._set("L4", False, f"вік треків {age_frames} кадрів")

    def link_failed(self, why: str):
        self._ok_since = None
        self._set("L3", True, why)

    def link_ok(self):
        """Викликати після кожної вдалої відправки, поки L3 увімкнено: вимикаю після l3_ok_s секунд без збоїв."""
        if self.on["L3"]:
            now = time.monotonic()
            self._ok_since = self._ok_since or now
            if now - self._ok_since >= self.l3_ok_s:
                self._set("L3", False, f"{self.l3_ok_s:.0f} с без збоїв")

    def should_retry(self) -> bool:
        now = time.monotonic()
        if now - self.last_retry >= self.l3_retry_s:
            self.last_retry = now
            return True
        return False

    def summary(self) -> dict:
        self.tick()
        return {"events": self.events, "seconds_in": {k: round(v, 1) for k, v in self.time_in.items()},
                "config": {"l1_hot": self.l1_hot, "l1_cool": self.l1_cool, "l1_cool_s": self.l1_cool_s,
                           "l1_hz": self.l1_hz, "l4_age": self.l4_age, "l3_retry_s": self.l3_retry_s}}
