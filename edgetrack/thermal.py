"""Температура, частота, прапорці троттлінгу й потужність під час заміру, раз на секунду у фоновому потоці.

На Raspberry Pi - vcgencmd (measure_temp, measure_clock arm, get_throttled, pmic_read_adc), на іншому Linux -
/sys/class/thermal і cpufreq. Потужність - сума V·I по рейках PMIC, як у скрипті заняття 17: це SoC, пам'ять і
периферія за PMIC, без втрат блока живлення й USB, тож це нижня межа споживання плати. Без цього числа з Pi без кулера читати не можна: швидкість залежить від того, чи встигла плата скинути частоту.
"""
from __future__ import annotations

import re
import subprocess
import threading
import time
from pathlib import Path

# біти get_throttled: 0 - зараз недостатня напруга, 1 - обмежено частоту, 2 - троттлінг зараз, 3 - м'який ліміт
# температури; 16-19 - те саме, але "траплялося від увімкнення"
THROTTLE_BITS = {0: "undervoltage", 1: "arm_freq_capped", 2: "throttled", 3: "soft_temp_limit"}


def _vc(*args) -> str | None:
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def pmic_watts() -> float | None:
    txt = _vc("pmic_read_adc")
    if not txt:
        return None
    amps = dict(re.findall(r"(\S+)_A current\(\d+\)=([\d.]+)A", txt))
    volts = dict(re.findall(r"(\S+)_V volt\(\d+\)=([\d.]+)V", txt))
    return round(sum(float(a) * float(volts[k]) for k, a in amps.items() if k in volts), 3) if amps else None


def sample() -> dict:
    s = {"t": time.time()}
    temp = _vc("measure_temp")
    if temp:
        s["temp_c"] = float(temp.split("=")[1].split("'")[0])
        s["arm_mhz"] = int(_vc("measure_clock", "arm").split("=")[1]) // 1_000_000
        s["throttled"] = int(_vc("get_throttled").split("=")[1], 16)
        w = pmic_watts()
        if w is not None:
            s["pmic_w"] = w
        return s
    zones = [float(p.read_text()) / 1000 for p in Path("/sys/class/thermal").glob("thermal_zone*/temp")]
    if zones:
        s["temp_c"] = max(zones)
    f = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    if f.exists():
        s["arm_mhz"] = int(f.read_text()) // 1000
    return s


class ThermalLog:
    """with ThermalLog() as tl: ...  ->  tl.summary(): температура на початку, максимум, кінець, мін. частота, прапорці."""

    def __init__(self, period: float = 1.0):
        self.period, self.samples, self._stop = period, [], threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.samples.append(sample())
            self._stop.wait(self.period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.samples.append(sample())

    def summary(self) -> dict:
        s = [x for x in self.samples if "temp_c" in x]
        if not s:
            return {}
        out = {"temp_start_c": s[0]["temp_c"], "temp_max_c": max(x["temp_c"] for x in s), "temp_end_c": s[-1]["temp_c"],
               "seconds": round(s[-1]["t"] - s[0]["t"], 1), "samples": len(s)}
        if "arm_mhz" in s[0]:
            out["arm_mhz_min"] = min(x["arm_mhz"] for x in s)
            out["arm_mhz_max"] = max(x["arm_mhz"] for x in s)
        if "throttled" in s[0]:
            flags = 0
            for x in s:
                flags |= x["throttled"]
            out["throttled_hex"] = hex(flags)
            out["throttled_now"] = [n for b, n in THROTTLE_BITS.items() if flags & (1 << b)]
            out["throttled_since_boot"] = [n for b, n in THROTTLE_BITS.items() if flags & (1 << (b + 16))]
        w = [x["pmic_w"] for x in s if "pmic_w" in x]
        if w:
            out["pmic_w_mean"] = round(sum(w) / len(w), 3)
            out["pmic_w_max"] = max(w)
        return out
