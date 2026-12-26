"""Read-only interpretation of native Bias Spectroscopy settings and traces."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from sitetune_stm.device.iv_monitor import (
    BIAS_CHANNEL_NAMES, CURRENT_CHANNEL_NAMES, normalize_channel_name,
)
from sitetune_stm.domain.bias_spectroscopy import NativeIVConfig
from sitetune_stm.domain.iv_sweep import IVPoint, IVSweepConfig
from sitetune_stm.domain.serialization import diagnostic_value
from sitetune_stm.domain.values import finite_float


FROZEN_Z_TOLERANCE_M = 1e-12


def iv_snapshot_fingerprint(snapshot: dict) -> str:
    """Compare native settings and working point; live Z/current can drift."""
    device = snapshot["device"]
    # The build identifies the protocol. Evidence text/time is audit metadata,
    # and reconfirming the same build must not look like an instrument change.
    stable = {"endpoint": snapshot["endpoint"], "build": snapshot["version"]["build"],
              "spectroscopy": snapshot["spectroscopy"],
              "workpoint": {key: device.get(key) for key in
                            ("bias_v", "z_feedback", "setpoint_a", "amplifier",
                             "switch_off_delay_s", "tip_lift_m", "signal_names", "input_slots",
                             "scan_status", "tip_xy_m")}}
    if "z_status" in device:
        stable["workpoint"]["z_status"] = device["z_status"]
    if device.get("z_feedback") is False:
        stable["workpoint"]["frozen_z_m"] = device.get("z_m")
    encoded = json.dumps(diagnostic_value(stable), sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def iv_frozen_z_matches(expected: dict, actual: dict) -> bool:
    """Keep every pre-Start readback within the same frozen-Z reference."""
    if expected.get("device", {}).get("z_feedback") is not False:
        return True
    if actual.get("device", {}).get("z_feedback") is not False:
        return False
    if ("z_status" in expected["device"]
            and actual["device"].get("z_status") != expected["device"]["z_status"]):
        return False
    try:
        reference_z = finite_float(expected.get("frozen_z_reference_m", expected["device"]["z_m"]), "Frozen Z reference")
        expected_z = finite_float(expected["device"]["z_m"], "Expected frozen Z")
        actual_z = finite_float(actual["device"]["z_m"], "Actual frozen Z")
    except (KeyError, TypeError, ValueError):
        return False
    tolerance = FROZEN_Z_TOLERANCE_M
    return (np.isclose(expected_z, reference_z, rtol=0, atol=tolerance)
            and np.isclose(actual_z, reference_z, rtol=0, atol=tolerance))


def iv_snapshots_match(expected: dict, actual: dict) -> bool:
    """Compare all native settings exactly, allowing at most 1 pm of frozen-Z readback variation.

    Keep each raw snapshot and its original fingerprint. Only normalize Z for
    this comparison, with feedback explicitly Off in both snapshots.
    """
    if expected.get("complete") is not True or actual.get("complete") is not True:
        return False
    for snapshot in (expected, actual):
        if snapshot.get("fingerprint") not in (None, iv_snapshot_fingerprint(snapshot)):
            return False
    if not iv_frozen_z_matches(expected, actual):
        return False
    measured = actual
    if (expected["device"].get("z_feedback") is False
            and actual["device"].get("z_feedback") is False):
        measured = {**actual, "device": {**actual["device"], "z_m": expected["device"]["z_m"]}}
    return iv_snapshot_fingerprint(expected) == iv_snapshot_fingerprint(measured)


def require_idle_linear_iv(snapshot: dict) -> None:
    native = snapshot["spectroscopy"]
    if native["status"] != 0 or snapshot["device"].get("scan_status") not in (None, False, 0):
        raise ValueError("Confirm scan and spectroscopy are idle. Settings not applied.")
    if native["sweep_mode"].lower() != "linear":
        raise ValueError("Only Linear mode is supported. Verify and select it in Nanonis.")
    if native.get("digital_sync", 0) != 0:
        raise ValueError("Native sync output is on. Verify on the instrument. Settings not applied.")


def native_setting_writes(config: NativeIVConfig | IVSweepConfig, snapshot: dict, module):
    """Plan all setters before writing anything. The caller executes them in native order."""
    native = snapshot["spectroscopy"]
    operations = []
    if (not np.isclose(native["limits"]["start_value"], config.v_min, rtol=1e-6, atol=1e-6)
            or not np.isclose(native["limits"]["end_value"], config.v_max, rtol=1e-6, atol=1e-6)):
        operations.append(("BiasSpectr.LimitsSet",
                           {"start_value": config.v_min, "end_value": config.v_max},
                           lambda: module.LimitsSet(config.v_min, config.v_max)))
    props = native["props"]
    offset = (config.z_offset_m if isinstance(config, NativeIVConfig)
              else finite_float(native["timing"]["z_offset"], "Preserved native Z offset"))
    properties = {"num_points": len(config.voltages), "z_offset": offset}
    properties_changed = props["num_points"] != len(config.voltages)
    if isinstance(config, NativeIVConfig):
        properties.update(num_sweeps=1, back_sweep=2, save_dialog=2)
        properties_changed = (properties_changed or props["num_sweeps"] != 1
                              or props["back_sweep"] != 0 or props.get("save_dialog") != 0)
    if properties_changed:
        operations.append(("BiasSpectr.PropsSet", properties,
                           lambda: module.PropsSet(**properties)))
    if isinstance(config, NativeIVConfig):
        # TimingSet has no keep sentinel. The device's maximum slew rate
        # stays in its original protocol form, including a returned +inf.
        timing = dict(native["timing"], **config.timing)
        if any(not np.isclose(native["timing"][key], value, rtol=1e-6,
                              atol=1e-15 if key == "z_offset" else 1e-9)
               for key, value in config.timing.items()):
            operations.append(("BiasSpectr.TimingSet", timing,
                               lambda: module.TimingSet(**timing)))
        advanced = native["advanced"]
        if advanced["reset_bias"] != 1 or advanced["z_controller_hold"] != 1:
            operations.append(("BiasSpectr.AdvPropsSet", {"reset_bias": 1, "z_controller_hold": 1},
                               lambda: module.AdvPropsSet(reset_bias=1, z_controller_hold=1)))
        names = snapshot["device"]["signal_names"]
        current_indexes = [index for index, name in enumerate(names)
                           if name.strip().lower() == "current (a)"]
        if len(current_indexes) != 1:
            raise ValueError("Cannot identify a unique Current (A) signal. Settings not applied.")
        if native["channels"][0] != current_indexes:
            operations.append(("BiasSpectr.ChsSet", {"channel_indexes": current_indexes},
                               lambda: module.ChsSet(current_indexes)))
    return operations


def validate_native_settings(config: NativeIVConfig | IVSweepConfig, snapshot: dict) -> None:
    if snapshot.get("complete") is not True:
        raise ValueError("Incomplete native settings. Sweep not started · " + str(snapshot.get("errors", {})))
    native = snapshot["spectroscopy"]
    if snapshot["device"].get("scan_status") not in (None, False, 0):
        raise ValueError("Scan still active. Verify it has stopped and read again. Sweep not started.")
    if native["status"] != 0:
        raise ValueError("Native Bias Spectroscopy is already running")
    if native["sweep_mode"].lower() != "linear":
        raise ValueError("I–V requires Linear mode. Verify MLS separately in Nanonis.")
    if isinstance(config, NativeIVConfig):
        config.validate_readback(native)
    else:
        props = native["props"]
        if props["num_sweeps"] != 1 or props["back_sweep"] != 0:
            raise ValueError("Verify one forward sweep in Nanonis (Num Sweeps = 1, Backward Sweep off).")
        if props["num_points"] != len(config.voltages):
            raise ValueError("Native point count differs from the requested range and step. Update in Nanonis and read again.")
        for key, voltage in (("start_value", config.v_min), ("end_value", config.v_max)):
            if not math.isclose(finite_float(native["limits"][key], key), voltage, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("Native voltage range differs. Update in Nanonis and read again.")
        advanced = native["advanced"]
        if advanced["z_controller_hold"] != 1 or advanced["reset_bias"] != 1:
            raise ValueError("Under Advanced, enable Z Controller Hold and Reset Bias, then read again.")
    if native.get("digital_sync", 0) != 0:
        raise ValueError("Native sync output is on. Verify on the instrument. Sweep not started.")
    channels = native["channels"]
    if (len(channels) == 2 and isinstance(channels[0], (list, tuple))
            and isinstance(channels[1], (list, tuple))):
        names = channels[1]
    else:
        # Before R11798, spectroscopy uses input slots instead of RT indices.
        slots = snapshot["device"].get("input_slots", ())
        names = [slot["name"] for slot in slots if slot["slot"] in channels]
    if sum(normalize_channel_name(name) in CURRENT_CHANNEL_NAMES for name in names) != 1:
        raise ValueError("Select one native Current (A) channel. Current 100 and other signals are unsupported.")


def native_iv_points(config: NativeIVConfig | IVSweepConfig, result: dict, *, stopped: bool = False) -> tuple[IVPoint, ...]:
    """Use returned voltage/current channels, never invent sample copies."""
    data = result["data_dict"]
    def channel(aliases):
        matches = [name for name in data if normalize_channel_name(name) in aliases]
        if len(matches) != 1:
            raise ValueError(f"Expected unique native voltage and current channels. Received {tuple(data)}")
        array = np.asarray(data[matches[0]], dtype=float)
        if array.ndim != 1:
            raise ValueError("Unexpected spectroscopy dimensions or nonfinite samples")
        return array
    voltage = channel(BIAS_CHANNEL_NAMES)
    current = channel(CURRENT_CHANNEL_NAMES)
    if len(voltage) != len(current) or len(voltage) > len(config.voltages):
        raise ValueError("Native voltage and current lengths differ")
    if not np.isfinite(voltage).all() or not np.allclose(voltage, config.voltages[:len(voltage)], rtol=1e-5, atol=1e-6):
        raise ValueError("Returned voltage axis differs from the confirmed linear range or step")
    # Acknowledged early stops can pad unmeasured current positions with NaN.
    # Keep only a contiguous measured prefix; never fill from live samples.
    if stopped and np.isnan(current).any():
        first_missing = int(np.flatnonzero(np.isnan(current))[0])
        if not np.isnan(current[first_missing:]).all():
            raise ValueError("Native current data are discontinuous")
        voltage, current = voltage[:first_missing], current[:first_missing]
    if not np.isfinite(current).all():
        raise ValueError("Unexpected spectroscopy dimensions or nonfinite samples")
    return tuple(IVPoint(float(v), (float(i),)) for v, i in zip(voltage, current, strict=True))
