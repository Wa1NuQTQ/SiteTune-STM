"""Shared closed-loop approach, contact verification and feedback restoration."""
from concurrent.futures import CancelledError
from datetime import datetime, timezone
import math
import time

from sitetune_stm.domain.workpoint import Workpoint
from sitetune_stm.science.scan_grid import validate_grid_frame
from sitetune_stm.domain.scan import ScanConfig


# Closed-loop motion at a contact site should settle well within a 30 pm recipe step.
CLOSED_LOOP_Z_SPAN_M = 10e-12
CLOSED_LOOP_CURRENT_FRACTION = .20


class JunctionNotSettled(RuntimeError):
    """Feedback remained on, but the readbacks did not authorize opening it."""


class ContactDepthUnconfirmed(ValueError):
    """The contact ended without a confirmed depth; restore before rescanning."""


def _cancelled(stop):
    if stop.is_set():
        raise CancelledError("Tip operation stopped")


class TipContact:
    SETTLE_S = 2.
    SETTLE_TIMEOUT_S = SETTLE_S + 5
    FEEDBACK_RECOVERY_WAIT_S = 2.
    CLEAN_TIP_LIFT_WAIT_S = 2.
    READBACK_INTERVAL_S = .1
    APPROACH_TIMEOUT_S = 5.

    def __init__(self, device):
        self.device = device

    def ready(self, image, imaging):
        """Check the actual field, sampling and feedback just before moving."""
        readback = self.device.read_scan_parameters()
        x, y, sx, sy, angle = readback["frame"]
        px, py = readback["buffer"][-2:]
        if readback["scanning"] or not math.isclose(angle, 0., abs_tol=1e-4):
            raise ValueError("Scan active or field rotated")
        planned = image.config
        validate_grid_frame(planned, ScanConfig(x, y, sx, sy, px, py, planned.channels), label="Before pickup")
        state = self.device.read_relocation_state()
        if ((px, py) != (planned.pixels_x, planned.pixels_y) or not imaging.matches(state)
                or not state["z_feedback"] or state["z_status"] != 2):
            raise ValueError("Sampling, feedback or setpoint differs from the accepted frame")
        return state

    def _settled_junction(self, xy, workpoint, stop, *, cleaning=False):
        """Wait at the contact site, allowing a loaded tip to reach bare-gold cleaning."""
        start = time.monotonic()
        recent = []
        while True:
            _cancelled(stop)
            state = self.device.read_workpoint()
            measured_xy = self.device.tip_position()
            if (not workpoint.matches(state) or not state["z_feedback"] or state["z_status"] != 2
                    or any(not math.isclose(a, b, rel_tol=0, abs_tol=self.device.TIP_XY_READBACK_TOLERANCE_M)
                           for a, b in zip(xy, measured_xy, strict=True))):
                raise ValueError("Feedback, setpoint or position changed during settling. No approach.")
            recent = (recent + [{"z_m":state["z_m"], "current_a":state["current_a"],
                                  "elapsed_s":time.monotonic()-start}])[-3:]
            currents = [s["current_a"] for s in recent]
            heights = [s["z_m"] for s in recent]
            expected = abs(workpoint.setpoint_a)
            # Nanonis can use an unsigned setpoint with a signed tunnelling current.
            tolerance = expected * CLOSED_LOOP_CURRENT_FRACTION
            if (recent[-1]["elapsed_s"] >= self.SETTLE_S and len(recent) == 3
                    and (cleaning or (all(abs(abs(i) - expected) <= tolerance for i in currents)
                                      and max(currents)-min(currents) <= tolerance
                                      and max(heights)-min(heights) <= CLOSED_LOOP_Z_SPAN_M))):
                return {"samples":recent, "readback":state, "xy_m":list(measured_xy),
                        "max_z_span_m": None if cleaning else CLOSED_LOOP_Z_SPAN_M,
                        "current_tolerance_a": None if cleaning else tolerance,
                        "requested_wait_s": self.SETTLE_S,
                        "preparation_mode": "bare_gold_cleaning" if cleaning else "molecule_pickup",
                        "on_current_a": currents[-1], "on_z_span_m": max(heights)-min(heights)}
            if recent[-1]["elapsed_s"] >= self.SETTLE_TIMEOUT_S:
                error = JunctionNotSettled("Current or height unstable with feedback On. No approach.")
                error.samples = recent
                raise error
            stop.wait(self.READBACK_INTERVAL_S)

    def _verify_depth(self, evidence, closed_loop, xy, stop, *, cleaning=False, hold_deadline=None):
        """Compare frozen Z with the measured feedback-On reference for this contact."""
        requested = evidence["requested_m"]
        baseline = [evidence["before"]["z_m"]]
        if not cleaning:
            baseline = [s["z_m"] for s in closed_loop["samples"]] + baseline
        tolerance = max(2 * CLOSED_LOOP_Z_SPAN_M, .05 * abs(requested))
        trace = {"requested_m": requested, "on_z_range_m": [min(baseline), max(baseline)],
                 "tolerance_m": tolerance, "observed_motion_m": [],
                 "baseline_source": "last_feedback_on_readback" if cleaning else "settled_on_envelope"}
        if max(baseline) - min(baseline) <= CLOSED_LOOP_Z_SPAN_M:
            deadline = time.monotonic() + evidence.get("switch_off_delay_s", 0.) + self.APPROACH_TIMEOUT_S
            if hold_deadline is not None:
                deadline = min(deadline, hold_deadline)
                trace["hold_deadline_monotonic"] = hold_deadline
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    settled = self.device.read_settled_iv_tip_lift(evidence, expected_xy=xy, cancel_event=stop,
                        **({"timeout_s": remaining} if hold_deadline is not None else {}))
                except TimeoutError as error:
                    diagnostic = getattr(error, "height_check", {})
                    if (diagnostic.get("deadline_basis") != "bounded_read_only_tip_lift_check"
                            or diagnostic.get("read_error")):
                        raise  # A TCP timeout is not a completed local height check.
                    trace["settling_deadline"] = diagnostic
                    break
                measured = settled["readback"]["z_m"] - sum(baseline) / len(baseline)
                trace["observed_motion_m"].append(measured)
                if (measured * requested > 0 and abs(measured - requested) <= tolerance
                        and time.monotonic() <= deadline):
                    return {**settled, "approach": trace}
                # A stationary initial read can precede native motion. Opposite motion or
                # overshoot is different: restore feedback immediately, without a hold.
                if measured > tolerance or measured < requested - tolerance or time.monotonic() >= deadline:
                    break
                _cancelled(stop)
                stop.wait(min(self.READBACK_INTERVAL_S, max(0., deadline - time.monotonic())))
        error = ContactDepthUnconfirmed("Measured Z response to tip lift unconfirmed. Ending approach.")
        error.height_check = trace
        raise error

    def perform(self, xy, depth_pm, recipe, imaging, state, stop, *, cleaning=False):
        """One XY move, a single native feedback cycle, then verified restoration before travel."""
        _cancelled(stop)
        actual_xy = self.device.move_tip(*xy, operator_confirmed=True)
        _cancelled(stop)
        workpoint = Workpoint(recipe.bias_v, recipe.setpoint_pa * 1e-12)
        state = self.device.apply_workpoint(workpoint, expected_state=state, operator_confirmed=True,
                                             cancel_event=stop)
        try:
            closed_loop = self._settled_junction(xy, workpoint, stop, cleaning=cleaning)
        except (JunctionNotSettled, CancelledError) as error:
            # No Off command was sent. Restore the known workpoint only with feedback verified On.
            error.restored_before_approach = self.device.apply_workpoint(imaging, expected_state=state,
                                                                        operator_confirmed=True)
            raise
        try:
            evidence = self.device.prepare_iv_tip_lift(depth_pm * 1e-12,
                expected_state=closed_loop["readback"], expected_xy=xy,
                operator_confirmed=True, cancel_event=stop,
                **({"feedback_off_wait_s": self.CLEAN_TIP_LIFT_WAIT_S} if cleaning else {}))
        except CancelledError as error:
            if cleaning and getattr(error, "tip_lift_evidence", {}).get("feedback_off_requested") is False:
                # Cancelling the new On wait must not issue Off. Restore only
                # the imaging point after the controller confirms feedback On.
                error.restored_before_approach = self.device.apply_workpoint(
                    imaging, expected_state=closed_loop["readback"], operator_confirmed=True)
            raise
        # Once the controller acknowledges Off, finish the known restoration even on Stop.
        # A failed/ambiguous acknowledgement never reaches here and is not retried.
        contact_error = None
        settled = None
        hold = {"requested_s": recipe.hold_s, "timing_reference": "feedback_off_confirmed"}
        try:
            confirmed_at = float(evidence.get("feedback_off_confirmed_monotonic", time.monotonic()))
            if not math.isfinite(confirmed_at) or confirmed_at > time.monotonic():
                raise ValueError("Invalid feedback-off timing. Hold stopped.")
            hold_deadline = confirmed_at + recipe.hold_s
            hold["started_monotonic"] = confirmed_at
            settled = self._verify_depth(evidence, closed_loop, xy, stop, cleaning=cleaning,
                                         hold_deadline=hold_deadline)
            remaining = max(0., hold_deadline - time.monotonic())
            stop.wait(remaining)
            hold["elapsed_s"] = time.monotonic() - confirmed_at
            _cancelled(stop)
        except Exception as error:
            contact_error = error
            if "started_monotonic" in hold:
                hold["elapsed_s"] = time.monotonic() - hold["started_monotonic"]
            error.contact_hold = hold
            # End an unconfirmed approach immediately, then use imaging to
            # review it. All other errors still propagate after restoration.
            if not isinstance(error, ContactDepthUnconfirmed):
                raise
        finally:
            # Corral resumes at its first pickup depth. I–V restores its own pre-clean setting.
            depths = getattr(recipe, "pickup_pm", ())
            reset_lift = depths[0] * 1e-12 if cleaning and depths else None
            restored = self.device.restore_iv_tip_lift(
                evidence, expected_xy=xy, operator_confirmed=True,
                restored_tip_lift_m=reset_lift,
                reset_tip_lift=cleaning,
                feedback_on_wait_s=self.FEEDBACK_RECOVERY_WAIT_S if cleaning else 0.)
            if "feedback_on_confirmed_monotonic" in restored and "started_monotonic" in hold:
                hold["feedback_off_until_on_confirmed_s"] = (
                    restored["feedback_on_confirmed_monotonic"] - hold["started_monotonic"])
            image_state = self.device.apply_workpoint(imaging, expected_state=restored["after"], operator_confirmed=True)
            if contact_error is not None:
                contact_error.restored_after_contact = image_state
        recovery_wait = (restored["feedback_on_wait"] if cleaning else
                         {"requested_s": self.FEEDBACK_RECOVERY_WAIT_S,
                          "started_at_utc": datetime.now(timezone.utc).isoformat()})
        try:
            _cancelled(stop)
            if not cleaning:
                started = time.monotonic()
                stop.wait(self.FEEDBACK_RECOVERY_WAIT_S)
                recovery_wait["elapsed_s"] = time.monotonic() - started
            _cancelled(stop)
        except CancelledError as error:
            error.restored_after_contact = image_state
            raise
        if contact_error is not None:
            # Only a completed, freshly confirmed restoration authorizes return
            # travel. In particular a failed On command must never be softened.
            image_state = self.device.read_workpoint()
            measured_xy = self.device.tip_position()
            if (not imaging.matches(image_state) or not image_state["z_feedback"] or image_state["z_status"] != 2
                    or not all(math.isfinite(image_state[key]) for key in ("bias_v", "setpoint_a", "current_a", "z_m"))
                    or any(not math.isclose(a, b, rel_tol=0, abs_tol=self.device.TIP_XY_READBACK_TOLERANCE_M)
                           for a, b in zip(xy, measured_xy, strict=True))):
                raise ValueError("Approach height and restoration of feedback, imaging or position unverified. No rescan.")
            _cancelled(stop)
        result = {"actual_xy_m": list(actual_xy), "closed_loop":closed_loop, "contact": evidence, "settled": settled,
                  "hold": hold, "restored": restored, "imaging_readback": image_state,
                  "feedback_recovery_wait": recovery_wait, "depth_confirmed": contact_error is None,
                  "contact_sequence": "feedback-off-hold-delayed-reset-v2"}
        if contact_error is not None:
            result.update(warning=str(contact_error), height_check=contact_error.height_check,
                          contact_outcome="unconfirmed_depth_return_to_rescan")
        return result
