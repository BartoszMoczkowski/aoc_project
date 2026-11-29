"""Deterministic, human-reviewable finite-state machine (Solution C)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ipad_pipeline.config import Stage2Config
from ipad_pipeline.stage2.features import (
    ATT_IDX,
    ATT_MAD_FLOORS,
    FLOW_IDX,
    KIN_IDX,
    KIN_MAD_FLOORS,
    PRESENT_IDX,
)


@dataclass
class ClipScoreResult:
    """Calibrated scalar anomaly score, 4 subchannels, state sequence, and audit events."""

    score: np.ndarray
    kinematic: np.ndarray
    attribute: np.ndarray
    dwell: np.ndarray
    transition: np.ndarray
    states: np.ndarray
    events: list[dict]

    def to_dict(self) -> dict:
        """Convert to plain dictionary matching the legacy score_clip() schema."""
        return {
            "score": self.score,
            "kinematic": self.kinematic,
            "attribute": self.attribute,
            "dwell": self.dwell,
            "transition": self.transition,
            "states": self.states,
            "events": self.events,
        }


def smooth_circular_states(
    states: np.ndarray, n_states: int, win: int = 5
) -> np.ndarray:
    """Smooth discrete circular state indices without boundary wraparound artifacts."""
    n = len(states)
    if n < win or win <= 1:
        return states
    pad = win // 2
    theta = (2.0 * math.pi / n_states) * states.astype(np.float64)
    c = np.convolve(
        np.pad(np.cos(theta), pad, mode="edge"), np.ones(win) / win, mode="valid"
    )
    s = np.convolve(
        np.pad(np.sin(theta), pad, mode="edge"), np.ones(win) / win, mode="valid"
    )
    ang = np.arctan2(s, c) % (2.0 * math.pi)
    return (np.round(ang * (n_states / (2.0 * math.pi))).astype(np.int32)) % n_states


def motion_direction_tag(vx: float, vy: float, speed: float) -> str:
    """Human-readable motion label for an FSM state."""
    if speed < 0.002:
        return "dwell"
    if abs(vx) >= abs(vy):
        return "move_right" if vx >= 0 else "move_left"
    return "move_down" if vy >= 0 else "move_up"


@dataclass
class CycleFSM:
    """Human-reviewable finite-state machine induced from normal training cycles."""

    n_states: int
    kin_med: np.ndarray
    kin_mad: np.ndarray
    att_med: np.ndarray
    att_mad: np.ndarray
    present_rate: np.ndarray
    allowed_transitions: np.ndarray
    transition_counts: np.ndarray
    dwell_lo: np.ndarray
    dwell_med: np.ndarray
    dwell_hi: np.ndarray
    state_labels: list[str]
    channel_med: np.ndarray
    channel_mad: np.ndarray

    def to_dict(self) -> dict:
        """Serialize FSM parameters to JSON-compatible dictionary."""
        return {
            "n_states": int(self.n_states),
            "kin_med": self.kin_med.tolist(),
            "kin_mad": self.kin_mad.tolist(),
            "att_med": self.att_med.tolist(),
            "att_mad": self.att_mad.tolist(),
            "present_rate": self.present_rate.tolist(),
            "allowed_transitions": self.allowed_transitions.astype(int).tolist(),
            "transition_counts": self.transition_counts.astype(int).tolist(),
            "dwell_lo": self.dwell_lo.astype(int).tolist(),
            "dwell_med": self.dwell_med.tolist(),
            "dwell_hi": self.dwell_hi.astype(int).tolist(),
            "state_labels": list(self.state_labels),
            "channel_med": self.channel_med.tolist(),
            "channel_mad": self.channel_mad.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> CycleFSM:
        """Reconstruct a CycleFSM from a serialized dictionary."""
        return cls(
            n_states=int(d["n_states"]),
            kin_med=np.asarray(d["kin_med"], dtype=np.float32),
            kin_mad=np.asarray(d["kin_mad"], dtype=np.float32),
            att_med=np.asarray(d["att_med"], dtype=np.float32),
            att_mad=np.asarray(d["att_mad"], dtype=np.float32),
            present_rate=np.asarray(d["present_rate"], dtype=np.float32),
            allowed_transitions=np.asarray(d["allowed_transitions"], dtype=bool),
            transition_counts=np.asarray(d["transition_counts"], dtype=np.int32),
            dwell_lo=np.asarray(d["dwell_lo"], dtype=np.int32),
            dwell_med=np.asarray(d["dwell_med"], dtype=np.float32),
            dwell_hi=np.asarray(d["dwell_hi"], dtype=np.int32),
            state_labels=list(d["state_labels"]),
            channel_med=np.asarray(d["channel_med"], dtype=np.float32),
            channel_mad=np.asarray(d["channel_mad"], dtype=np.float32),
        )

    @staticmethod
    def _compute_clip_shifts(
        valid_clips: list[np.ndarray],
        train_clips_feats: list[np.ndarray],
        n_states: int,
        stage1_shifts: list[int] | None,
        stage1_n_phases: int | None,
    ) -> list[int]:
        if (
            stage1_shifts is not None
            and stage1_n_phases
            and len(stage1_shifts) == len(train_clips_feats)
        ):
            return [
                int(round(sh * n_states / stage1_n_phases)) % n_states
                for sh, f in zip(stage1_shifts, train_clips_feats)
                if len(f) > 0
            ]

        sigs: list[np.ndarray] = []
        for f in valid_clips:
            clip_len = len(f)
            sig = np.empty((n_states, len(KIN_IDX)), dtype=np.float32)
            for q in range(n_states):
                lo = int(q * clip_len / n_states)
                hi = max(int((q + 1) * clip_len / n_states), lo + 1)
                sig[q] = np.median(f[lo:hi, KIN_IDX], axis=0)
            sig -= sig.mean(axis=0, keepdims=True)
            sig /= np.std(sig, axis=0, keepdims=True) + np.float32(1e-4)
            sigs.append(sig)

        ref = sigs[0]
        return [
            int(
                np.argmax(
                    [
                        -float(np.mean(np.abs(ref - np.roll(s, -sh, axis=0))))
                        for sh in range(n_states)
                    ]
                )
            )
            for s in sigs
        ]

    @staticmethod
    def _fit_state_distributions(
        valid_clips: list[np.ndarray], shifts: list[int], n_states: int
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[str],
    ]:
        kin_med = np.zeros((n_states, len(KIN_IDX)), dtype=np.float32)
        kin_mad = np.zeros((n_states, len(KIN_IDX)), dtype=np.float32)
        att_med = np.zeros((n_states, len(ATT_IDX)), dtype=np.float32)
        att_mad = np.zeros((n_states, len(ATT_IDX)), dtype=np.float32)
        present_rate = np.zeros(n_states, dtype=np.float32)
        state_labels: list[str] = []

        for q in range(n_states):
            chunks = []
            for f, sh in zip(valid_clips, shifts):
                clip_len = len(f)
                src_q = (q + sh) % n_states
                lo = int(src_q * clip_len / n_states)
                hi = max(int((src_q + 1) * clip_len / n_states), lo + 1)
                chunks.append(f[lo:hi])
            slab = np.concatenate(chunks, axis=0)

            km = np.median(slab[:, KIN_IDX], axis=0)
            kd = np.maximum(
                np.median(np.abs(slab[:, KIN_IDX] - km), axis=0), KIN_MAD_FLOORS
            )
            kin_med[q] = km
            kin_mad[q] = kd

            pres_mask = slab[:, PRESENT_IDX] > 0.5
            att_src = (
                slab[pres_mask][:, ATT_IDX] if np.any(pres_mask) else slab[:, ATT_IDX]
            )
            am = np.median(att_src, axis=0)
            ad = np.maximum(np.median(np.abs(att_src - am), axis=0), ATT_MAD_FLOORS)
            att_med[q] = am
            att_mad[q] = ad

            present_rate[q] = float(np.mean(slab[:, PRESENT_IDX]))
            dir_tag = motion_direction_tag(float(km[2]), float(km[3]), float(km[4]))
            state_labels.append(
                f"S{q:02d} (x={km[0]:.2f}, y={km[1]:.2f}, {dir_tag}, area={km[6]:.2f})"
            )

        return kin_med, kin_mad, att_med, att_mad, present_rate, state_labels

    def _fit_transitions_and_dwells(
        self, valid_clips: list[np.ndarray], dwell_tol_factor: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_states = self.n_states
        trans_counts = np.zeros((n_states, n_states), dtype=np.int32)
        dwell_samples: list[list[int]] = [[] for _ in range(n_states)]

        for f in valid_clips:
            q_seq = self.assign_states(f)
            if len(q_seq) == 0:
                continue
            prev_q = int(q_seq[0])
            run_len = 1
            for t in range(1, len(q_seq)):
                q = int(q_seq[t])
                if q == prev_q:
                    run_len += 1
                else:
                    trans_counts[prev_q, q] += 1
                    dwell_samples[prev_q].append(run_len)
                    prev_q = q
                    run_len = 1
            dwell_samples[prev_q].append(run_len)

        allowed = (trans_counts > 0) | np.eye(n_states, dtype=bool)
        for q in range(n_states):
            allowed[q, (q + 1) % n_states] = True

        med_len = float(np.median([len(f) for f in valid_clips]))
        nominal = max(4.0, med_len / n_states)
        dwell_lo = np.empty(n_states, dtype=np.int32)
        dwell_med = np.empty(n_states, dtype=np.float32)
        dwell_hi = np.empty(n_states, dtype=np.int32)

        for q in range(n_states):
            if dwell_samples[q]:
                arr = np.asarray(dwell_samples[q], dtype=np.float32)
                d_med = float(np.median(arr))
                d_p5 = float(np.percentile(arr, 5))
                d_p95 = float(np.percentile(arr, 95))
            else:
                d_med, d_p5, d_p95 = nominal, nominal * 0.5, nominal * 1.5
            dwell_med[q] = max(1.0, d_med)
            dwell_lo[q] = max(1, int(math.floor(d_p5 * 0.5)))
            dwell_hi[q] = max(5, int(math.ceil(d_p95 * dwell_tol_factor)))

        return allowed, trans_counts, dwell_lo, dwell_med, dwell_hi

    def _calibrate_channels(
        self, valid_clips: list[np.ndarray], cfg: Stage2Config
    ) -> tuple[np.ndarray, np.ndarray]:
        raw_ch = [self._compute_raw_channels(f, cfg)[0] for f in valid_clips]
        stacked = np.concatenate(raw_ch, axis=0)
        ch_med = np.median(stacked, axis=0).astype(np.float32)
        ch_mad = (
            np.median(np.abs(stacked - ch_med), axis=0) + np.float32(0.05)
        ).astype(np.float32)
        return ch_med, ch_mad

    @classmethod
    def induce(
        cls,
        train_clips_feats: list[np.ndarray],
        cfg: Stage2Config,
        stage1_shifts: list[int] | None = None,
        stage1_n_phases: int | None = None,
    ) -> CycleFSM:
        """Induce ordered FSM states, allowed transitions, and dwell bands from normal cycles."""
        valid_clips = [f for f in train_clips_feats if len(f) > 0]
        if not valid_clips:
            raise ValueError("no valid training clips for FSM induction")

        n_states = cfg.n_states
        shifts = cls._compute_clip_shifts(
            valid_clips, train_clips_feats, n_states, stage1_shifts, stage1_n_phases
        )
        kin_med, kin_mad, att_med, att_mad, present_rate, state_labels = (
            cls._fit_state_distributions(valid_clips, shifts, n_states)
        )

        fsm = cls(
            n_states=n_states,
            kin_med=kin_med,
            kin_mad=kin_mad,
            att_med=att_med,
            att_mad=att_mad,
            present_rate=present_rate,
            allowed_transitions=np.eye(n_states, dtype=bool),
            transition_counts=np.zeros((n_states, n_states), dtype=np.int32),
            dwell_lo=np.ones(n_states, dtype=np.int32),
            dwell_med=np.ones(n_states, dtype=np.float32),
            dwell_hi=np.full(n_states, 30, dtype=np.int32),
            state_labels=state_labels,
            channel_med=np.zeros(4, dtype=np.float32),
            channel_mad=np.ones(4, dtype=np.float32),
        )

        allowed, trans_counts, dwell_lo, dwell_med, dwell_hi = (
            fsm._fit_transitions_and_dwells(valid_clips, cfg.dwell_tol_factor)
        )
        fsm.allowed_transitions = allowed
        fsm.transition_counts = trans_counts
        fsm.dwell_lo = dwell_lo
        fsm.dwell_med = dwell_med
        fsm.dwell_hi = dwell_hi

        fsm.channel_med, fsm.channel_mad = fsm._calibrate_channels(valid_clips, cfg)
        return fsm

    def assign_states(self, feats: np.ndarray) -> np.ndarray:
        """Assign each frame to its closest kinematic FSM state and smooth circularly."""
        if len(feats) == 0:
            return np.empty(0, dtype=np.int32)
        kin = feats[:, KIN_IDX]
        diff = (
            np.abs(kin[:, None, :] - self.kin_med[None, :, :])
            / self.kin_mad[None, :, :]
        )
        raw_q = np.argmin(diff.mean(axis=2), axis=1).astype(np.int32)
        return smooth_circular_states(raw_q, self.n_states, win=5)

    def _evaluate_dwell_and_transitions(
        self, states: np.ndarray, flow_dev: np.ndarray, smooth_window: int
    ) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        n = len(states)
        raw_dwell = flow_dev.copy()
        raw_trans = np.zeros(n, dtype=np.float32)
        events: list[dict] = []

        prev_q = int(states[0])
        dwell = 1
        is_first_state = True
        logged_dwell_run = False

        for t in range(1, n):
            q = int(states[t])
            if q == prev_q:
                dwell += 1
                if dwell > self.dwell_hi[q]:
                    raw_dwell[t] += float(
                        (dwell - self.dwell_hi[q]) / (self.dwell_med[q] + 1.0)
                    )
                    if not logged_dwell_run:
                        logged_dwell_run = True
                        events.append(
                            {
                                "type": "DWELL_EXCEEDED",
                                "frame": t,
                                "state": self.state_labels[q],
                                "observed_dwell": int(dwell),
                                "max_allowed": int(self.dwell_hi[q]),
                            }
                        )
            else:
                if not self.allowed_transitions[prev_q, q]:
                    hi_idx = min(n, t + smooth_window)
                    raw_trans[t:hi_idx] += np.float32(1.0)
                    events.append(
                        {
                            "type": "ILLEGAL_TRANSITION",
                            "frame": t,
                            "from_state": self.state_labels[prev_q],
                            "to_state": self.state_labels[q],
                        }
                    )
                if not is_first_state and dwell < self.dwell_lo[prev_q]:
                    hi_idx = min(n, t + smooth_window)
                    short_pen = float(
                        (self.dwell_lo[prev_q] - dwell) / (self.dwell_lo[prev_q] + 1.0)
                    )
                    raw_dwell[t:hi_idx] += np.float32(short_pen)
                prev_q = q
                dwell = 1
                is_first_state = False
                logged_dwell_run = False

        return raw_dwell, raw_trans, events

    def _compute_raw_channels(
        self, feats: np.ndarray, cfg: Stage2Config
    ) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        """Compute (N, 4) raw [kin, att, dwell, trans] signals, state seq, and audit events."""
        n = len(feats)
        if n == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty(0, dtype=np.int32),
                [],
            )

        states = self.assign_states(feats)
        kin_all = np.mean(
            np.abs(feats[:, KIN_IDX] - self.kin_med[states]) / self.kin_mad[states],
            axis=1,
        ).astype(np.float32)
        missing_penalty = (
            (feats[:, PRESENT_IDX] < 0.5) & (self.present_rate[states] > 0.8)
        ).astype(np.float32) * np.float32(5.0)
        raw_kin = kin_all + missing_penalty

        att_all = np.mean(
            np.abs(feats[:, ATT_IDX] - self.att_med[states]) / self.att_mad[states],
            axis=1,
        ).astype(np.float32)
        raw_att = np.where(feats[:, PRESENT_IDX] > 0.5, att_all, np.float32(0.0))

        flow_dev = (
            np.mean(
                np.abs(feats[:, FLOW_IDX] - self.kin_med[states][:, [4, 5]])
                / self.kin_mad[states][:, [4, 5]],
                axis=1,
            ).astype(np.float32)
            * np.float32(0.5)
        )

        raw_dwell, raw_trans, events = self._evaluate_dwell_and_transitions(
            states, flow_dev, cfg.smooth_window
        )
        stacked = np.column_stack([raw_kin, raw_att, raw_dwell, raw_trans]).astype(
            np.float32
        )
        return stacked, states, events

    def _append_peak_deviation_events(
        self, z: np.ndarray, states: np.ndarray, events: list[dict]
    ) -> None:
        peak_att_idx = int(np.argmax(z[:, 1]))
        if float(z[peak_att_idx, 1]) > 3.0:
            q_a = int(states[peak_att_idx])
            events.append(
                {
                    "type": "ATTRIBUTE_MISMATCH",
                    "frame": peak_att_idx,
                    "state": self.state_labels[q_a],
                    "z_score": round(float(z[peak_att_idx, 1]), 2),
                }
            )
        peak_kin_idx = int(np.argmax(z[:, 0]))
        if float(z[peak_kin_idx, 0]) > 3.0:
            q_k = int(states[peak_kin_idx])
            events.append(
                {
                    "type": "KINEMATIC_DEVIATION",
                    "frame": peak_kin_idx,
                    "state": self.state_labels[q_k],
                    "z_score": round(float(z[peak_kin_idx, 0]), 2),
                }
            )

    def score_clip(self, feats: np.ndarray, cfg: Stage2Config) -> ClipScoreResult:
        """Score one clip and return calibrated scalar curve, subchannels, and events."""
        raw_ch, states, events = self._compute_raw_channels(feats, cfg)
        n = len(raw_ch)
        if n == 0:
            empty = np.empty(0, dtype=np.float32)
            return ClipScoreResult(
                score=empty,
                kinematic=empty,
                attribute=empty,
                dwell=empty,
                transition=empty,
                states=np.empty(0, dtype=np.int32),
                events=[],
            )

        z = np.clip(
            (raw_ch - self.channel_med[None, :]) / self.channel_mad[None, :],
            np.float32(0.0),
            np.float32(cfg.sat_z),
        )
        s_raw = np.mean(z, axis=1).astype(np.float32)
        win = max(1, int(cfg.smooth_window))
        if win > 1 and n >= win:
            pad_l = (win - 1) // 2
            pad_r = win - 1 - pad_l
            kernel = np.ones(win, dtype=np.float32) / np.float32(win)
            s_smooth = np.convolve(
                np.pad(s_raw, (pad_l, pad_r), mode="edge"), kernel, mode="valid"
            ).astype(np.float32)
        else:
            s_smooth = s_raw

        self._append_peak_deviation_events(z, states, events)
        return ClipScoreResult(
            score=s_smooth,
            kinematic=z[:, 0],
            attribute=z[:, 1],
            dwell=z[:, 2],
            transition=z[:, 3],
            states=states,
            events=events,
        )
