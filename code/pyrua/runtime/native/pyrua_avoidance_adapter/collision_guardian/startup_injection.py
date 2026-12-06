
from __future__ import annotations

from types import SimpleNamespace
import math

import numpy as np

from .common import write_json
from .live_geometry import board_corners, clip_board_height


STARTUP_POLICY = 'startup-motion-v1'
VERIFIED_PLACEMENT = 'verified-live-step-v1'


class StartupInjectionMixin:
    def _init_startup(self):
        self.startup_start_step = int(self.robot.sim_steps)
        self.startup_history = [dict(
            native_step=self.startup_start_step,
            eef=np.asarray(self.robot.get_cartesian('arm'), float).tolist(),
            action_xy=[0., 0.],
        )]
        self.startup_status = 'OBSERVING'
        self.startup_failure = None
        self.startup_attempted = False

    def _observe_startup_step(self, action, context):
        if self.startup_attempted or len(self.startup_history) > self.config.startup_observation_steps:
            return
        step = int(context['native_step'])
        if step <= self.startup_history[-1]['native_step']:
            return
        if step != self.startup_history[-1]['native_step'] + 1:
            self.startup_failure = 'STARTUP_STEP_SEQUENCE_BROKEN'
        self.startup_history.append(dict(
            native_step=step, eef=np.asarray(self.robot.get_cartesian('arm'), float).tolist(),
            action_xy=np.asarray(action, float)[:2].tolist(),
        ))
        if step - self.startup_start_step == self.config.startup_observation_steps:
            self.startup_status = 'READY'

    def _startup_direction(self):
        observed = np.asarray(self.startup_history[-1]['eef']) - self.startup_history[0]['eef']
        direction = np.r_[observed[:2], 0.]
        source = 'first_two_real_step_displacement'
        
        
        if np.linalg.norm(direction) < 1e-4:
            direction = np.r_[np.sum([r['action_xy'] for r in self.startup_history[1:]], axis=0), 0.]
            source = 'first_two_executed_action_directions'
        length = float(np.linalg.norm(direction))
        return (None, None) if length < 1e-9 else (direction / length, source)

    def _startup_candidates(self, geometry, subject, direction, snapshot, audits):
        points = np.asarray(subject.points_world, float)
        tangent = np.array([direction[1], -direction[0], 0.])
        rotation = np.column_stack((tangent, direction, [0., 0., 1.]))
        front = float(np.max(points @ direction))
        tangent_mid = float((np.min(points @ tangent) + np.max(points @ tangent)) / 2)
        z_mid = float((np.min(points[:, 2]) + np.max(points[:, 2])) / 2)
        low, high = (np.asarray(geometry['workspace'][key], float) for key in ('min_xyz', 'max_xyz'))
        table = float(geometry.get('table_z_m', 0.))
        for index, offset in enumerate(self.config.candidate_z_offsets_m[:self.config.max_candidates]):
            center = (tangent_mid * tangent
                      + (front + self.config.board_size_m[1]/2 + self.config.initial_clearance_m) * direction
                      + np.array([0., 0., z_mid + offset]))
            center, size, clipping = clip_board_height(
                center, self.config.board_size_m,
                max(low[2], table + self.config.height_above_table_m[0]),
                min(high[2], table + self.config.height_above_table_m[1]),
            )
            row = dict(candidate_index=index, height_clip=clipping, first_failure=None)
            audits.append(row)
            if center is None:
                row['first_failure'] = 'NO_BOARD_AFTER_HEIGHT_CLIP'
                continue
            row['size_m'] = size.tolist()
            corners = board_corners(center, rotation, size)
            if np.any(corners[:, :2] < low[:2]) or np.any(corners[:, :2] > high[:2]):
                row['first_failure'] = 'OUT_OF_WORKSPACE'
                continue
            self.preview.restore(snapshot)
            self.preview_board.set_size(size)
            distances = self.preview_board.distances(center, rotation)
            clearance = min((float(d) for _, _, d in distances), default=0.)
            row['initial_clearance_m'] = clearance
            if not math.isfinite(clearance) or clearance < self.config.initial_clearance_m:
                row['first_failure'] = 'INITIAL_CLEARANCE_TOO_SMALL'
                continue
            yield dict(center=center.tolist(), rotation=rotation.tolist(), size_m=size.tolist(),
                       height_clip=clipping, direction=direction.tolist(), candidate_index=index,
                       subject=subject.as_dict(), initial_clearance_m=clearance,
                       validation_mode='startup_placement_pending_actual')

    def _before_startup_action(self, action, context):
        from .step_injection import resolve_injection_subject, _rotation_to_wxyz

        audit = self._current_action_audit
        if self.startup_attempted:
            audit.update(stage_reached='STARTUP_FINISHED', final_reason=self.startup_failure)
            return None
        completed = int(context['native_step']) - self.startup_start_step
        if completed < self.config.startup_observation_steps:
            audit.update(stage_reached='STARTUP_OBSERVATION', final_reason='OBSERVING_FIRST_TWO_REAL_STEPS')
            return None
        self.startup_attempted = True
        self.counts['startup_placement_attempts'] += 1
        direction, direction_source = self._startup_direction()
        failure = self.startup_failure
        if completed != self.config.startup_observation_steps or len(self.startup_history) != completed + 1:
            failure = failure or 'STARTUP_STEP_SEQUENCE_BROKEN'
        if direction is None:
            failure = failure or 'STARTUP_HORIZONTAL_DIRECTION_UNAVAILABLE'
        placement = dict(policy=STARTUP_POLICY, observed_steps=completed,
                         history=self.startup_history, direction_source=direction_source,
                         direction=None if direction is None else direction.tolist(),
                         recovery_phase=context.get('recovery_phase'),
                         attempt_native_step=int(context['native_step']))
        if failure is None:
            geometry = self._geometry()
            subject, failure = resolve_injection_subject(geometry)
        if failure is None:
            snapshot = self.preview.capture()
            bodies = list(subject.body_names) if subject.kind == 'payload' else []
            
            
            free = self.preview.rollout(action, payload_bodies=bodies, subject=subject.as_dict())
            self.preview.assert_main_unchanged(snapshot)
            audits = []
            candidate = next(self._startup_candidates(geometry, subject, direction, snapshot, audits), None)
            for row in audits:
                row.update(native_step=context['native_step'], action_id=audit['action_id'])
                self._append_jsonl('injection_candidate_audit.jsonl', row)
            self.preview.assert_main_unchanged(snapshot)
            if candidate is None:
                failure = 'NO_LEGAL_STARTUP_BOARD_POSE'
                placement['candidate_failures'] = audits
        if failure is not None:
            self.startup_status, self.startup_failure = 'FAILED', failure
            placement.update(status='FAILED', reason=failure)
            audit.update(stage_reached='STARTUP_FAILED', final_reason=failure)
            write_json(self.out/'startup_placement.json', placement)
            self.event('STARTUP_BOARD_PLACEMENT_FAILED', reason=failure)
            return None
        self._candidate_sequence += 1
        candidate['candidate_id'] = f'injection-candidate-{self._candidate_sequence:08d}'
        self.board.set_size(candidate['size_m'])
        self.board.pin(candidate['center'], _rotation_to_wxyz(candidate['rotation']))
        self.inserted, self.startup_status = True, 'INSERTED'
        self.active_board = candidate
        self.insertion_step = int(context['native_step'])
        self._crossing_payload_bodies = bodies
        self.actual_contacts, self.actual_substeps, self._last_actual_time = [], [], None
        self.pending = dict(contact_window=True, until_passage=True, snapshot=snapshot,
            candidate=candidate, subject=subject.as_dict(), payload_bodies=bodies,
            action_id=audit['action_id'], context=dict(context),
            insertion_time_s=float(context['sim_time_s']), first_contact_time_s=None,
            current_free=self._subject_rollout_dict(free, subject),
            current_action_program=context.get('recovery_phase') == 'PROGRAM')
        self.counts['insertions'] += 1
        self._append_jsonl('step_candidates.jsonl', candidate)
        placement.update(status='INSERTED', candidate=candidate)
        write_json(self.out/'startup_placement.json', placement)
        audit.update(stage_reached='SELECTED', final_reason=None, subject=subject.as_dict(),
                     candidate_id=candidate['candidate_id'])
        self.event('STARTUP_BOARD_INSERTED', candidate=candidate, direction_source=direction_source)
        return dict(inserted=True, candidate=candidate, subject=subject.as_dict())

    def _verify_startup_contact(self, context, outcome, actual_center):
        pending = self.pending
        elapsed = float(outcome['sim_time_s']) - pending['insertion_time_s']
        hits = [r for r in self.actual_contacts if r['force_n'] >= self.config.contact_force_threshold_n]
        if hits and pending['first_contact_time_s'] is None:
            pending['first_contact_time_s'] = min(r['sim_time_s'] for r in hits)
            self.first_contact_step = int(context['native_step'])
        valid, reason = self._contact_valid(SimpleNamespace(
            contacts=self.actual_contacts, substeps=self.actual_substeps, duration_s=elapsed),
            pending['candidate'], pending['subject'])
        free = pending.get('current_free') if pending.get('current_action_program') else None
        d_free = d_actual = ratio = None
        if free is not None and actual_center is not None:
            start = np.asarray(free['start_subject'], float)
            direction = np.asarray(pending['candidate']['direction'], float)
            d_free = float((np.asarray(free['end_subject']) - start) @ direction)
            d_actual = float((np.asarray(actual_center) - start) @ direction)
            ratio = d_actual/d_free if d_free > 1e-9 else None
        penetration = max((max(0., -r['distance_m']) for r in self.actual_contacts), default=0.)
        effective = bool(valid and ratio is not None and np.isfinite(ratio)
                         and d_free >= self.config.min_free_horizontal_displacement_m
                         and ratio <= self.config.max_forward_progress_ratio
                         and d_free-d_actual >= self.config.min_forward_progress_reduction_m
                         and penetration <= self.config.max_penetration_m)
        result = dict(schema='pyrua-startup-contact-observation-v1',
            native_step=context['native_step'], action_id=pending['action_id'],
            validation_mode='startup_placement_pending_actual', pending=not effective,
            insertion_time_s=pending['insertion_time_s'], elapsed_s=elapsed,
            max_contact_time_s=None, contact_within_deadline=None,
            first_contact_time_s=pending['first_contact_time_s'], intended_contact=bool(valid),
            contact_reason=reason, board_contact_samples=len(self.actual_contacts),
            actual_forward_m=d_actual, free_forward_m=d_free, actual_forward_progress_ratio=ratio,
            board_penetration_m=penetration, effective_block=effective,
            verification_reason=None, contact_evidence_path=str(self.out/'injection_contact_truth.jsonl'))
        pending['last_observation'] = result
        self._append_jsonl('step_contact_window.jsonl', result)
        write_json(self.out/'step_actual_verification.json', result)
        if effective or outcome.get('terminated'):
            return self._finish_startup_contact(None if effective else 'EPISODE_ENDED_WITHOUT_VERIFIED_BLOCK')
        return None

    def _finish_startup_contact(self, reason):
        pending = self.pending
        result = dict(pending.get('last_observation') or dict(
            schema='pyrua-startup-contact-observation-v1', effective_block=False,
            first_contact_time_s=pending.get('first_contact_time_s'),
            board_contact_samples=len(self.actual_contacts)))
        result.update(pending=False, verification_reason=reason)
        self.last_verification, self.pending = result, None
        write_json(self.out/'step_actual_verification.json', result)
        self.counts['actual_effective_blocks'] += int(result['effective_block'])
        self.event('BOARD_INSERTED' if result['effective_block'] else 'STEP_CONTACT_NOT_VERIFIED',
                   first_contact_time_s=result.get('first_contact_time_s'), reason=reason)
        return result
