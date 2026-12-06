from __future__ import annotations

import time


class PilotTelemetry:
    def __init__(self, clock=None, wall_clock=None):
        self._clock = clock or time.monotonic
        self._wall_clock = wall_clock or time.time
        self.initialization_started_monotonic_s = self._clock()
        self.initialization_started_unix_s = self._wall_clock()
        self.initialization_elapsed_s = None
        self.events = {}
        self.media_save_elapsed_s = {}
        self.media_capture_elapsed_s = 0.0
        self.online_media_capture_elapsed_s = 0.0
        self._media_starts = {}
        self.online_completed = False
        self.interruption_reason = None

    def initialized(self, robot):
        self.initialization_elapsed_s = max(
            0.0, self._clock() - self.initialization_started_monotonic_s)
        self.events['initialized'] = self._event(robot)

    def _event(self, robot):
        now = self._clock()
        start = self.events.get('online_start')
        steps = int(robot.sim_steps) if robot is not None else None
        return dict(monotonic_s=now, unix_s=self._wall_clock(), sim_steps=steps,
                    elapsed_s=(max(0.0, now - start['monotonic_s'])
                               if start else None),
                    physical_steps=(steps - start['sim_steps']
                                    if start and steps is not None else None),
                    native_task_success=(bool(getattr(robot, 'task_success', False))
                                         if robot is not None else None),
                    native_terminated=(bool(getattr(robot, 'terminated', False))
                                       if robot is not None else None))

    def start(self, robot):
        if 'online_start' in self.events:
            return
        event = self._event(robot)
        event.update(elapsed_s=0.0, physical_steps=0)
        self.events['online_start'] = event
        self._latch(event)

    def _latch(self, event):
        if 'online_start' not in self.events:
            return
        if event['native_task_success']:
            self.events.setdefault('first_native_success', dict(event))
        if event['native_terminated']:
            self.events.setdefault('first_native_termination', dict(event))

    def observe_native_state(self, robot):
        if 'online_start' in self.events and 'online_end' not in self.events:
            self._latch(self._event(robot))

    def mark(self, name, robot):
        event = self._event(robot)
        self.events.setdefault(name, event)

    def finish_online(self, robot, completed=True, interruption_reason=None):
        if 'online_start' in self.events:
            self.mark('online_end', robot)
            self.online_completed = bool(completed)
        if interruption_reason:
            self.interruption_reason = str(interruption_reason)[:400]

    def media_started(self, name):
        self._media_starts[name] = self._clock()

    def media_finished(self, name):
        start = self._media_starts.pop(name, None)
        if start is not None:
            self.media_save_elapsed_s[name] = (
                self.media_save_elapsed_s.get(name, 0.0) + max(0.0, self._clock() - start))

    def capture_started(self):
        return (self._clock(), 'online_start' in self.events and
                'online_end' not in self.events)

    def capture_finished(self, started):
        start, online_scope = started
        elapsed = max(0.0, self._clock() - start)
        self.media_capture_elapsed_s += elapsed
        if online_scope:
            self.online_media_capture_elapsed_s += elapsed

    def snapshot(self):
        start = self.events.get('online_start')
        end = self.events.get('online_end')
        endpoint = next((name for name in ('first_native_success',
                                           'first_native_termination', 'online_end')
                         if name in self.events), None)
        task_end = self.events.get(endpoint) if endpoint else None
        missing = [name for name in ('initialized', 'online_start', 'program_end',
                                    'coordinator_settle_start',
                                    'coordinator_settle_end', 'online_end')
                   if name not in self.events]
        settle_start = self.events.get('coordinator_settle_start')
        settle_end = self.events.get('coordinator_settle_end')
        initialized = self.events.get('initialized')
        return dict(
            schema_version=1,
            clock='monotonic; unix_s is wall-clock correlation only',
            task_endpoint=endpoint,
            task_elapsed_s=(task_end['elapsed_s'] if task_end and start else None),
            task_physical_steps=(task_end['physical_steps'] if task_end and start else None),
            online_elapsed_s=(end['elapsed_s'] if end and start else None),
            online_physical_steps=(end['physical_steps'] if end and start else None),
            initialization_started_monotonic_s=self.initialization_started_monotonic_s,
            initialization_started_unix_s=self.initialization_started_unix_s,
            initialization_elapsed_s=(max(0.0, start['monotonic_s'] -
                                            self.initialization_started_monotonic_s)
                                      if start else None),
            robot_initialization_elapsed_s=self.initialization_elapsed_s,
            client_setup_elapsed_s=(max(0.0, start['monotonic_s'] - initialized['monotonic_s'])
                                    if start and initialized else None),
            initialization_physical_steps=(start['sim_steps'] if start else None),
            coordinator_settle_elapsed_s=(max(0.0, settle_end['monotonic_s'] -
                                               settle_start['monotonic_s'])
                                          if settle_start and settle_end else None),
            coordinator_settle_physical_steps=(settle_end['sim_steps'] -
                                               settle_start['sim_steps']
                                               if settle_start and settle_end else None),
            online_completed=self.online_completed,
            interruption_reason=self.interruption_reason,
            missing_events=missing,
            media_save_elapsed_s=dict(self.media_save_elapsed_s),
            media_capture_elapsed_s=self.media_capture_elapsed_s,
            online_media_capture_elapsed_s=self.online_media_capture_elapsed_s,
            media_capture_scope='includes pre-hello frame; online subset separately recorded',
            online_media_capture_scope='included in online_elapsed_s; do not subtract from task_elapsed_s',
            events={name: dict(event) for name, event in self.events.items()},
        )
