
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')


def worker_call(facade, method, **kwargs):
    
    worker = facade._env.env.workers[facade._env_idx]
    worker.parent_remote.send(['env_call', dict(target='robosuite', method=method,
                                               args=[], kwargs=kwargs)])
    return worker.parent_remote.recv()


def install():
    from robots.libero.env_server import LiberoEnvFacade

    native_register = LiberoEnvFacade._register_rpc

    def register(self):
        native_register(self)
        self._rpc.update(
            {
                'env.avoidance_state': self.avoidance_state,
                'env.avoidance_capture': self.avoidance_capture,
                'env.avoidance_phase': self.avoidance_phase,
            }
        )

    def state(self):
        packet = worker_call(self, '_avoidance_packet')
        packet['native_step'] = int(self._env.elapsed_steps[self._env_idx])
        packet['horizon'] = int(self._meta['max_episode_steps'])
        return packet

    def capture(self):
        return worker_call(self, '_avoidance_capture')

    def phase(self, phase):
        if phase not in ('PROGRAM', 'RETREAT', 'DETOUR'):
            raise ValueError('unknown avoidance phase')
        return worker_call(self, '_avoidance_phase', phase=phase)

    LiberoEnvFacade.avoidance_state = state
    LiberoEnvFacade.avoidance_capture = capture
    LiberoEnvFacade.avoidance_phase = phase
    LiberoEnvFacade._register_rpc = register


def main():
    install()
    from robots.libero.env_server import main as native_main
    native_main()


if __name__ == '__main__':
    main()
