def install_terminal_guard(robot):
    native = robot._step_env

    def step(*args, **kwargs):
        if bool(getattr(robot, 'terminated', False)):
            return None
        return native(*args, **kwargs)

    robot._step_env = step
