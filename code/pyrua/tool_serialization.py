
from functools import wraps
from threading import RLock

TOOL_LOCK = RLock()


def install():
    from robots.libero.toolkit import LiberoToolkit
    from rpent.planner import api_loop
    original = LiberoToolkit.execute_tool
    if getattr(original, '_pyrua_shared_tool_serialization', False):
        return

    @wraps(original)
    def execute_tool(toolkit, name, input_dict):
        with TOOL_LOCK:
            return original(toolkit, name, input_dict)

    read = api_loop.read_image

    @wraps(read)
    def read_image(path):
        try:
            return read(path)
        except FileNotFoundError:
            return dict(status='IMAGE_NOT_AVAILABLE', requested_path=path,
                        instruction='Read a path returned by view_driver_state or the latest action result. The requested file is not present.')

    execute_tool._pyrua_shared_tool_serialization = True
    LiberoToolkit.execute_tool = execute_tool
    api_loop.read_image = read_image


def agent_command(command, arm):
    
    if arm not in ('control', 'guardian'):
        raise ValueError('unknown experiment arm')
    command = list(command)
    if '-m' in command:
        index = command.index('-m') + 1
        if index < len(command) and command[index] == 'guardian_collision_rpent':
            command[index] = 'bridge_agent' if arm == 'guardian' else 'control_agent'
    return command
