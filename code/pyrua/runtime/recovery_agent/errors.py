class AgentPhysicalStop(RuntimeError):
    pass



class RecoveryFailed(RuntimeError):
    pass


class RecoveryBudgetExceeded(RecoveryFailed):
    pass


class ControlTransferred(BaseException):
    pass
