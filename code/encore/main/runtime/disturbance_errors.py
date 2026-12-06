class InvalidDisturbance(RuntimeError):
    def __init__(self, summary):
        self.summary = summary
        super().__init__(summary['error'])
