import abc


class AbstractProgram(abc.ABC):

    @abc.abstractmethod
    def compute(self, *args):
        pass
