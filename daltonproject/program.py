import abc


class Program(abc.ABC):

    @abc.abstractmethod
    def run_scf(self, *args, **kwargs):
        pass

    @abc.abstractmethod
    def get_energy(self, *args, **kwargs):
        pass

