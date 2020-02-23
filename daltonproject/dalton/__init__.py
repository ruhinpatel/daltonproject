from .postprocess import DaltonPostProcess
from .program import DaltonProgram

compute = DaltonProgram.compute

__all__ = ('compute', 'DaltonPostProcess')
