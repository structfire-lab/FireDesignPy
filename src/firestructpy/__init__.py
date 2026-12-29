"""FireStructPy linear elastic plane frame."""
from .model import Node, ElasticSection, FrameMember, Restraint, NodalLoad, Model
from .solve import solve, assemble, Result, MechanismError
__version__='0.1.0rc8'
