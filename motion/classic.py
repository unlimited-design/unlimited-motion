"""Studio basic presets use the same binding and pose solvers as the Skill."""
from .cli.autobind import fit, runs
from .cli.rig import poses

__all__ = ["fit", "poses", "runs"]
