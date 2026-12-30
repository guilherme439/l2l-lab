from typing import Callable

from l2l_lab.solvers.solver import Solver

SolverFactory = Callable[[], Solver]

SOLVER_REGISTRY: dict[str, SolverFactory] = {}


def create_solver(env_name: str) -> Solver:
    if not SOLVER_REGISTRY:
        _register_builtin_solvers()

    if env_name not in SOLVER_REGISTRY:
        available = ", ".join(SOLVER_REGISTRY.keys())
        raise ValueError(f"No solver for environment: {env_name}. Available: {available}")

    return SOLVER_REGISTRY[env_name]()


def register_solver(env_name: str, factory: SolverFactory) -> None:
    SOLVER_REGISTRY[env_name] = factory


def _register_builtin_solvers() -> None:
    from l2l_lab.solvers.connect_four import ConnectFourSolver

    SOLVER_REGISTRY["connect_four"] = ConnectFourSolver
