"""Online search settings. See BASELINES.md for source pages and adaptations."""

from ..schedule import SUPPLY_STATIONS


def settings(name, points, population=None):
    """Population means total chromosomes (ants for AACO), including all islands."""
    if name == "lemo-dist":
        fields = sum(p.id == min((p.id, *p.related)) for p in points)
        k = min(fields, len(SUPPLY_STATIONS))
        size = population or 100 * k
        return dict(
            population=size,
            clusters=k,
            per_cluster=max(2, size // k),
            crossover=0.8,
            tournament=2,
            stagnation=50,
            neighborhoods=7,
        )
    if name == "pga-vns":
        size = population or 400
        return dict(
            population=size,
            islands=min(4, size // 2),
            crossover=0.8,
            mutation=0.25,
            ga_rounds=50,
            vns_rounds=150,
            neighborhoods=6,
        )
    if name == "seaa":
        return dict(
            population=population or 30,
            load_mean=1.0,
            load_sigma=0.167,
            selection="adaptive",
            angle_epsilon=1e-8,
        )
    if name == "aaco-nc":
        return dict(
            population=population or 192,
            frequency=10,
            primary=4,
            cluster_size=24,
            sectors=16,
            temperature=0.1,
            cooling=1.0,
            rho_min=0.001,
            rho_max=0.1,
            deposit=3.0,
            alpha=1.0,
            beta=1.0,
            initial_trail=1.0,
        )
    if name == "aedga":
        size = population or 10
        return dict(
            population=size,
            top_fraction=0.6,
            fraction_step=0.1,
            sigma=0.2,
            smoothing=1 / size,
            mutation=0.4,
            tournament=2,
        )
    raise ValueError(f"Unknown baseline: {name}")
