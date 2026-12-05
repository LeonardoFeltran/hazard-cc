from dataclasses import dataclass
from typing import Callable

from . import copulas, losses


@dataclass(frozen=True)
class Method:
    name: str
    label: str
    kind: str
    make_loss: Callable
    events_only: bool = False
    censor_head: bool = False
    select_on: str = 'loss'
    copula_family: str = None


METHODS = {m.name: m for m in (
    Method('mse', 'MSE', 'regression', lambda: losses.MSELoss(), events_only=True),
    Method('survloss', 'SurvLoss', 'regression', lambda: losses.SurvLoss()),
    Method('hazard', 'Hazard', 'hazard', lambda: losses.HazardLoss(), select_on='nll'),
    Method('hazard_cc', 'Hazard-CC', 'hazard', lambda: losses.HazardCCLoss(), censor_head=True, select_on='nll'),
    Method('clayton', 'Clayton', 'copula', lambda: copulas.WeibullCopulaLoss('clayton'), select_on='nll',
           copula_family='clayton'),
    Method('frank', 'Frank', 'copula', lambda: copulas.WeibullCopulaLoss('frank'), select_on='nll',
           copula_family='frank'),
    Method('dcsurvival', 'DCSurvival', 'copula', lambda: copulas.WeibullCopulaLoss('neural'), select_on='nll',
           copula_family='neural'),
)}
