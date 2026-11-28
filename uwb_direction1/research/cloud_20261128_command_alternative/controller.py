"""Single-event interface between the recognizer and its command consumer."""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from alternative import propose, resolve


@dataclass(frozen=True)
class CommandDecision:
    """The consumer acts only on a nonempty issue_id and asks only for confirm_id."""
    issue_id: Optional[int] = None
    confirm_id: Optional[int] = None

    def after_confirmation(self, yes: bool) -> Optional[int]:
        if self.confirm_id is None:
            raise ValueError("This decision has no pending confirmation.")
        return self.confirm_id if yes is True else None


def on_recognition(native_id, distances, classes, threshold):
    """Apply before command dispatch. Rejection and idle have no active output."""
    if native_id in (-1, 11):
        return CommandDecision()
    proposal = int(propose([native_id], np.asarray(distances)[None, :], classes, threshold)[0])
    if proposal >= 0:
        return CommandDecision(confirm_id=proposal)
    return CommandDecision(issue_id=resolve(native_id, proposal, False))
