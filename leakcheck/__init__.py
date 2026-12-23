"""leakcheck: measure how much a private training run really leaks, and compare it with the claim."""
__all__ = ["Auditor", "Canary", "canary_loss", "epsilon_lower_bound"]


def __getattr__(name):          # PyTorch loads only when the audit is used
    if name in __all__:
        from . import audit
        return getattr(audit, name)
    raise AttributeError(name)
