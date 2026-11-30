"""Serialized component state is distinct from conditional instance activation."""


def physical_collider(obj):
    """Retain disabled components as evidence, never force them into solid geometry."""
    collider = obj.get('collider') or {}
    return (obj['layer'] in ('collision', 'terrain')
            and collider.get('enabled') is not False
            and not collider.get('is_trigger', False))
