"""Restore the V2 cap inspection with counting supported by CaP's runtime."""

from geoevo.m3_lock_policy_v2 import source_for as v2_source


def source_for(variant: str, **options: float) -> str:
    source = v2_source(variant, **options)
    old_count = "if int(cap.sum()) < 12:"
    if source.count(old_count) != 1:
        raise ValueError("Expected the frozen V2 cap-pixel counter")
    return source.replace(old_count, "if len(x[cap]) < 12:")
