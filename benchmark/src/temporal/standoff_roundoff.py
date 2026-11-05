"""Propagate recorded range and scalar-conversion error through standoff subtraction."""


def bound(radius, reported_range, standoff):
    """Use the triangle inequality while retaining the separate range-consistency gate."""
    import torch
    if not bool(torch.isfinite(radius).all() and torch.isfinite(reported_range).all()):
        raise ValueError('Standoff operands must be finite')
    scalar = radius.new_tensor(standoff)
    rounded = scalar.float().double()
    if not bool(torch.isfinite(scalar) and torch.isfinite(rounded)) or not torch.equal(reported_range, reported_range.float().double()):
        raise ValueError('Standoff propagation requires the recorded single-precision runtime operands')
    # Absolute value is nonexpansive; each upstream error contributes once.
    range_error = (radius-reported_range).abs()
    scalar_error = (scalar-rounded).abs()
    unit_roundoff = torch.finfo(torch.float32).eps / 2
    subtraction_error = unit_roundoff*(reported_range-rounded).abs()+torch.finfo(torch.float32).tiny
    # Outward rounding covers the double-precision audit arithmetic itself.
    audit_error = torch.finfo(torch.float64).eps*(radius.abs()+reported_range.abs()+scalar.abs()+rounded.abs())
    return range_error+scalar_error+subtraction_error+audit_error
