def build_csstrack(*args, **kwargs):
    """Load the original CSSTrack model only when that baseline is requested."""
    from .csstrack.csstrack import build_csstrack as build
    return build(*args, **kwargs)
