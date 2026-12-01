"""
Serial number matching shared by the Hamamatsu backends.
"""


def serials_match(requested, found):
    """Whether either serial number contains the other, so that a partial serial selects a device."""
    return requested in found or found in requested
