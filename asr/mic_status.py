"""Read the macOS default input's main mute switch without changing the device."""

import ctypes
import sys


def default_input_muted() -> bool | None:
    """Unsupported properties and unavailable devices are unknown, never muted."""
    if sys.platform != "darwin":
        return None
    try:
        core = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        read = core.AudioObjectGetPropertyData
    except (OSError, AttributeError):
        return None

    uint = ctypes.c_uint32
    # AudioObjectPropertyAddress consists of selector, scope and main element.
    address = uint * 3
    read.argtypes = [uint, ctypes.POINTER(uint), uint, ctypes.c_void_p,
                     ctypes.POINTER(uint), ctypes.c_void_p]
    read.restype = ctypes.c_int32

    def property_value(obj: int, selector: bytes, scope: bytes) -> int | None:
        addr = address(int.from_bytes(selector, "big"), int.from_bytes(scope, "big"), 0)
        value = uint()
        size = uint(ctypes.sizeof(value))
        status = read(obj, addr, 0, None, ctypes.byref(size), ctypes.byref(value))
        return value.value if status == 0 and size.value == ctypes.sizeof(value) else None

    device = property_value(1, b"dIn ", b"glob")
    if not device:
        return None
    muted = property_value(device, b"mute", b"inpt")
    return bool(muted) if muted is not None else None
