"""Get the call audio into the recording.

The recording input is usually an Aggregate Device: your microphone plus a
loopback device such as BlackHole. The loopback only carries the call if the
Mac's sound output feeds it, which means the output must be a Multi-Output
Device that includes the loopback and your speakers or headphones.

While recording, CallAudio switches the sound output to such a Multi-Output
Device, but only one that also plays through the speakers or headphones you are
using now. It switches back afterwards. It never sends your sound somewhere
else: if no suitable Multi-Output Device exists, it explains what to change.

It also watches for meeting apps that play to a speaker directly (their own
speaker setting), which skips the loopback even when the Mac's output is right.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import struct
from dataclasses import dataclass, field

# --- CoreAudio (via ctypes; no extra dependency) ------------------------------

SYSTEM_OBJECT = 1


class _Address(ctypes.Structure):
    _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]


def _fourcc(code: str) -> int:
    return struct.unpack(">I", code.encode("ascii"))[0]


_lib = None


def _coreaudio():
    global _lib
    if _lib is None:
        ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
        cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
        addr = ctypes.POINTER(_Address)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        ca.AudioObjectGetPropertyDataSize.argtypes = [ctypes.c_uint32, addr, ctypes.c_uint32, ctypes.c_void_p, u32p]
        ca.AudioObjectGetPropertyData.argtypes = [ctypes.c_uint32, addr, ctypes.c_uint32, ctypes.c_void_p, u32p, ctypes.c_void_p]
        ca.AudioObjectSetPropertyData.argtypes = [ctypes.c_uint32, addr, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        ca.AudioObjectHasProperty.argtypes = [ctypes.c_uint32, addr]
        ca.AudioObjectHasProperty.restype = ctypes.c_ubyte
        ca.AudioObjectIsPropertySettable.argtypes = [ctypes.c_uint32, addr, ctypes.POINTER(ctypes.c_ubyte)]
        for fn in (ca.AudioObjectGetPropertyDataSize, ca.AudioObjectGetPropertyData, ca.AudioObjectSetPropertyData,
                   ca.AudioObjectIsPropertySettable):
            fn.restype = ctypes.c_int32
        cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        cf.CFStringGetCString.restype = ctypes.c_bool
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        _lib = (ca, cf)
    return _lib


def _get(obj: int, selector: str, scope: str = "glob") -> bytes | None:
    ca, _ = _coreaudio()
    address = _Address(_fourcc(selector), _fourcc(scope), 0)
    size = ctypes.c_uint32()
    if ca.AudioObjectGetPropertyDataSize(obj, ctypes.byref(address), 0, None, ctypes.byref(size)):
        return None
    buf = ctypes.create_string_buffer(size.value)
    if ca.AudioObjectGetPropertyData(obj, ctypes.byref(address), 0, None, ctypes.byref(size), buf):
        return None
    return buf.raw[: size.value]


def _u32(obj: int, selector: str) -> int | None:
    raw = _get(obj, selector)
    return struct.unpack("I", raw[:4])[0] if raw and len(raw) >= 4 else None


def _ids(raw: bytes | None) -> list[int]:
    return list(struct.unpack(f"{len(raw) // 4}I", raw)) if raw else []


def _cfstring(raw: bytes | None) -> str | None:
    """Decode (and release) a CFString returned by a property read."""
    if not raw or len(raw) < ctypes.sizeof(ctypes.c_void_p):
        return None
    _, cf = _coreaudio()
    ref = struct.unpack("P", raw[: ctypes.sizeof(ctypes.c_void_p)])[0]
    if not ref:
        return None
    buf = ctypes.create_string_buffer(512)
    ok = cf.CFStringGetCString(ref, buf, len(buf), 0x08000100)  # UTF-8
    cf.CFRelease(ref)
    return buf.value.decode("utf-8") if ok else None


def _name(obj: int) -> str:
    return _cfstring(_get(obj, "lnam")) or f"device {obj}"


def _channels(obj: int, scope: str) -> int:
    # AudioBufferList: UInt32 count, then 16-byte AudioBuffers starting at offset 8.
    raw = _get(obj, "slay", scope)
    if not raw or len(raw) < 4:
        return 0
    count = struct.unpack("I", raw[:4])[0]
    return sum(struct.unpack("I", raw[8 + 16 * i : 12 + 16 * i])[0] for i in range(count) if 12 + 16 * i <= len(raw))


@dataclass
class Device:
    id: int
    name: str
    transport: str  # 'bltn' built-in, 'usb ', 'blue', 'virt' virtual, 'grup' aggregate/multi-output, ...
    inputs: int
    outputs: int
    parts: list[int] = field(default_factory=list)  # sub-devices, in channel order


def list_devices() -> dict[int, Device]:
    devices = {}
    for dev in _ids(_get(SYSTEM_OBJECT, "dev#")):
        tran = _u32(dev, "tran")
        devices[dev] = Device(
            id=dev,
            name=_name(dev),
            transport=struct.pack(">I", tran).decode("ascii", "replace") if tran else "?",
            inputs=_channels(dev, "inpt"),
            outputs=_channels(dev, "outp"),
            parts=_ids(_get(dev, "agrp")),
        )
    return devices


def default_output() -> int | None:
    return _u32(SYSTEM_OBJECT, "dOut")


def set_default_output(device_id: int) -> bool:
    ca, _ = _coreaudio()
    address = _Address(_fourcc("dOut"), _fourcc("glob"), 0)
    value = ctypes.c_uint32(device_id)
    return ca.AudioObjectSetPropertyData(SYSTEM_OBJECT, ctypes.byref(address), 0, None, 4, ctypes.byref(value)) == 0


@dataclass
class Player:
    """A process that is playing sound right now."""

    pid: int
    bundle_id: str
    outputs: list[int]  # devices it plays to (a Multi-Output Device shows as its parts)


def playing_processes() -> list[Player]:
    """Processes playing sound, and where (macOS 14 and later; empty on older systems)."""
    players = []
    for obj in _ids(_get(SYSTEM_OBJECT, "prs#")):
        if not _u32(obj, "piro"):  # not playing anything
            continue
        players.append(Player(
            pid=_u32(obj, "ppid") or 0,
            bundle_id=_cfstring(_get(obj, "pbid")) or "",
            outputs=_ids(_get(obj, "pdv#", "outp")),
        ))
    return players


def app_from_path(path: str) -> str | None:
    """'/Applications/Microsoft Teams.app/Contents/…/modulehost' -> 'Microsoft Teams'."""
    for part in path.split("/"):
        if part.endswith(".app") and len(part) > 4:
            return part[:-4]
    return None


def app_name(pid: int, bundle_id: str = "") -> str:
    """The app a process belongs to, as people know it (helpers count as their app)."""
    try:
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        buf = ctypes.create_string_buffer(4096)
        if libproc.proc_pidpath(ctypes.c_int(pid), buf, ctypes.c_uint32(len(buf))) > 0:
            name = app_from_path(buf.value.decode("utf-8", "replace"))
            if name:
                return name
    except Exception:
        pass
    return bundle_id or f"process {pid}"


def _volume_elements(device_id: int, outputs: int) -> list[int]:
    """Where a device's output volume can be set: the master (0), else each channel."""
    ca, _ = _coreaudio()

    def settable(element: int) -> bool:
        address = _Address(_fourcc("volm"), _fourcc("outp"), element)
        if not ca.AudioObjectHasProperty(device_id, ctypes.byref(address)):
            return False
        ok = ctypes.c_ubyte()
        return ca.AudioObjectIsPropertySettable(device_id, ctypes.byref(address), ctypes.byref(ok)) == 0 and bool(ok.value)

    if settable(0):
        return [0]
    return [e for e in range(1, outputs + 1) if settable(e)]


def get_volume(device_id: int, elements: list[int]) -> float | None:
    ca, _ = _coreaudio()
    levels = []
    for element in elements:
        address = _Address(_fourcc("volm"), _fourcc("outp"), element)
        size, value = ctypes.c_uint32(4), ctypes.c_float()
        if ca.AudioObjectGetPropertyData(device_id, ctypes.byref(address), 0, None, ctypes.byref(size), ctypes.byref(value)) == 0:
            levels.append(value.value)
    return max(levels) if levels else None


def set_volume(device_id: int, elements: list[int], level: float) -> bool:
    ca, _ = _coreaudio()
    value = ctypes.c_float(level)
    results = [
        ca.AudioObjectSetPropertyData(device_id, ctypes.byref(_Address(_fourcc("volm"), _fourcc("outp"), e)), 0, None, 4, ctypes.byref(value))
        for e in elements
    ]
    return bool(results) and all(r == 0 for r in results)


# --- deciding what to do (pure functions; unit-tested) ----------------------------


@dataclass
class Bypass:
    """An app playing straight to speakers/headphones, so the recording misses it."""

    app: str
    devices: list[str]  # where it plays instead
    target: str  # the output it should use

    @property
    def advice(self) -> str:
        return f"In {self.app}, set the speaker to {self.target!r} (or the system default)."

    @property
    def message(self) -> str:
        return f"{self.app} is playing to {' + '.join(self.devices)}, so the call isn't recorded. {self.advice}"


def bypassing_players(players: list[Player], loops: set[int], good_outputs: set[int],
                      devices: dict[int, Device]) -> list[tuple[Player, list[Device]]]:
    """Players whose sound reaches real speakers/headphones but not the loopback.

    Players that also feed the loopback are fine, and so are ones that only use
    virtual devices (e.g. Zoom's or Teams' own audio drivers).
    """
    found = []
    for p in players:
        if any(o in loops or o in good_outputs for o in p.outputs):
            continue
        real = [devices[o] for o in p.outputs if o in devices and devices[o].transport != "virt"]
        if real:
            found.append((p, real))
    return found


VOLUME_STEP = 1 / 16  # same step as the Mac's volume keys


def step_volume(level: float, steps: int) -> float:
    """Move `level` (0–1) by whole volume-key steps, snapping to the same grid as the keys."""
    return min(1.0, max(0.0, round(level * 16 + steps) / 16))


def listening_devices(output: Device | None, loops: set[int], devices: dict[int, Device]) -> list[Device]:
    """What you actually hear through: the speakers/headphones inside a Multi-Output Device,
    or the output itself. Never a virtual device such as BlackHole, so the recording level
    isn't touched."""
    if output is None:
        return []
    heard = speakers_of(output, loops, devices) if output.parts else [output]
    return [d for d in heard if d.id not in loops and d.transport != "virt"]



def loopback_ids(source: Device, devices: dict[int, Device]) -> set[int]:
    """Virtual devices (e.g. BlackHole) whose audio `source` records."""
    members = [devices[i] for i in source.parts if i in devices] if source.parts else [source]
    return {d.id for d in members if d.transport == "virt" and d.outputs > 0}


def loopback_channels(source: Device, devices: dict[int, Device]) -> list[int]:
    """Which of `source`'s input channels carry the loopback (call) audio."""
    loops = loopback_ids(source, devices)
    if not source.parts:
        return list(range(source.inputs)) if source.id in loops else []
    channels, start = [], 0
    for part in source.parts:
        n = devices[part].inputs if part in devices else 0
        if part in loops:
            channels.extend(range(start, start + n))
        start += n
    return channels


def speakers_of(output: Device, loops: set[int], devices: dict[int, Device]) -> list[Device]:
    """The real outputs (speakers, headphones) a Multi-Output Device plays through."""
    return [devices[p] for p in output.parts if p in devices and p not in loops and devices[p].outputs > 0]


def feeds_loopback(output: Device, loops: set[int]) -> bool:
    return output.id in loops or any(p in loops for p in output.parts)


@dataclass
class Plan:
    action: str  # "none": no loopback in the input; "ok": already routed; "switch"; "missing"
    target: Device | None = None
    message: str = ""


def plan(source: Device, devices: dict[int, Device], current_output: int | None) -> Plan:
    loops = loopback_ids(source, devices)
    if not loops:
        return Plan("none")
    loop_names = " / ".join(devices[i].name for i in sorted(loops))
    current = devices.get(current_output)
    if current and feeds_loopback(current, loops):
        return Plan("ok")
    multi = [d for d in devices.values() if feeds_loopback(d, loops) and speakers_of(d, loops, devices)]
    if current:
        for d in multi:
            if current.id in d.parts:
                return Plan("switch", target=d)
    if multi:
        d = multi[0]
        plays = " + ".join(s.name for s in speakers_of(d, loops, devices))
        where = f"Your sound is playing through {current.name}, but " if current else ""
        return Plan("missing", message=(
            f"{where}{d.name!r} plays through {plays}. To record the call, switch your sound "
            f"output to {plays}, or add {current.name if current else 'your output'} to {d.name!r} in Audio MIDI Setup."))
    return Plan("missing", message=(
        f"No Multi-Output Device sends sound to {loop_names}. To record the call, create one in "
        f"Audio MIDI Setup with your speakers or headphones plus {loop_names} (see the README)."))


# --- the session object used while recording ----------------------------------


class CallAudio:
    """Route the Mac's sound output into the loopback for the length of a recording.

    Never raises: if CoreAudio misbehaves, recording goes on without routing.
    """

    def __init__(self, input_name: str):
        self.input_name = input_name
        self.channels: list[int] = []  # input channels that carry the call
        self.message = ""
        self._good_outputs: set[int] = set()
        self._baseline: int | None = None  # the output once recording started
        self._restore_to: int | None = None
        self._switched_to: int | None = None
        self._names: dict[int, str] = {}
        self._loops: set[int] = set()

    def start(self) -> str:
        """Route the sound if needed. Returns a line to show the user ('' if nothing to say)."""
        try:
            return self._start()
        except Exception:
            return ""

    def _start(self) -> str:
        devices = list_devices()
        current = default_output()
        self._names = {i: d.name for i, d in devices.items()}
        source = next((d for d in devices.values() if d.name == self.input_name and d.inputs), None)
        if source is None:
            return ""
        loops = self._loops = loopback_ids(source, devices)
        self.channels = loopback_channels(source, devices)
        self._good_outputs = {d.id for d in devices.values() if feeds_loopback(d, loops)}
        p = plan(source, devices, current)
        if p.action == "switch" and set_default_output(p.target.id):
            self._restore_to, self._switched_to = current, p.target.id
            self.message = f"🔈 Sound output set to {p.target.name!r} so the call is recorded (switched back when you stop)."
        elif p.action == "missing":
            self.message = f"⚠️  The other people on the call won't be recorded. {p.message}"
        self._baseline = default_output()
        return self.message

    def problem(self) -> str:
        """A warning if the sound output has moved off the loopback since recording started."""
        if not self._good_outputs:
            return ""
        try:
            current = default_output()
        except Exception:
            return ""
        if current is None or current in self._good_outputs or current == self._baseline:
            return ""  # fine, or unchanged since the start (already explained then)
        return f"sound output changed to {self._names.get(current, 'another device')}: call not recorded"

    def bypasses(self) -> dict[str, Bypass]:
        """Apps playing the call straight to a speaker (skipping the recording), by app name.

        Only checked while the Mac's sound output is routed into the recording;
        otherwise problem() or the start message already explains what's wrong.
        """
        if not self._loops:
            return {}
        try:
            current = default_output()
            if current not in self._good_outputs:
                return {}
            devices = list_devices()
            target = devices[current].name if current in devices else "the Multi-Output Device"
            found: dict[str, Bypass] = {}
            for player, real in bypassing_players(playing_processes(), self._loops, self._good_outputs, devices):
                app = app_name(player.pid, player.bundle_id)
                found.setdefault(app, Bypass(app, [d.name for d in real], target))
            return found
        except Exception:
            return {}

    # --- volume: a Multi-Output Device has none, so the volume keys stop working ---

    def _volume_targets(self) -> list[tuple[int, list[int]]]:
        devices = list_devices()
        targets = []
        for d in listening_devices(devices.get(default_output()), self._loops, devices):
            elements = _volume_elements(d.id, d.outputs)
            if elements:
                targets.append((d.id, elements))
        return targets

    def volume(self) -> float | None:
        """The volume you hear at (0–1), or None if it can't be read."""
        try:
            levels = [v for i, e in self._volume_targets() if (v := get_volume(i, e)) is not None]
        except Exception:
            return None
        return max(levels) if levels else None

    def change_volume(self, steps: int) -> float | None:
        """Turn the speakers/headphones up or down by volume-key steps. Returns the new level."""
        try:
            targets = self._volume_targets()
            levels = [v for i, e in targets if (v := get_volume(i, e)) is not None]
            if not levels:
                return None
            level = step_volume(max(levels), steps)
            for device_id, elements in targets:
                set_volume(device_id, elements, level)
            return level
        except Exception:
            return None

    def restore(self) -> None:
        """Switch back, unless the user has picked another output in the meantime."""
        try:
            if self._switched_to is not None and default_output() == self._switched_to and self._restore_to is not None:
                set_default_output(self._restore_to)
        except Exception:
            pass
        self._switched_to = None
