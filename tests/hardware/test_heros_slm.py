"""
Unit tests for HerosSLM, run against a fake remote HERO that emulates the heros wire.
"""

import numpy as np
import pytest

from slmsuite.hardware.slms import heros as heros_module
from slmsuite.hardware.slms.heros import HerosSLM
from slmsuite.hardware.slms.simulated import SimulatedSLM

# Distinct values per axis, so a swapped axis or a defaulted value cannot pass.
RESOLUTION = (64, 48)
PITCH_UM = (8, 9.5)
WAV_UM = 0.78
WAV_DESIGN_UM = 1.064

# Class-level annotated attributes that fork main's SLM exposes through heros.
EXPOSED = (
    "name",
    "shape",
    "bitdepth",
    "pitch_um",
    "wav_um",
    "wav_design_um",
    "settle_time_s",
    "display",
)

# Everything HerosSLM may read from the remote. Anything else, such as grid, aperture, xp,
# source, phase or _get_source_*, fails the access-log assertions.
ALLOWED_READS = {
    "shape",
    "bitdepth",
    "pitch_um",
    "wav_um",
    "wav_design_um",
    "settle_time_s",
    "name",
    "_name",
}


def _wire(value):
    """Emulates the heros decoder: read-only ndarrays, tuples as lists."""
    if isinstance(value, np.ndarray):
        value = value.copy()
        value.flags.writeable = False
        return value
    if isinstance(value, tuple):
        return [_wire(v) for v in value]
    return value


class _FakeSLMHERO:
    """
    Stands in for a ``RemoteHERO`` of an SLM.

    Wraps a backing :class:`SimulatedSLM`, which a camera can observe. Only annotated
    attributes are exposed. Every attribute read and call is recorded in ``log``, and
    anything else raises ``AttributeError``, as on a real proxy.
    """

    def __init__(self, backing, name="device_slm_test"):
        self.backing = backing
        self._name = name
        self.log = []
        self.frames = []
        self.sent_types = []
        self.exposed = {key: getattr(backing, key) for key in EXPOSED}
        # opaque references, as heros sends for objects it cannot serialize
        self.opaque = {"xp": object(), "aperture": object()}

    def __getattr__(self, name):
        # only reached for names that are not defined on the class or instance
        if name.startswith("__") or name in (
            "backing",
            "log",
            "frames",
            "sent_types",
            "exposed",
            "opaque",
        ):
            raise AttributeError(name)
        self.log.append(("get", name))
        if name == "display":
            return _wire(self.backing.display)
        if name in self.exposed:
            return _wire(self.exposed[name])
        if name in self.opaque:
            return self.opaque[name]
        raise AttributeError(f"remote has no attribute '{name}'")

    def _set_phase_hw(self, display, slot_number=None):
        self.log.append(("call", "_set_phase_hw", {"slot_number": slot_number}))
        self.sent_types.append(type(display))
        self.frames.append((np.array(display), slot_number))
        self.backing.set_phase(np.array(display))

    def reads(self):
        """Names of the attributes read so far."""
        return [entry[1] for entry in self.log if entry[0] == "get"]

    def calls(self, name):
        """Keyword arguments of every call to ``name``."""
        return [entry[2] for entry in self.log if entry[:2] == ("call", name)]


@pytest.fixture
def backing():
    return SimulatedSLM(
        RESOLUTION,
        pitch_um=PITCH_UM,
        bitdepth=12,
        wav_um=WAV_UM,
        wav_design_um=WAV_DESIGN_UM,
        settle_time_s=0,
        gpu=False,
    )


@pytest.fixture
def fake(backing):
    return _FakeSLMHERO(backing)


@pytest.fixture
def slm(fake):
    return HerosSLM(fake, gpu=False)


class _NoSetPhaseHW(_FakeSLMHERO):
    """A remote whose BOSS config lacks the ``force_remote`` decorator."""

    @property
    def _set_phase_hw(self):
        raise AttributeError("_set_phase_hw")


def test_init_reads_geometry(fake, backing, subtests):
    slm = HerosSLM(fake, gpu=False)

    with subtests.test("from remote"):
        assert slm.shape == backing.shape
        assert slm.bitdepth == backing.bitdepth
        assert tuple(slm.pitch_um) == PITCH_UM
        assert slm.wav_um == WAV_UM
        assert slm.wav_design_um == WAV_DESIGN_UM
        assert slm.settle_time_s == 0
        assert slm.name == "device_slm_test"
        assert slm.remote is fake

    with subtests.test("overrides win"):
        other = HerosSLM(
            fake,
            name="mine",
            resolution=(32, 24),
            bitdepth=10,
            pitch_um=(4, 4),
            wav_um=1.0,
            wav_design_um=1.5,
            settle_time_s=0.25,
            gpu=False,
        )

        assert other.shape == (24, 32)
        assert other.bitdepth == 10
        assert tuple(other.pitch_um) == (4, 4)
        assert (other.wav_um, other.wav_design_um) == (1.0, 1.5)
        assert other.settle_time_s == 0.25
        assert other.name == "mine"


def test_init_does_not_read_heavy_state(fake):
    HerosSLM(fake, gpu=False)

    assert set(fake.reads()) <= ALLOWED_READS


def test_init_requires_set_phase_hw(backing):
    with pytest.raises(AttributeError, match=r"heros\.inspect\.force_remote"):
        HerosSLM(_NoSetPhaseHW(backing), gpu=False)


def test_init_missing_attribute(fake, subtests):
    del fake.exposed["shape"]

    with subtests.test("named in error"):
        with pytest.raises(AttributeError, match="shape"):
            HerosSLM(fake, gpu=False)

    with subtests.test("explicit resolution succeeds"):
        slm = HerosSLM(fake, resolution=RESOLUTION, gpu=False)

        assert slm.shape == (RESOLUTION[1], RESOLUTION[0])


def test_init_from_name(fake, monkeypatch, subtests):
    with subtests.test("no heros"):
        monkeypatch.setattr(heros_module, "RemoteHERO", None)

        with pytest.raises(ImportError, match="heros"):
            HerosSLM("device_slm_test", gpu=False)

    with subtests.test("with heros"):
        names = []

        def factory(name):
            names.append(name)
            return fake

        monkeypatch.setattr(heros_module, "RemoteHERO", factory)

        slm = HerosSLM("device_slm_test", gpu=False)

        assert names == ["device_slm_test"]
        assert slm.remote is fake


def test_set_phase_sends_local_display(slm, fake, backing):
    slm.source["phase"] = np.full(slm.shape, 0.7)
    phase = np.random.default_rng(0).random(slm.shape) * 2 * np.pi

    slm.set_phase(phase)

    (sent, _) = fake.frames[-1]
    assert fake.sent_types[-1] is np.ndarray
    assert sent.dtype == slm.dtype
    assert np.array_equal(sent, slm.display)
    assert np.array_equal(backing.display, slm.display)
    assert not np.array_equal(sent, slm._set_phase_sw(phase, phase_correct=False))


def test_set_phase_forwards_kwargs(slm, fake):
    slm.set_phase(np.zeros(slm.shape), slot_number=3)

    assert fake.calls("_set_phase_hw") == [{"slot_number": 3}]


def test_set_phase_never_reads_heavy_state(slm, fake):
    slm.set_phase(np.ones(slm.shape))

    assert set(fake.reads()) <= ALLOWED_READS


def test_init_scalar_pitch_override(fake):
    slm = HerosSLM(fake, pitch_um=12.5, gpu=False)

    assert np.allclose(slm.pitch_um, (12.5, 12.5))


def test_init_name_falls_back_to_remote_name(backing):
    class _NoHeroName(_FakeSLMHERO):
        @property
        def _name(self):
            raise AttributeError("_name")

        @_name.setter
        def _name(self, value):
            pass

    fake = _NoHeroName(backing)
    fake.exposed["name"] = "remote_name"

    slm = HerosSLM(fake, gpu=False)

    assert slm.name == "remote_name"


def test_init_rejects_non_callable_set_phase_hw(backing):
    class _NotCallable(_FakeSLMHERO):
        _set_phase_hw = "not a method"

    with pytest.raises(AttributeError, match=r"heros\.inspect\.force_remote"):
        HerosSLM(_NotCallable(backing), gpu=False)
