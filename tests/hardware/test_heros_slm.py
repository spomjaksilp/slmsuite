"""
Unit tests for HerosSLM, run against a fake remote HERO that emulates the heros wire.
"""

import types

import matplotlib.pyplot as plt
import numpy as np
import pytest

from slmsuite.hardware.cameras.simulated import SimulatedCamera
from slmsuite.hardware.cameraslms import FourierSLM
from slmsuite.hardware.slms import heros as heros_module
from slmsuite.hardware.slms.heros import HerosSLM
from slmsuite.hardware.slms.simulated import SimulatedSLM
from slmsuite.holography.algorithms import CompressedSpotHologram
from slmsuite.holography.toolbox.phase import zernike_sum

# Distinct values per axis, so a swapped axis or a defaulted value cannot pass.
RESOLUTION = (64, 48)
PITCH_UM = (8, 9.5)
WAV_UM = 0.78
WAV_DESIGN_UM = 1.064

# Class-level annotated attributes that an annotated SLM exposes through heros. The fake
# serves ``display`` separately, from the backing SLM.
EXPOSED = (
    "name",
    "shape",
    "bitdepth",
    "pitch_um",
    "wav_um",
    "wav_design_um",
    "settle_time_s",
)

# Everything HerosSLM may read from the remote. Anything else, such as grid, aperture, xp,
# source, phase or _get_source_*, fails the access-log assertions.
ALLOWED_READS = set(EXPOSED) | {"_name"}

BUFFER_SLOTS = (0, 1)


def _wire(value):
    """Emulates the heros decoder: read-only ndarrays, tuples as lists."""
    if isinstance(value, np.ndarray):
        value = value.copy()
        value.flags.writeable = False
        return value
    if isinstance(value, tuple):
        return [_wire(v) for v in value]
    return value


def _random_phase(shape, seed=0):
    return np.random.default_rng(seed).random(shape) * 2 * np.pi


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
def hama_backing():
    return SimulatedSLM(
        RESOLUTION,
        pitch_um=PITCH_UM,
        bitdepth=8,
        wav_um=WAV_UM,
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
    phase = _random_phase(slm.shape)

    slm.set_phase(phase)

    sent, _ = fake.frames[-1]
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


class _FakeHamamatsuHERO(_FakeSLMHERO):
    """
    A fake remote Hamamatsu: a ``_FakeSLMHERO`` with a frame memory.

    Slots 0 and 1 are the buffer slots that ``_set_phase_hw`` rotates through. ``preload``
    refuses buffer slots and the displayed slot, as the real driver does.
    """

    temperature = (np.float64(31.5), np.float64(29.0))
    led_status = np.uint16(1)
    io_status = np.uint16(5)

    def __init__(self, backing, name="device_slm_test"):
        super().__init__(backing, name=name)
        self.memory = {slot: np.zeros(backing.shape, backing.dtype) for slot in range(8)}
        self.displayed = 0
        self.next_buffer = 0

    def __getattr__(self, name):
        if name in ("memory", "displayed", "next_buffer"):
            raise AttributeError(name)
        return super().__getattr__(name)

    def _set_phase_hw(self, display, slot_number=None):
        super()._set_phase_hw(display, slot_number=slot_number)
        if slot_number is None:
            slot_number = BUFFER_SLOTS[self.next_buffer]
            self.next_buffer = 1 - self.next_buffer
        self.memory[slot_number] = np.array(display)
        self.displayed = slot_number

    def _check_slot(self, slot_number):
        if slot_number not in self.memory:
            raise ValueError(f"Invalid slot {slot_number}: outside the frame memory.")

    def preload(self, frame, slot_number):
        self.log.append(("call", "preload", {"slot_number": slot_number}))
        self._check_slot(slot_number)
        if slot_number in BUFFER_SLOTS:
            raise ValueError(f"Invalid slot {slot_number}: it is a buffer slot.")
        if slot_number == self.displayed:
            raise ValueError(f"Invalid slot {slot_number}: it is the displayed slot.")
        self.memory[slot_number] = np.array(frame)

    def set_slot_number(self, slot_number=0):
        self.log.append(("call", "set_slot_number", {"slot_number": slot_number}))
        self._check_slot(slot_number)
        self.displayed = slot_number
        self.backing.set_phase(self.memory[slot_number])

    def get_display(self):
        self.log.append(("call", "get_display", {}))
        return _wire(self.memory[self.displayed])

    def get_temperature(self):
        return list(self.temperature)

    def get_led_status(self):
        return self.led_status

    def get_io_status(self):
        return self.io_status


@pytest.fixture
def hama(hama_backing):
    return _FakeHamamatsuHERO(hama_backing)


@pytest.fixture
def hslm(hama):
    slm = HerosSLM(hama, gpu=False)
    slm.source["phase"] = np.full(slm.shape, 0.7)
    return slm


def test_preload_matches_set_phase_frame(hslm, hama):
    phase = _random_phase(hslm.shape)

    hslm.preload(phase, 2)
    preloaded = hama.memory[2].copy()
    hslm.set_phase(phase, slot_number=3)

    assert np.array_equal(preloaded, hama.memory[3])


def test_preload_leaves_local_state_unchanged(hslm):
    hslm.set_phase(_random_phase(hslm.shape, seed=1))
    (phase, display) = (hslm.phase, hslm.display)
    (phase_copy, display_copy) = (phase.copy(), display.copy())

    hslm.preload(_random_phase(hslm.shape), 2)

    assert hslm.phase is phase
    assert hslm.display is display
    assert np.array_equal(phase, phase_copy)
    assert np.array_equal(display, display_copy)


def test_preload_integer_passthrough(hslm, hama):
    frame = np.arange(hslm.shape[0] * hslm.shape[1], dtype=np.uint32).reshape(hslm.shape)
    frame = (frame % hslm.bitresolution).astype(hslm.dtype)

    hslm.preload(frame, 2)

    assert hama.memory[2].dtype == hslm.dtype
    assert np.array_equal(hama.memory[2], frame)


def test_preload_rejected_slot(hslm, hama):
    hslm.set_phase(_random_phase(hslm.shape, seed=1))
    (phase_copy, display_copy) = (hslm.phase.copy(), hslm.display.copy())
    written = hama.memory[0].copy()

    with pytest.raises(ValueError, match="buffer slot"):
        hslm.preload(_random_phase(hslm.shape), 0)

    assert np.array_equal(hslm.phase, phase_copy)
    assert np.array_equal(hslm.display, display_copy)
    assert np.array_equal(hama.memory[0], written)


def test_preload_restores_state_on_local_error(hslm, hama):
    hslm.set_phase(_random_phase(hslm.shape, seed=1))
    (phase, display) = (hslm.phase, hslm.display)
    (phase_copy, display_copy) = (phase.copy(), display.copy())

    with pytest.raises(TypeError):
        hslm.preload(np.zeros(hslm.shape, dtype=np.int64), 2)

    assert hslm.phase is phase
    assert hslm.display is display
    assert np.array_equal(phase, phase_copy)
    assert np.array_equal(display, display_copy)
    assert hama.calls("preload") == []


def test_set_slot_number_updates_local_state(hslm, hama, hama_backing):
    hslm.preload(_random_phase(hslm.shape), 2)
    expected = hama.memory[2].copy()

    hslm.set_slot_number(2)

    table = hslm._gray2phase(np.arange(hslm.bitresolution))
    assert np.array_equal(hslm.display, expected)
    assert np.array_equal(hslm.display, hama_backing.display)
    assert np.array_equal(hslm.phase, table[expected])
    assert hslm.display.flags.writeable
    assert hslm.display.dtype == hslm.dtype
    assert not np.shares_memory(hslm.display, hama_backing.display)


def test_set_slot_number_reads_only_display(hslm, hama):
    hama.log.clear()

    hslm.set_slot_number(1)

    assert hama.calls("set_slot_number") == [{"slot_number": 1}]
    assert hama.calls("get_display") == []
    assert set(hama.reads()) <= ALLOWED_READS | {"display"}


def test_set_slot_number_without_remote_display(hama_backing):
    class _NoDisplay(_FakeHamamatsuHERO):
        def __getattr__(self, name):
            if name == "display":
                raise AttributeError(name)
            return super().__getattr__(name)

    remote = _NoDisplay(hama_backing)
    hslm = HerosSLM(remote, gpu=False)

    with pytest.raises(NotImplementedError, match=r"slot was switched.*display"):
        hslm.set_slot_number(1)

    assert remote.displayed == 1


def test_set_slot_number_renders_viewer(hslm):
    frames = []
    hslm.viewer = types.SimpleNamespace(render=frames.append)

    hslm.set_slot_number(1)

    assert len(frames) == 1


def test_getters(hslm, hama, subtests):
    hslm.set_phase(_random_phase(hslm.shape))

    with subtests.test("get_display"):
        display = hslm.get_display()

        assert isinstance(display, np.ndarray)
        assert display.flags.writeable
        assert np.array_equal(display, hslm.display)

    with subtests.test("get_temperature"):
        temperature = hslm.get_temperature()

        assert isinstance(temperature, tuple)
        assert temperature == (31.5, 29.0)
        assert all(isinstance(t, float) for t in temperature)

    with subtests.test("status"):
        assert hslm.get_led_status() == 1
        assert type(hslm.get_led_status()) is int
        assert hslm.get_io_status() == 5
        assert type(hslm.get_io_status()) is int


@pytest.mark.parametrize("method", ["preload", "set_slot_number"])
def test_out_of_range_slot(hslm, method):
    args = (np.zeros(hslm.shape, dtype=hslm.dtype), 99) if method == "preload" else (99,)

    with pytest.raises(ValueError, match="frame memory"):
        getattr(hslm, method)(*args)


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("preload", (np.zeros(RESOLUTION[::-1]), 2)),
        ("set_slot_number", (2,)),
        ("get_display", ()),
        ("get_temperature", ()),
        ("get_led_status", ()),
        ("get_io_status", ()),
    ],
)
def test_missing_passthrough(slm, method, args):
    with pytest.raises(NotImplementedError, match=method):
        getattr(slm, method)(*args)


@pytest.fixture
def remote_system():
    """
    A FourierSLM whose SLM is a HerosSLM on a fake Hamamatsu.

    The camera observes the backing SLM that the fake remote writes into, so camera images
    reflect the frames that HerosSLM sent.
    """
    backing = SimulatedSLM(
        (960, 540), pitch_um=(8, 8), bitdepth=8, wav_um=0.78, settle_time_s=0, gpu=False
    )
    cam = SimulatedCamera(backing, (512, 512), pitch_um=(5.5, 5.5), bitdepth=8)
    cam.set_exposure(0.1)
    remote = _FakeHamamatsuHERO(backing)
    fs = FourierSLM(cam, HerosSLM(remote, gpu=False), mag=1.0)
    yield fs, remote, backing
    plt.close("all")


def test_fourierslm_end_to_end(remote_system, subtests):
    """FourierSLM, CompressedSpotHologram and superpixel calibration run on local state."""
    fs, remote, backing = remote_system
    sp_size = fs.slm.shape[0] // 6
    np.random.seed(0)
    # the planted aberration is on the backing SLM, which the camera sees
    backing.set_source_analytic(
        phase_offset=zernike_sum(
            backing,
            indices=(3, 4, 5, 7, 8),
            weights=(1, -2, 3, 1, 1),
            aperture=None,
            use_mask=False,
        ),
        sim=True,
    )

    with subtests.test("fourier calibration succeeds"):
        fs.fourier_calibrate(array_pitch=30, array_shape=10)
        assert fs.calibrations["fourier"] is not None

    axis = (np.arange(10) - 4.5) * 30 + 256
    spot_vectors = np.vstack([g.ravel() for g in np.meshgrid(axis, axis)])

    with subtests.test("compressed hologram builds from camera ij vectors"):
        hologram = CompressedSpotHologram(spot_vectors, basis="ij", cameraslm=fs)
        assert hologram.spot_kxy.shape[1] == 100

    with subtests.test("WGS-Kim with computational feedback sends the local display"):
        hologram = CompressedSpotHologram(spot_vectors, basis="ij", cameraslm=fs)
        hologram.optimize(method="WGS-Kim", maxiter=5, feedback="computational_spot")
        fs.slm.set_phase(hologram)
        sent, _ = remote.frames[-1]
        assert np.array_equal(sent, fs.slm.display)
        assert np.array_equal(sent, backing.display)

    with subtests.test("superpixel test_index plot=3 returns frames"):
        result = fs.wavefront_calibrate_superpixel(
            calibration_points=[150, 150],
            superpixel_size=sp_size,
            test_index=0,
            phase_steps=2,
            plot=3,
        )
        assert len(result) > 0
        # movie frames are rendered figures (height, width, rgb), not camera images
        assert all(np.shape(frame)[2:] == (3,) for frame in result)

    with subtests.test("full superpixel calibration lands in the local source"):
        fs.slm.source["phase"] = None
        fs.wavefront_calibrate_superpixel(
            calibration_points=[150, 150], superpixel_size=sp_size, phase_steps=2, plot=-1
        )
        fs.wavefront_calibration_superpixel_process(smooth=False)
        probe = np.full(fs.slm.shape, 1.0)
        fs.slm.set_phase(probe)
        sent, _ = remote.frames[-1]
        assert fs.slm.source["phase"] is not None
        assert np.array_equal(sent, fs.slm.display)
        correction = fs.slm.source["phase"]
        fs.slm.source["phase"] = None
        fs.slm.set_phase(probe)
        uncorrected, _ = remote.frames[-1]
        fs.slm.source["phase"] = correction
        assert not np.array_equal(sent, uncorrected)

    with subtests.test("remote reads stay within the allowed set"):
        assert set(remote.reads()) <= ALLOWED_READS
