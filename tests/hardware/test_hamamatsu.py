"""
Unit tests for the Hamamatsu DLL backend, run against a fake ctypes library.
"""

import ctypes
import inspect
import os
import subprocess
import sys
from ctypes import c_char, c_double, c_int, c_int32, c_uint8, c_uint32

import numpy as np
import pytest

from slmsuite.hardware.slms.hamamatsu import Hamamatsu, _dll_driver
from slmsuite.hardware.slms.hamamatsu._dll_driver import _dll_search_dirs, _HamamatsuDLLDriver
from slmsuite.hardware.slms.hamamatsu._usb_driver import _HamamatsuUSBDriver

BOARD_ID = 3
SHAPE = (1024, 1272)
SIZE = SHAPE[0] * SHAPE[1]
ARRAY = "array"
POINTER = "pointer"


class FakeFunction:
    """
    Stands in for a ctypes function pointer: it has ``argtypes`` and ``restype``
    attributes, converts scalar arguments the way ctypes does, and hands arrays and
    ``byref`` outputs to the implementation as the objects the real call would write.
    """

    def __init__(self, dll, name, impl):
        self.argtypes = None
        self.restype = None  # Unset, so tests see only what the driver sets.
        self._dll = dll
        self._name = name
        self._impl = impl

    def __call__(self, *args):
        assert self.argtypes is not None, f"{self._name} called without argtypes"
        assert len(args) == len(self.argtypes), f"{self._name} argument count"
        values = []
        logged = []
        for argtype, arg in zip(self.argtypes, args, strict=True):
            if issubclass(argtype, ctypes.Array):
                assert isinstance(arg, argtype), f"{self._name} expects {argtype}"
                values.append(arg)
                logged.append(ARRAY)
            elif issubclass(argtype, ctypes._Pointer):
                value = arg._obj if hasattr(arg, "_obj") else arg.contents
                assert isinstance(value, argtype._type_), f"{self._name} expects {argtype}"
                values.append(value)
                logged.append(POINTER)
            else:
                value = argtype(arg).value
                values.append(value)
                logged.append(value)
        self._dll.calls.append((self._name, tuple(logged)))
        if self._name in self._dll.failing:
            return 0
        result = self._impl(*values)
        return 1 if result is None else result


class FakeDLL:
    """
    A fake ``hpkSLMdaLV`` library over a frame-memory dict.

    Every call is recorded in ``calls`` as ``(name, args)``, where arrays and
    pointers appear as the strings ``"array"`` and ``"pointer"``.
    """

    def __init__(self, n_dev=1, serial="X15213-02", mode=1):
        self.n_dev = n_dev
        self.serial = serial
        self.mode = mode
        self.failing = set()
        self.calls = []
        self.memory = {}
        self.displayed = None
        self.led = 257
        self.io = 3
        for name, impl in {
            "Open_Dev": self._open_dev,
            "Close_Dev": lambda ids, size: None,
            "Check_HeadSerial": self._check_headserial,
            "Mode_Check": self._mode_check,
            "Mode_Select": self._mode_select,
            "Reboot": lambda board_id: None,
            "Write_FMemArray": self._write_fmemarray,
            "Change_DispSlot": self._change_dispslot,
            "Check_Disp_IMG": self._check_disp_img,
            "Check_FMem_Slot": self._check_fmem_slot,
            "Check_Temp": self._check_temp,
            "Check_LED": self._check_led,
            "Check_IO": self._check_io,
        }.items():
            setattr(self, name, FakeFunction(self, name, impl))

    def names(self):
        return [name for name, _ in self.calls]

    def args(self, name):
        return [args for call, args in self.calls if call == name]

    def _open_dev(self, ids, size):
        ids[0] = BOARD_ID
        return self.n_dev

    def _check_headserial(self, board_id, serial, size):
        serial.value = self.serial.encode()

    def _mode_check(self, board_id, mode):
        mode.value = self.mode

    def _mode_select(self, board_id, mode):
        self.mode = mode

    def _write_fmemarray(self, board_id, array, size, x, y, slot):
        self.memory[slot] = bytes(array)

    def _change_dispslot(self, board_id, slot):
        self.displayed = slot

    def _check_disp_img(self, board_id, size, x, y, array):
        ctypes.memmove(array, self.memory[self.displayed], size)

    def _check_fmem_slot(self, board_id, size, x, y, slot, array):
        ctypes.memmove(array, self.memory[slot], size)

    def _check_temp(self, board_id, head, controller):
        head.value = 25.5
        controller.value = 31.25

    def _check_led(self, board_id, status):
        for i in range(len(status)):
            status[i] = i
        status[0] = self.led

    def _check_io(self, board_id, status):
        status.value = self.io


@pytest.fixture
def dll(monkeypatch):
    fake = FakeDLL()
    monkeypatch.setattr(_dll_driver, "_load_library", lambda: fake)
    return fake


def _pattern():
    return np.arange(SIZE, dtype=np.uint8).reshape(SHAPE)


class TestDLLDriverInterface:
    def test_dll_read_slot(self, dll):
        driver = _HamamatsuDLLDriver()
        driver.open()
        frame = _pattern()
        driver.write_slot(frame, 4)

        read = driver.read_slot(4)

        assert np.array_equal(read, frame)
        assert dll.args("Check_FMem_Slot") == [(BOARD_ID, SIZE, SHAPE[1], SHAPE[0], 4, ARRAY)]
        assert dll.Check_FMem_Slot.argtypes == [
            c_uint8,
            c_uint32,
            c_uint32,
            c_uint32,
            c_uint32,
            c_uint8 * SIZE,
        ]

    def test_dll_read_slot_failure_raises(self, dll):
        driver = _HamamatsuDLLDriver()
        driver.open()
        dll.failing.add("Check_FMem_Slot")

        with pytest.raises(RuntimeError, match="Failed to read slot"):
            driver.read_slot(4)

    def test_dll_displayed_slot_is_tracked_on_the_host(self, dll):
        driver = _HamamatsuDLLDriver()
        driver.open()

        before = driver.displayed_slot()
        driver.display_slot(7)
        after = driver.displayed_slot()

        assert (before, after) == (None, 7)
        assert "Check_Disp_IMG" not in dll.names()

    @pytest.mark.parametrize(
        ("resolution", "slots"), [((1272, 1024), 819), ((792, 600), 2235), ((640, 480), 819)]
    )
    def test_dll_driver_geometry(self, resolution, slots):
        driver = _HamamatsuDLLDriver(resolution=resolution)

        assert (driver.resolution, driver.slots) == (resolution, slots)

    def test_dll_read_display_uses_resolution(self, dll):
        driver = _HamamatsuDLLDriver()
        driver.open()
        frame = _pattern()
        driver.write_slot(frame, 2)
        driver.display_slot(2)

        assert np.array_equal(driver.read_display(), frame)

    def test_dll_io_status(self, dll):
        driver = _HamamatsuDLLDriver()
        driver.open()

        status = driver.io_status()

        assert (status, type(status)) == (3, int)
        assert dll.args("Check_IO") == [(BOARD_ID, POINTER)]
        assert dll.Check_IO.argtypes == [c_uint8, ctypes.POINTER(c_uint32)]

    def test_dll_io_status_failure_raises(self, dll):
        driver = _HamamatsuDLLDriver()
        driver.open()
        dll.failing.add("Check_IO")

        with pytest.raises(RuntimeError, match="Could not check Hamamatsu IO status"):
            driver.io_status()

    def test_dll_list_devices_is_usb_only(self):
        with pytest.raises(NotImplementedError, match="USB"):
            _HamamatsuDLLDriver.list_devices()

    def test_drivers_share_interface(self):
        def public(cls):
            return {name for name in vars(cls) if not name.startswith("_")}

        def parameters(cls, name):
            signature = inspect.signature(getattr(cls, name))
            return [(p.name, p.default) for p in signature.parameters.values()]

        names = public(_HamamatsuDLLDriver)

        assert names == public(_HamamatsuUSBDriver)
        assert {"open", "read_slot", "displayed_slot", "io_status", "list_devices"} <= names
        for name in sorted(names):
            assert parameters(_HamamatsuDLLDriver, name) == parameters(_HamamatsuUSBDriver, name)

    def test_dll_driver_attributes(self, dll):
        driver = _HamamatsuDLLDriver()
        driver.open()

        assert (driver.serial_number, driver.resolution, driver.slots) == (
            "X15213-02",
            (1272, 1024),
            819,
        )


class TestHamamatsuDLL:
    def test_open_passes_ctypes_signatures(self, dll):
        slm = Hamamatsu(backend="dll")
        slm.close()

        argtypes = {
            name: getattr(dll, name).argtypes
            for name in ("Open_Dev", "Close_Dev", "Check_HeadSerial", "Mode_Check")
        }

        assert argtypes == {
            "Open_Dev": [c_uint8 * 1, c_int32],
            "Close_Dev": [c_uint8 * 1, c_int32],
            "Check_HeadSerial": [c_uint8, c_char * 11, c_int32],
            "Mode_Check": [c_uint8, ctypes.POINTER(c_uint32)],
        }
        assert (dll.Open_Dev.restype, dll.Close_Dev.restype) == (c_int, c_int)

    def test_hardware_calls_pass_ctypes_signatures(self, dll):
        slm = Hamamatsu(backend="dll")

        slm.set_phase(None)
        slm.get_display()
        slm.get_temperature()
        slm.get_led_status()

        pointer = ctypes.POINTER
        assert {
            name: getattr(dll, name).argtypes
            for name in (
                "Write_FMemArray",
                "Change_DispSlot",
                "Check_Disp_IMG",
                "Check_Temp",
                "Check_LED",
            )
        } == {
            "Write_FMemArray": [c_uint8, c_uint8 * SIZE, c_int32, c_uint32, c_uint32, c_uint32],
            "Change_DispSlot": [c_uint8, c_uint32],
            "Check_Disp_IMG": [c_uint8, c_int32, c_uint32, c_uint32, c_uint8 * SIZE],
            "Check_Temp": [c_uint8, pointer(c_double), pointer(c_double)],
            "Check_LED": [c_uint8, c_uint32 * 10],
        }

    def test_mode_calls_pass_ctypes_signatures(self, dll):
        dll.mode = 0

        Hamamatsu(backend="dll")

        assert (dll.Mode_Select.argtypes, dll.Reboot.argtypes) == (
            [c_uint8, c_uint32],
            [c_uint8],
        )

    def test_init_reads_serial_and_board_id(self, dll):
        slm = Hamamatsu(backend="dll")

        assert (slm.serial_number, slm.board_id) == ("X15213-02", BOARD_ID)

    @pytest.mark.parametrize("requested", ["X15213-02", "X15213", "SN-X15213-02-A"])
    def test_serial_match_is_substring_either_way(self, dll, requested):
        slm = Hamamatsu(backend="dll", serial_number=requested)

        assert slm.serial_number == "X15213-02"

    def test_serial_mismatch_closes_device_and_raises(self, dll):
        with pytest.raises(RuntimeError, match=r"Could not find 'OTHER'\. Found 'X15213-02'"):
            Hamamatsu(backend="dll", serial_number="OTHER")

        assert dll.args("Close_Dev")[0] == (ARRAY, 1)

    def test_driver_open_closes_device_on_serial_mismatch(self, dll):
        driver = _HamamatsuDLLDriver("OTHER")

        with pytest.raises(RuntimeError, match="Could not find 'OTHER'"):
            driver.open()

        assert dll.names().count("Close_Dev") == 1

    def test_serial_read_failure_closes_device_and_raises(self, dll):
        dll.failing.add("Check_HeadSerial")
        driver = _HamamatsuDLLDriver()

        with pytest.raises(RuntimeError, match="Failed to read Hamamatsu serial number"):
            driver.open()

        assert dll.names().count("Close_Dev") == 1

    def test_no_devices_raises(self, dll):
        dll.n_dev = 0

        with pytest.raises(RuntimeError, match="No Hamamatsu devices found"):
            Hamamatsu(backend="dll")

    def test_usb_mode_skips_mode_select(self, dll):
        Hamamatsu(backend="dll")

        assert dll.names()[:3] == ["Open_Dev", "Check_HeadSerial", "Mode_Check"]
        assert "Mode_Select" not in dll.names()
        assert "Reboot" not in dll.names()

    def test_dvi_mode_selects_usb_then_reboots(self, dll):
        dll.mode = 0

        Hamamatsu(backend="dll")

        assert dll.names()[:5] == [
            "Open_Dev",
            "Check_HeadSerial",
            "Mode_Check",
            "Mode_Select",
            "Reboot",
        ]
        assert dll.args("Mode_Select") == [(BOARD_ID, 1)]
        assert dll.args("Reboot") == [(BOARD_ID,)]

    def test_unknown_mode_closes_device_and_raises(self, dll):
        dll.mode = 7

        with pytest.raises(RuntimeError, match="Unknown SLM mode 7"):
            Hamamatsu(backend="dll")

        assert dll.names()[-1] == "Close_Dev"

    def test_mode_select_failure_closes_device_and_raises(self, dll):
        dll.mode = 0
        dll.failing.add("Mode_Select")

        with pytest.raises(RuntimeError, match="Failed to set Hamamatsu SLM mode"):
            Hamamatsu(backend="dll")

        assert "Reboot" not in dll.names()
        assert dll.names()[-1] == "Close_Dev"

    def test_init_writes_flat_frame_through_slot_zero(self, dll):
        slm = Hamamatsu(backend="dll")

        assert dll.names()[3:5] == ["Write_FMemArray", "Change_DispSlot"]
        assert dll.memory[0] == slm.display.tobytes()
        assert set(dll.memory[0]) == {255}

    def test_set_phase_writes_other_buffer_slot_then_changes_slot(self, dll):
        slm = Hamamatsu(backend="dll")
        dll.calls.clear()

        slm.set_phase(_pattern())

        assert dll.args("Write_FMemArray") == [(BOARD_ID, ARRAY, SIZE, 1272, 1024, 1)]
        assert dll.names() == ["Write_FMemArray", "Change_DispSlot"]
        assert dll.args("Change_DispSlot") == [(BOARD_ID, 1)]

    def test_set_phase_sends_display_bytes(self, dll):
        slm = Hamamatsu(backend="dll")

        slm.set_phase(_pattern())

        assert dll.memory[1] == slm.display.tobytes()

    def test_set_phase_hw_honours_slot_number(self, dll):
        slm = Hamamatsu(backend="dll")
        dll.calls.clear()

        slm._set_phase_hw(_pattern(), slot_number=5)

        assert dll.args("Write_FMemArray")[0][-1] == 5
        assert dll.args("Change_DispSlot") == [(BOARD_ID, 5)]

    def test_set_phase_write_failure_raises_without_changing_slot(self, dll):
        slm = Hamamatsu(backend="dll")
        dll.calls.clear()
        dll.failing.add("Write_FMemArray")

        with pytest.raises(RuntimeError, match="Failed to write to Hamamatsu SLM"):
            slm._set_phase_hw(_pattern())

        assert "Change_DispSlot" not in dll.names()

    def test_set_slot_number_changes_slot(self, dll):
        slm = Hamamatsu(backend="dll")
        dll.memory[4] = _pattern().tobytes()
        dll.calls.clear()

        slm.set_slot_number(4)

        assert dll.args("Change_DispSlot") == [(BOARD_ID, 4)]

    def test_change_slot_failure_raises(self, dll):
        slm = Hamamatsu(backend="dll")
        dll.memory[1] = _pattern().tobytes()
        dll.failing.add("Change_DispSlot")

        with pytest.raises(RuntimeError, match="Failed to change the display slot"):
            slm.set_slot_number(1)

    def test_get_display_reads_displayed_slot(self, dll):
        slm = Hamamatsu(backend="dll")
        slm._set_phase_hw(_pattern())
        dll.calls.clear()

        display = slm.get_display()

        assert dll.args("Check_Disp_IMG") == [(BOARD_ID, SIZE, 1272, 1024, ARRAY)]
        assert display.dtype == np.uint8
        assert np.array_equal(display, _pattern())

    def test_get_display_failure_raises(self, dll):
        slm = Hamamatsu(backend="dll")
        dll.failing.add("Check_Disp_IMG")

        with pytest.raises(RuntimeError, match="Failed to read from Hamamatsu SLM"):
            slm.get_display()

    def test_get_temperature_returns_head_and_controller(self, dll):
        slm = Hamamatsu(backend="dll")

        assert slm.get_temperature() == (25.5, 31.25)

    def test_get_temperature_failure_raises(self, dll):
        slm = Hamamatsu(backend="dll")
        dll.failing.add("Check_Temp")

        with pytest.raises(RuntimeError, match="Could not check Hamamatsu temperature"):
            slm.get_temperature()

    def test_dll_led_status(self, dll):
        slm = Hamamatsu(backend="dll")

        status = slm.get_led_status()

        assert (status, type(status)) == (257, int)
        assert dll.Check_LED.argtypes == [c_uint8, c_uint32 * 10]

    def test_get_led_status_failure_raises(self, dll):
        slm = Hamamatsu(backend="dll")
        dll.failing.add("Check_LED")

        with pytest.raises(RuntimeError, match="Could not check Hamamatsu LED status"):
            slm.get_led_status()

    def test_close_closes_the_board(self, dll):
        slm = Hamamatsu(backend="dll")
        dll.calls.clear()

        slm.close()

        assert dll.args("Close_Dev") == [(ARRAY, 1)]

    def test_close_idempotent_dll(self, dll):
        slm = Hamamatsu(backend="dll")

        slm.close()
        slm.close()

        assert dll.names().count("Close_Dev") == 1

    def test_close_idempotent_after_failed_init(self, dll):
        slm = Hamamatsu.__new__(Hamamatsu)
        with pytest.raises(RuntimeError, match="Could not find 'OTHER'"):
            Hamamatsu.__init__(slm, backend="dll", serial_number="OTHER")

        slm.close()
        slm.close()

        assert dll.names().count("Close_Dev") == 1


class TestHamamatsuBackends:
    @pytest.mark.parametrize(
        ("platform", "expected"), [("win32", "dll"), ("linux", "usb"), ("darwin", "usb")]
    )
    def test_default_backend(self, monkeypatch, platform, expected):
        opened = []

        class Stop(Exception):
            pass

        def record(name):
            def open_(self):
                opened.append(name)
                raise Stop

            return open_

        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(_HamamatsuDLLDriver, "open", record("dll"))
        monkeypatch.setattr(_HamamatsuUSBDriver, "open", record("usb"))

        with pytest.raises(Stop):
            Hamamatsu()

        assert opened == [expected]

    def test_unknown_backend(self):
        with pytest.raises(ValueError, match="Unknown backend 'ftdi'"):
            Hamamatsu(backend="ftdi")

    @pytest.mark.skipif(sys.platform == "win32", reason="the DLL may load on Windows")
    def test_dll_backend_on_linux_raises_importerror(self):
        _dll_driver._load_library.cache_clear()

        with pytest.raises(ImportError, match=r"(?s)hpkSLMdaLV\.dll.*hpkSLMda\.dll"):
            Hamamatsu(backend="dll")

    def test_device_requires_usb(self, dll):
        with pytest.raises(ValueError, match="device"):
            Hamamatsu(backend="dll", device=(1, 2))

        assert dll.calls == []

    def test_dll_default_resolution(self, dll):
        slm = Hamamatsu(backend="dll")

        assert slm.shape == SHAPE

    def test_dll_double_buffer(self, dll):
        slm = Hamamatsu(backend="dll")
        dll.calls.clear()

        for seed in range(3):
            slm.set_phase(np.full(SHAPE, seed, dtype=np.uint8))

        assert [args[-1] for args in dll.args("Write_FMemArray")] == [1, 0, 1]
        assert [args[-1] for args in dll.args("Change_DispSlot")] == [1, 0, 1]

    def test_dll_preload(self, dll):
        slm = Hamamatsu(backend="dll")
        frame = _pattern()
        dll.calls.clear()

        slm.preload(frame, 5)

        assert dll.names() == ["Write_FMemArray"]
        assert dll.args("Write_FMemArray")[0][-1] == 5
        assert dll.memory[5] == frame.tobytes()
        assert dll.displayed == 0

    @pytest.mark.parametrize("slot", [0, 1, 2, 2000])
    def test_preload_refuses_slots(self, dll, slot):
        slm = Hamamatsu(backend="dll", buffer_slots=(0, 1, 2))
        dll.calls.clear()

        with pytest.raises(ValueError, match="slot"):
            slm.preload(_pattern(), slot)

        assert dll.calls == []

    @pytest.mark.parametrize(
        ("buffer_slots", "displayed", "expected"),
        [
            ((0,), 0, [0, 0, 0]),
            ((0, 1, 2), 0, [1, 2, 0, 1]),
            ((0, 1, 2), 5, [0, 1, 2, 0]),
        ],
    )
    def test_buffer_rotation(self, dll, buffer_slots, displayed, expected):
        slm = Hamamatsu(backend="dll", buffer_slots=buffer_slots)
        slm.set_phase(_pattern(), slot_number=displayed)
        dll.calls.clear()

        for _ in expected:
            slm.set_phase(_pattern())

        assert [args[-1] for args in dll.args("Write_FMemArray")] == expected
        assert [args[-1] for args in dll.args("Change_DispSlot")] == expected

    @pytest.mark.parametrize("buffer_slots", [(), (2, 2), (0, 819), (-1, 0)])
    def test_bad_buffer_slots_raise(self, dll, buffer_slots):
        with pytest.raises(ValueError, match="buffer_slots"):
            Hamamatsu(backend="dll", buffer_slots=buffer_slots)

        assert "Write_FMemArray" not in dll.names()

    @pytest.mark.parametrize("slot", [-1, 819])
    def test_dll_explicit_slot_out_of_range_raises(self, dll, slot):
        slm = Hamamatsu(backend="dll")
        dll.calls.clear()

        with pytest.raises(ValueError, match="slot"):
            slm.set_phase(_pattern(), slot_number=slot)

        assert dll.calls == []

    def test_dll_preload_refuses_explicitly_displayed_slot(self, dll):
        slm = Hamamatsu(backend="dll")
        slm.set_phase(_pattern(), slot_number=5)

        with pytest.raises(ValueError, match="displayed"):
            slm.preload(_pattern(), 5)

    def test_dll_info_is_not_implemented(self):
        with pytest.raises(NotImplementedError):
            Hamamatsu.info(backend="dll")

    def test_info_rejects_unknown_backend(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            Hamamatsu.info(backend="bad")

    def test_default_name_is_hamamatsu(self, dll):
        slm = Hamamatsu(backend="dll")

        assert slm.name == "Hamamatsu"

    def test_dll_set_slot_number_survives_failed_readback(self, dll, caplog):
        slm = Hamamatsu(backend="dll")
        before = (slm.phase.copy(), slm.display.copy())
        dll.failing.add("Check_FMem_Slot")
        dll.calls.clear()

        with caplog.at_level("WARNING"):
            slm.set_slot_number(7)

        assert dll.args("Change_DispSlot") == [(BOARD_ID, 7)]
        assert "Could not read slot 7" in caplog.text
        assert np.array_equal(slm.phase, before[0])
        assert np.array_equal(slm.display, before[1])

    def test_dll_set_slot_number_cache_miss(self, dll):
        slm = Hamamatsu(backend="dll")
        frame = _pattern()
        dll.memory[7] = frame.tobytes()
        dll.calls.clear()

        slm.set_slot_number(7)
        slm.set_slot_number(7)

        assert dll.names() == ["Check_FMem_Slot", "Change_DispSlot", "Change_DispSlot"]
        assert np.array_equal(slm.display, frame)


class TestHamamatsuLoader:
    @pytest.fixture(autouse=True)
    def clear_cache(self):
        _dll_driver._load_library.cache_clear()
        yield
        _dll_driver._load_library.cache_clear()

    def test_import_does_not_warn_or_load_dll(self):
        code = (
            "import warnings\n"
            "warnings.simplefilter('error')\n"
            "warnings.filterwarnings('ignore', message='h5py is running')\n"
            "import slmsuite.hardware.slms.hamamatsu as m\n"
            "from slmsuite.hardware.slms.hamamatsu import _dll_driver\n"
            "assert _dll_driver._load_library.cache_info().currsize == 0\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=120
        )

        assert result.returncode == 0, result.stderr

    def test_missing_dll_raises_on_open(self, monkeypatch):
        def missing(name):
            raise OSError(f"{name} not found")

        monkeypatch.setattr(os, "add_dll_directory", lambda path: None, raising=False)
        monkeypatch.setattr(ctypes, "WinDLL", missing, raising=False)

        with pytest.raises(ImportError, match=r"(?s)hpkSLMdaLV\.dll.*hpkSLMda\.dll"):
            Hamamatsu(backend="dll")

    def test_load_library_loads_once(self, monkeypatch):
        loaded = []
        monkeypatch.setattr(os, "add_dll_directory", lambda path: None, raising=False)
        monkeypatch.setattr(
            ctypes, "WinDLL", lambda name: loaded.append(name) or object(), raising=False
        )

        first = _dll_driver._load_library()
        second = _dll_driver._load_library()

        assert first is second
        assert loaded == ["hpkSLMdaLV.dll"]

    def test_dll_search_dirs(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)

        dirs = _dll_search_dirs()

        assert len(dirs) == 3
        assert os.path.samefile(dirs[0], tmp_path)
        assert os.path.basename(dirs[1]) == "slms"
        assert os.path.isfile(os.path.join(dirs[2], "_dll_driver.py"))
        assert os.path.dirname(dirs[2]) == dirs[1]
