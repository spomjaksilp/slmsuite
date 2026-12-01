"""
DLL backend driver for Hamamatsu SLMs.

The vendor library is loaded on first use, not at import. It is looked up in the
working directory, next to slmsuite's ``slms`` directory and in the ``hamamatsu``
package directory (the order of ``_dll_search_dirs``). On Windows, ctypes also searches the
directory of ``python.exe``. ``PATH`` is not searched.
"""

import ctypes
import functools
import os
from ctypes import (
    POINTER,
    byref,
    c_char,
    c_double,
    c_int,
    c_int32,
    c_uint8,
    c_uint32,
)

import numpy as np

from slmsuite._logging import make_logger

logger = make_logger(__name__)

_LIBRARY_NAME = "hpkSLMdaLV.dll"
_N_LED = 10
_SERIAL_SIZE = 11
_SLOTS = {(1272, 1024): 819, (792, 600): 2235}


def _dll_search_dirs() -> list[str]:
    """
    Directories searched for the vendor DLLs: the working directory, the parent
    ``slms/`` directory (where installs from before this was a package keep the
    DLLs), and this package directory.
    """
    package_dir = os.path.dirname(os.path.abspath(__file__))
    return [os.getcwd(), os.path.dirname(package_dir), package_dir]


@functools.cache
def _load_library():
    """
    Load ``hpkSLMdaLV.dll`` once and cache it.

    Returns
    -------
    ctypes.WinDLL
        The library handle.

    Raises
    ------
    ImportError
        If the DLL cannot be loaded. ``hpkSLMda.dll`` must sit next to it.
    """
    try:
        for directory in _dll_search_dirs():
            os.add_dll_directory(directory)
        return ctypes.WinDLL(_LIBRARY_NAME)
    except Exception as e:
        raise ImportError(
            "Hamamatsu DLLs not found. Both must be in the working directory, next to "
            "slmsuite's slms directory, in the slmsuite hamamatsu package directory, or "
            "in the python.exe directory:\n"
            "  - hpkSLMdaLV.dll\n  - hpkSLMda.dll\n"
            "Install them to use Hamamatsu SLMs with the DLL backend.\n"
            f"Original error: {e}"
        ) from e


class _HamamatsuDLLDriver:
    """
    Private driver around the Hamamatsu DLL calls.

    Constructing the driver makes no DLL call; the library loads in :meth:`open`.

    Parameters
    ----------
    serial_number : str OR None
        Serial number to require. ``None`` accepts any device.
    resolution : (int, int)
        ``(width, height)`` of the frames. The DLL cannot report it. Resolutions other than
        1272x1024 and 792x600 are assumed to have 819 slots, with a warning.

    Attributes
    ----------
    board_id : int
        Board ID of the opened device.
    serial_number : str
        Head serial number of the opened device.
    resolution : (int, int)
        ``(width, height)`` of the frames, as given to the constructor.
    slots : int
        Number of frame-memory slots: 819 for 1272x1024 and 2235 for 792x600.
    """

    def __init__(
        self, serial_number: str | None = None, resolution: tuple[int, int] = (1272, 1024)
    ) -> None:
        self.board_id = 0
        self.serial_number = ""
        self._requested = serial_number
        self.resolution = (int(resolution[0]), int(resolution[1]))
        if self.resolution not in _SLOTS:
            logger.warning(
                "Unknown Hamamatsu resolution %s; assuming %d frame slots.",
                self.resolution,
                _SLOTS[(1272, 1024)],
            )
        self.slots = _SLOTS.get(self.resolution, _SLOTS[(1272, 1024)])
        self._displayed = None
        self._lib = None
        self._open = False

    def open(self) -> None:
        """
        Open the first device, check its serial number, and force USB/Trigger mode.

        Raises
        ------
        ImportError
            If the DLL cannot be loaded.
        RuntimeError
            If no device is found, the serial number does not match, or the mode is unknown.
        """
        self._lib = _load_library()
        self._displayed = None
        serial_number = self._requested
        logger.debug("Initializing Hamamatsu SDK...")
        open_dev = self._lib.Open_Dev
        open_dev.argtypes = [c_uint8 * 1, c_int32]
        open_dev.restype = c_int
        board_ids = (c_uint8 * 1)(0)
        n_dev = open_dev(board_ids, 1)
        self.board_id = next(iter(board_ids))
        if n_dev == 0:
            raise RuntimeError("No Hamamatsu devices found!")
        self._open = True
        logger.debug("Looking for %s...", "SLM" if serial_number is None else repr(serial_number))
        try:
            self.serial_number = self._check_headserial()
            if serial_number is not None and not (
                serial_number in self.serial_number or self.serial_number in serial_number
            ):
                raise RuntimeError(
                    f"Could not find '{serial_number}'. Found '{self.serial_number}'."
                )
            self._force_usb_mode()
        except Exception:
            self.close()
            raise

    def _force_usb_mode(self) -> None:
        """Switch a DVI-mode device to USB/Trigger mode and reboot it."""
        logger.debug("Checking SLM mode...")
        mode = self._mode_check()
        if mode == 0:
            logger.debug("Found DVI mode; switching to USB and rebooting.")
            mode_select = self._lib.Mode_Select
            mode_select.argtypes = [c_uint8, c_uint32]
            if mode_select(self.board_id, 1) != 1:
                raise RuntimeError("Failed to set Hamamatsu SLM mode.")
            reboot = self._lib.Reboot
            reboot.argtypes = [c_uint8]
            reboot(self.board_id)
        elif mode == 1:
            logger.debug("Found USB mode.")
        else:
            raise RuntimeError(f"Unknown SLM mode {mode}.")

    def _mode_check(self) -> int:
        mode_check = self._lib.Mode_Check
        mode_check.argtypes = [c_uint8, POINTER(c_uint32)]
        mode = c_uint32(0)
        if mode_check(self.board_id, byref(mode)) != 1:
            raise RuntimeError("Failed to read Hamamatsu SLM mode.")
        return mode.value

    def _check_headserial(self) -> str:
        check_serial = self._lib.Check_HeadSerial
        check_serial.argtypes = [c_uint8, c_char * _SERIAL_SIZE, c_int32]
        head_serial = (c_char * _SERIAL_SIZE)(0)
        if check_serial(self.board_id, head_serial, _SERIAL_SIZE) != 1:
            raise RuntimeError("Failed to read Hamamatsu serial number.")
        return head_serial.value.decode("utf-8").strip("\x00")

    def write_slot(self, display: np.ndarray, slot_number: int) -> None:
        """
        Write a frame to a frame-memory slot.

        Parameters
        ----------
        display : numpy.ndarray
            C-contiguous ``uint8`` array of shape ``(height, width)``.
        slot_number : int
            Frame-memory slot to write.

        Raises
        ------
        RuntimeError
            If the DLL call fails.
        """
        height, width = display.shape
        array_size = int(height * width)
        write_fmemarray = self._lib.Write_FMemArray
        write_fmemarray.argtypes = [
            c_uint8,
            c_uint8 * array_size,
            c_int32,
            c_uint32,
            c_uint32,
            c_uint32,
        ]
        v = write_fmemarray(
            self.board_id,
            display.ctypes.data_as(POINTER(c_uint8 * array_size)).contents,
            array_size,
            width,
            height,
            slot_number,
        )
        if v != 1:
            raise RuntimeError("Failed to write to Hamamatsu SLM.")

    def display_slot(self, slot_number: int) -> None:
        """
        Show the frame in a frame-memory slot.

        Parameters
        ----------
        slot_number : int
            Frame-memory slot to display.

        Raises
        ------
        RuntimeError
            If the DLL call fails.
        """
        change_slot = self._lib.Change_DispSlot
        change_slot.argtypes = [c_uint8, c_uint32]
        if change_slot(self.board_id, slot_number) != 1:
            raise RuntimeError("Failed to change the display slot for Hamamatsu SLM.")
        self._displayed = slot_number

    def displayed_slot(self) -> int | None:
        """
        The slot shown by the last :meth:`display_slot` call of this instance.

        The DLL cannot report the displayed slot, so this is tracked on the host.

        Returns
        -------
        int OR None
            The slot. ``None`` means that it is not known to this instance yet: nothing
            was displayed since the object was opened, and a reconnect forgets the slot
            until the next :meth:`display_slot`. This differs from the USB driver, where
            ``None`` means that the display does not show the start of a slot.
        """
        return self._displayed

    def read_slot(self, slot_number: int) -> np.ndarray:
        """
        Read a frame-memory slot back.

        Parameters
        ----------
        slot_number : int
            Frame-memory slot to read.

        Returns
        -------
        numpy.ndarray
            The frame as a ``uint8`` array of shape ``(height, width)``.

        Raises
        ------
        RuntimeError
            If the DLL call fails.
        """
        (width, height) = self.resolution
        frame = np.zeros((height, width), dtype=np.uint8)
        array_size = int(height * width)
        check_slot = self._lib.Check_FMem_Slot
        check_slot.argtypes = [
            c_uint8,
            c_uint32,
            c_uint32,
            c_uint32,
            c_uint32,
            c_uint8 * array_size,
        ]
        v = check_slot(
            self.board_id,
            array_size,
            width,
            height,
            slot_number,
            frame.ctypes.data_as(POINTER(c_uint8 * array_size)).contents,
        )
        if v != 1:
            raise RuntimeError(f"Failed to read slot {slot_number} of Hamamatsu SLM.")
        return frame

    def read_display(self) -> np.ndarray:
        """
        Read the displayed frame.

        Returns
        -------
        numpy.ndarray
            The frame as a ``uint8`` array.

        Raises
        ------
        RuntimeError
            If the DLL call fails.
        """
        (width, height) = self.resolution
        display = np.zeros((height, width), dtype=np.uint8)
        array_size = int(height * width)
        get_display = self._lib.Check_Disp_IMG
        get_display.argtypes = [c_uint8, c_int32, c_uint32, c_uint32, c_uint8 * array_size]
        v = get_display(
            self.board_id,
            array_size,
            width,
            height,
            display.ctypes.data_as(POINTER(c_uint8 * array_size)).contents,
        )
        if v != 1:
            raise RuntimeError("Failed to read from Hamamatsu SLM.")
        return display

    def temperature(self) -> tuple[float, float]:
        """
        Read the temperatures of the head and the controller.

        Returns
        -------
        (float, float)
            ``(head_temperature, controller_temperature)``.

        Raises
        ------
        RuntimeError
            If the DLL call fails.
        """
        check_temp = self._lib.Check_Temp
        head_temperature = c_double(0)
        controller_temperature = c_double(0)
        check_temp.argtypes = [c_uint8, POINTER(c_double), POINTER(c_double)]
        v = check_temp(self.board_id, byref(head_temperature), byref(controller_temperature))
        if v != 1:
            raise RuntimeError(f"Could not check Hamamatsu temperature (error={v}).")
        return (head_temperature.value, controller_temperature.value)

    def led_status(self) -> int:
        """
        Read the LED lighting status.

        The DLL fills one value, but is given a buffer of 10 integers for ABI safety.

        Returns
        -------
        int
            The LED status, element 0 of the buffer.

        Raises
        ------
        RuntimeError
            If the DLL call fails.
        """
        check_led = self._lib.Check_LED
        led_status = (c_uint32 * _N_LED)(0)
        check_led.argtypes = [c_uint8, c_uint32 * _N_LED]
        v = check_led(self.board_id, led_status)
        if v != 1:
            raise RuntimeError(f"Could not check Hamamatsu LED status (error={v}).")
        return int(led_status[0])

    def io_status(self) -> int:
        """
        Read the IO status.

        Returns
        -------
        int
            The IO status.

        Raises
        ------
        RuntimeError
            If the DLL call fails.
        """
        check_io = self._lib.Check_IO
        io_status = c_uint32(0)
        check_io.argtypes = [c_uint8, POINTER(c_uint32)]
        v = check_io(self.board_id, byref(io_status))
        if v != 1:
            raise RuntimeError(f"Could not check Hamamatsu IO status (error={v}).")
        return int(io_status.value)

    @staticmethod
    def list_devices(verbose: bool = True) -> list[tuple[int, int, str | None]]:
        """
        List attached devices. Only the USB backend can do this.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("Listing devices is only available for the USB backend.")

    def close(self) -> None:
        """
        Close the device. Safe to call repeatedly, including after a failed ``open``.

        Raises
        ------
        RuntimeError
            If the DLL call fails.
        """
        if not self._open:
            return
        self._open = False
        close_dev = self._lib.Close_Dev
        close_dev.argtypes = [c_uint8 * 1, c_int32]
        close_dev.restype = c_int
        if close_dev((c_uint8 * 1)(self.board_id), 1) != 1:
            raise RuntimeError("Failed to close Hamamatsu device.")
