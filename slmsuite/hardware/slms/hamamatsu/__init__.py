"""
Hardware control for Hamamatsu SLMs in USB/Trigger mode.
For DVI mode, reset the SLM to DVI mode externally and
project information onto the appropriate screen using
:class:`~slmsuite.hardware.slms.screenmirrored.ScreenMirrored`.
Tested with Hamamatsu LCOS-SLM X15213.

.. note::
    :class:`.Hamamatsu` has two backends. ``backend="dll"`` uses the vendor DLLs and is the
    default on Windows. ``backend="usb"`` talks to the controller over USB with ``pyusb``, needs
    no DLLs, and is the default on other platforms.

.. important::
    The ``"dll"`` backend requires dynamically linked libraries from Hamamatsu to be present in
    the runtime directory:

    - hpkSLMdaLV.dll
    - hpkSLMda.dll

    These two files must be in the same directory. The DLL is loaded on first use (when a
    :class:`.Hamamatsu` is constructed), not when this module is imported. It is looked up in
    the working directory, in slmsuite's ``slms`` directory, and in this package directory. On
    Windows, ctypes also searches the directory of ``python.exe``; ``PATH`` is not searched. A
    missing DLL raises :class:`ImportError`.

.. note::
    Hamamatsu provides base wavefront correction accounting for the curvature of the SLM
    surface. Consider loading these files via :meth:`.SLM.load_vendor_phase_correction()`

.. note::
    Reading/writing data to a microSD card is currently unsupported.

Frame memory
~~~~~~~~~~~~
The controller keeps frames in numbered slots of volatile frame memory (819 slots for the
1272x1024 head, 2235 for 792x600) and shows one of them. The memory is lost at power-off, and a
slot that nothing has written since power-on holds arbitrary data.

By default, :meth:`~.Hamamatsu.set_phase` writes the buffer slot after the displayed one,
wrapping around, and then switches the display to it. If the displayed slot is not in
:attr:`~.Hamamatsu.buffer_slots`, the first buffer slot is written. The default
``buffer_slots=(0, 1)`` is a double buffer, ``range(n)`` writes the slots in turn, and ``(0,)``
rewrites slot 0 in place. In-place writes can tear (see below). Passing ``slot_number`` to
:meth:`~.Hamamatsu.set_phase` writes and displays that slot instead.

:meth:`~.Hamamatsu.preload` writes a frame to a slot outside :attr:`~.Hamamatsu.buffer_slots`
without displaying it. :meth:`~.Hamamatsu.set_slot_number` then shows it without a new write:

.. code-block:: python

    slm = Hamamatsu()
    slm.preload(phase_a, slot_number=2)
    slm.preload(phase_b, slot_number=3)
    slm.set_slot_number(2)    # Switch the display, no data transfer.
    slm.set_slot_number(3)

The instance caches the 8-bit frame of every slot that it wrote, about 1.3 MB per slot and up to
about 1.07 GB for all 819 slots of the 1272x1024 head, until :meth:`~.Hamamatsu.close`. A slot
that the instance did not write is read back once and then cached. On the DLL backend, a failed
readback logs a warning and switches the display without caching (see
:meth:`~.Hamamatsu.set_slot_number`). The cache is trusted until the
instance is closed, so :attr:`~.Hamamatsu.display` and :attr:`~.Hamamatsu.phase` are wrong after
:meth:`~.Hamamatsu.set_slot_number` if anything else wrote the slot since, such as the vendor
software, another process or a second instance.

Writing the displayed slot, which an explicit ``slot_number`` that names the displayed slot or
``buffer_slots=(0,)`` does, lets the panel show a partly updated frame (tearing) for the
duration of the write, about 40 ms on the USB backend.

Linux setup
~~~~~~~~~~~
The ``"usb"`` backend needs ``libusb-1.0`` (a system package) and ``pyusb``. ``pyusb`` is part
of the ``slms`` extra:

.. code-block:: console

    pip install -e ".[slms]"

Or install ``pyusb`` alone with ``pip install pyusb``.

The SLM must be in USB (trigger) mode. Switch modes with Hamamatsu's Windows software. The
``"usb"`` backend refuses to open an SLM in DVI mode. Use :class:`.ScreenMirrored` for DVI.

The kernel binds the controller to ``usb-storage`` or ``uas`` by default, which blocks access
from user space. Tell ``usb-storage`` to ignore the device (quirk flag ``i``) in
``/etc/modprobe.d/hamamatsu-slm.conf``:

.. code-block:: text

    options usb-storage quirks=0661:5101:i

``quirks`` is a single comma-separated list, so merge this entry with any existing ones. If
``usb-storage`` is built into the kernel, add ``usb-storage.quirks=0661:5101:i`` to the kernel
command line instead. ``modprobe`` options are read only when the module loads. To apply the
change, reload the module and replug the SLM USB cable:

.. code-block:: console

    sudo modprobe -r uas usb_storage && sudo modprobe usb_storage

Alternatively, set the option on the loaded module, then replug the cable. This write replaces
the whole list, so include any existing entries:

.. code-block:: console

    echo 0661:5101:i | sudo tee /sys/module/usb_storage/parameters/quirks

To open the device without root, add a udev rule such as
``/etc/udev/rules.d/99-hamamatsu-slm.rules``. Use any group, add your user to it, and log in
again:

.. code-block:: text

    SUBSYSTEM=="usb", ATTR{idVendor}=="0661", ATTR{idProduct}=="5101", MODE="0660", GROUP="plugdev"

.. code-block:: console

    sudo udevadm control --reload && sudo udevadm trigger

Safety
~~~~~~
The ``"usb"`` backend never writes the controller's SD card, never reboots the controller,
never changes the mode, and never touches the fan. It writes only frame memory and the two
display-address register words.

The ``"dll"`` backend follows the vendor library. If the device is in DVI mode, it switches the
device to USB/Trigger mode and reboots it.

Testing
~~~~~~~
Tests against a real controller are skipped unless enabled:

.. code-block:: console

    SLMSUITE_TEST_HAMAMATSU_USB=1 pytest tests/hardware/test_hamamatsu_usb.py
"""

import operator
import sys
import warnings

import numpy as np

from slmsuite._logging import make_logger
from slmsuite.hardware.slms.hamamatsu._dll_driver import _HamamatsuDLLDriver
from slmsuite.hardware.slms.hamamatsu._usb_driver import _HamamatsuUSBDriver
from slmsuite.hardware.slms.slm import SLM
from slmsuite.misc.xp import as_backend, as_numpy

logger = make_logger(__name__)

_BACKENDS = ("dll", "usb")


class Hamamatsu(SLM):
    r"""
    Initializes an instance of a Hamamatsu SLM.

    The controller keeps several frames in its frame memory ("slots") and shows one of them.
    The frame memory is volatile, and a slot that nothing has written since power-on holds
    arbitrary data. By default, :meth:`set_phase` writes the buffer slot after the displayed one
    (wrapping around, or the first buffer slot if the displayed slot is not a buffer slot), then
    switches to it, so the panel does not show a half-written frame if there are at least two
    buffer slots. Passing ``slot_number`` to :meth:`set_phase` instead writes and displays that
    slot. See :mod:`slmsuite.hardware.slms.hamamatsu` for the Linux setup and the frame memory.

    :meth:`preload` writes a frame to any slot outside :attr:`buffer_slots` without showing it,
    and :meth:`set_slot_number` then shows it. The instance keeps the 8-bit frame of every slot
    that it wrote, about 1.3 MB per slot (up to about 1.07 GB for all 819 slots of the
    1272x1024 head), until :meth:`close`. The cache is trusted until then: it goes stale if
    anything else writes a slot, such as the vendor software, another process or a second
    instance.

    Caution
    ~~~~~~~
    Writing the displayed slot in place, which ``slot_number`` does when it names the slot that
    is shown and which a single buffer slot always does, lets the panel show a partly updated
    frame (tearing) for the duration of the write of about 40 ms on the USB backend.

    Attributes
    ----------
    serial_number : str OR None
        Serial number of the connected device. ``None`` on the USB backend if the controller's
        SD card is not ready.
    board_id : int OR None
        Board ID of the controller on the ``"dll"`` backend, as the vendor library numbers it.
        ``None`` on the ``"usb"`` backend.
    backend : str
        ``"dll"`` or ``"usb"``.
    buffer_slots : tuple of int
        The frame memory slots that :meth:`set_phase` writes by default, in rotation.
    """

    def __init__(
        self,
        serial_number=None,
        wav_um=1,
        resolution=None,
        pitch_um=(12.5, 12.5),
        verbose=None,
        *,
        backend=None,
        buffer_slots=(0, 1),
        device=None,
        **kwargs,
    ):
        r"""
        Initializes an instance of a Hamamatsu SLM.
        Keep in mind that this initializes into USB/Trigger mode.
        For DVI mode, preset the SLM to DVI mode externally and use
        :class:`slmsuite.hardware.slms.screenmirrored.ScreenMirrored`.
        The ``"dll"`` backend switches a DVI-mode device to USB/Trigger mode and reboots it.
        The ``"usb"`` backend refuses a DVI-mode device and never changes the mode.

        Caution
        ~~~~~~~
        The ``"dll"`` backend currently supports connecting to only one device.

        Parameters
        ----------
        serial_number : str OR None
            Serial number of the connected device. A device matches if its serial number
            contains this string or is contained in it. If ``None``, the first connected
            device is used on the ``"dll"`` backend. The ``"usb"`` backend requires a serial
            number or ``device`` if several devices are attached. To read the serial numbers,
            the ``"usb"`` backend opens each candidate briefly. A device whose serial number
            cannot be read (another process holds it, or its SD card is not ready) never
            matches a ``serial_number``, but it can be chosen with ``device``.
        wav_um : float
            Wavelength of operation in microns. Defaults to 1 um.
        resolution : (int, int) OR None
            SLM resolution as ``(width, height)``. If ``None``, the ``"usb"`` backend reads it
            from the controller (1272x1024 or 792x600) and a value that contradicts the
            controller raises. The ``"dll"`` backend cannot read it and uses ``(1272, 1024)``,
            the LCOS-SLM X15213-02.
        pitch_um : float OR (float, float)
            Pixel pitch in microns. Defaults to 12.5 micron square pixels.
        verbose : None
            Ignored, with a warning. Use :func:`slmsuite.configure_logging()`
            to see the progress of initialization.
        backend : str OR None
            ``"dll"`` or ``"usb"``. If ``None``, ``"dll"`` on Windows and ``"usb"`` on other
            platforms. There is no fallback from one backend to the other.
        buffer_slots : tuple of int
            One or more distinct frame memory slots that :meth:`set_phase` writes by default.
            It writes the buffer slot after the displayed one, wrapping around, or the first
            buffer slot if the displayed slot is not in this tuple. ``(0, 1)`` (the default) is a
            double buffer, ``range(n)`` writes ``n`` slots in turn, and ``(0,)`` rewrites slot 0
            in place, which can tear (see :class:`.Hamamatsu`).
        device : (int, int) OR None
            ``"usb"`` backend only. Choose the device at this USB ``(bus, address)``, as listed
            by :meth:`info`.
        **kwargs
            Passed to :class:`.SLM`, for instance ``name`` and ``settle_time_s``. The default
            :attr:`name` is ``"Hamamatsu"``.

        Raises
        ------
        ValueError
            If ``backend`` is unknown, ``device`` is given with ``"dll"``, ``resolution``
            contradicts the device, or ``buffer_slots`` is empty, has duplicates or has a slot
            outside the frame memory.
        ImportError
            If the DLLs (``"dll"``) or pyusb (``"usb"``) are not available.
        RuntimeError
            If no device is found, ``serial_number`` or ``device`` matches no device or
            several (the ``"usb"`` message lists the serial numbers that were found), several
            devices are attached and neither is given (``"usb"``), the device
            is in DVI mode (``"usb"``), or the device cannot be opened. The ``"usb"`` message
            names the cause, such as ``usb-storage`` holding the device, missing permissions,
            or a missing libusb. See the Linux setup in
            :mod:`slmsuite.hardware.slms.hamamatsu`.
        """
        if backend is None:
            backend = "dll" if sys.platform == "win32" else "usb"
        if backend not in _BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}. Choose 'dll' or 'usb'.")
        if device is not None and backend != "usb":
            raise ValueError("device is only supported by the 'usb' backend.")
        if verbose is not None:
            warnings.warn(
                "verbose is ignored; set the log level with slmsuite.configure_logging()."
            )
        self.backend = backend
        self.serial_number = None
        self._slot_cache = {}
        self._scratch = None
        if backend == "dll":
            self._driver = _HamamatsuDLLDriver(
                serial_number, (1272, 1024) if resolution is None else resolution
            )
        else:
            self._driver = _HamamatsuUSBDriver(serial_number, device)
        self._driver.open()
        try:
            self.serial_number = self._driver.serial_number
            self.board_id = getattr(self._driver, "board_id", None)
            (width, height) = self._driver.resolution
            if resolution is not None and tuple(resolution) != (width, height):
                raise ValueError(
                    f"Invalid resolution {tuple(resolution)}, the device is {(width, height)}."
                )
            self.buffer_slots = tuple(operator.index(slot) for slot in buffer_slots)
            if (
                not self.buffer_slots
                or len(set(self.buffer_slots)) < len(self.buffer_slots)
                or not all(0 <= slot < self._driver.slots for slot in self.buffer_slots)
            ):
                raise ValueError(
                    f"Invalid buffer_slots {self.buffer_slots}, expected one or more distinct "
                    f"slots in 0..{self._driver.slots - 1}."
                )
            # Use the superclass to construct the other variables.
            super().__init__(
                resolution=(width, height),
                bitdepth=8,  # SDK only supports 8-bit, so we're hardcoding.
                wav_um=wav_um,
                pitch_um=pitch_um,
                **kwargs,
            )
            # Zero the display using the superclass `set_phase()` function.
            self.set_phase(None)
        except BaseException:
            self.close()
            raise

    def _set_phase_hw(self, display, slot_number=None):
        r"""
        Write a frame to frame memory and display it.

        See :meth:`SLM._set_phase_hw` for the base class documentation.

        Parameters
        ----------
        display
            Integer data to display on the SLM. See :meth:`.SLM._set_phase_hw`.
        slot_number : int OR None
            Frame memory slot to write and display. This can be passed as a ``**kwargs``
            argument to :meth:`set_phase()`. By default, the buffer slot after the displayed
            one is written (wrapping around, or the first buffer slot if the displayed slot is
            not in :attr:`buffer_slots`), which avoids tearing if there are at least two buffer
            slots. If a slot is given and it is the displayed one, the panel can show a partly
            updated frame during the write.
        """
        driver = self._get_driver()
        if slot_number is None:
            displayed = driver.displayed_slot()
            slots = self.buffer_slots
            if displayed in slots:
                slot_number = slots[(slots.index(displayed) + 1) % len(slots)]
            else:
                slot_number = slots[0]
        else:
            slot_number = self._check_slot(driver, slot_number)
        self._write_frame(slot_number, as_numpy(display))  # The driver needs host memory.
        driver.display_slot(slot_number)

    def _write_frame(self, slot, frame):
        """
        Write a frame to a slot and cache it, reusing the array of an earlier cache entry.

        The entry is dropped first, so a write that fails partway leaves no stale frame.
        """
        cached = self._slot_cache.pop(slot, None)
        self._get_driver().write_slot(frame, slot)
        if cached is None or cached.shape != frame.shape:
            cached = frame.copy()
        else:
            np.copyto(cached, frame)
        self._slot_cache[slot] = cached

    @staticmethod
    def _check_slot(driver, slot_number):
        """The slot as an int, or a ValueError if it is outside the frame memory."""
        slot_number = operator.index(slot_number)
        if not 0 <= slot_number < driver.slots:
            raise ValueError(f"Invalid slot {slot_number}, expected 0..{driver.slots - 1}.")
        return slot_number

    def _get_driver(self):
        """The driver, or a RuntimeError if the SLM is closed."""
        driver = getattr(self, "_driver", None)
        if driver is None:
            raise RuntimeError("Failed to access the Hamamatsu SLM: it is closed.")
        return driver

    def preload(self, phase, slot_number, phase_correct=None):
        """
        Write a frame to a slot of the frame memory without displaying it.

        The frame is converted exactly as :meth:`set_phase` converts it. Show it later with
        :meth:`set_slot_number`. Neither the display nor :attr:`phase` and :attr:`display` change.
        The instance keeps the frame, so a later :meth:`set_slot_number` needs no readback.
        This method is not safe to call while another thread calls :meth:`set_phase`.

        Parameters
        ----------
        phase : numpy.ndarray OR cupy.ndarray OR None
            Phase in radians, or ``uint8`` data to write directly. See :meth:`set_phase`.
        slot_number : int
            The slot to write. It must not be one of :attr:`buffer_slots` or the displayed slot,
            because the default writes of :meth:`set_phase` overwrite the former and the panel
            would show a partly updated frame for the latter.
        phase_correct : bool OR None
            Whether to add wavefront correction. See :meth:`set_phase`.

        Raises
        ------
        ValueError
            If the slot is outside the frame memory, in :attr:`buffer_slots`, or displayed.
            Nothing is written.
        """
        driver = self._get_driver()
        slot_number = self._check_slot(driver, slot_number)
        if slot_number in self.buffer_slots:
            raise ValueError(
                f"Invalid slot {slot_number}: it is one of the buffer slots {self.buffer_slots}."
            )
        # the DLL driver tracks the displayed slot on the host and set_phase(None) in the
        # constructor sets it, so it is never None here for a whole-slot display
        if slot_number == driver.displayed_slot():
            raise ValueError(f"Invalid slot {slot_number}: it is the displayed slot.")
        (phase_state, display_state) = (self.phase, self.display)
        if self._scratch is None:
            self._scratch = (self.xp.empty_like(phase_state), self.xp.empty_like(display_state))
        (self.phase, self.display) = self._scratch
        try:
            frame = as_numpy(self._set_phase_sw(phase, phase_correct))
        finally:
            (self.phase, self.display) = (phase_state, display_state)
        self._write_frame(slot_number, frame)

    def set_slot_number(self, slot_number=0):
        r"""
        Display the frame stored in a slot of the frame memory.

        :attr:`display` becomes the frame of the slot. :attr:`phase` becomes the phase that this
        frame realizes, wrapped to [0, 2 pi). It is the quantized phase that was shown, so it
        can differ from the phase that was requested by up to one grayscale level, and it
        contains the wavefront correction if that was applied. It comes from the table of
        :meth:`.SLM._gray2phase`, which can differ by one grayscale level from the phase that
        :meth:`set_phase` stores for the same ``uint8`` frame.
        A slot that this instance wrote with :meth:`preload` or :meth:`set_phase` is cached, and
        the switch needs no readback (about a millisecond on the USB backend). Any other slot is
        read back once, which takes about 80 ms on the USB backend, and is cached. On the
        ``"dll"`` backend, the readback uses ``Check_FMem_Slot``, which is untested on hardware.
        If it fails, a warning is logged, the slot is still displayed, and :attr:`phase` and
        :attr:`display` stay unchanged and no longer describe the display. On the ``"usb"``
        backend, a failed readback raises. A frame of an
        earlier session is therefore shown correctly, as long as the device has not lost power.
        The cache is trusted until :meth:`close`, so the displayed frame and :attr:`display` are
        wrong if anything else wrote the slot since, such as the vendor software, another
        process or a second instance.

        Parameters
        ----------
        slot_number : int
            The number of the frame memory slot. Defaults to 0.

        Raises
        ------
        ValueError
            If the slot is outside the frame memory.
        """
        driver = self._get_driver()
        slot_number = self._check_slot(driver, slot_number)
        frame = self._slot_cache.get(slot_number)
        if frame is None:
            logger.info("Reading slot %d back from the Hamamatsu SLM (cache miss).", slot_number)
            try:
                frame = driver.read_slot(slot_number)
            except RuntimeError as error:
                if self.backend != "dll":
                    raise
                logger.warning(
                    "Could not read slot %d back (%s). Switching the display without updating "
                    "phase and display.",
                    slot_number,
                    error,
                )
                driver.display_slot(slot_number)
                return
            self._slot_cache[slot_number] = frame
        driver.display_slot(slot_number)
        xp = self.xp
        xp.copyto(self.display, as_backend(frame, xp))
        table = self._gray2phase(xp.arange(self.bitresolution))
        xp.copyto(self.phase, table[self.display])
        if self.viewer is not None:
            self.viewer.render(self._viewer_frame)

    def get_display(self):
        r"""
        Reads the current displayed pattern from the SLM.

        Returns
        -------
        numpy.ndarray
            ``uint8`` array of shape :attr:`shape`.

        Raises
        ------
        RuntimeError
            On the ``"usb"`` backend, if the display address does not point at the start of a
            slot.
        """
        return self._get_driver().read_display()

    def close(self) -> None:
        """
        Closes the connection to the SLM device. Safe to call repeatedly, and on a failed
        ``__init__``.
        """
        driver = getattr(self, "_driver", None)
        self._driver = None
        self._slot_cache = {}
        self._scratch = None
        if driver is not None:
            driver.close()

    def get_temperature(self):
        r"""
        Reads the temperature of the LCOS-SLM head and controller.

        Returns
        -------
        (head_temperature, controller_temperature) : (float, float)
            The temperatures of the SLM's head and controller in degrees Celsius.
        """
        return self._get_driver().temperature()

    def get_led_status(self):
        r"""
        Checks the lighting status of the LED.

        Returns
        -------
        int
            The raw LED status value of the controller. On the ``"usb"`` backend this is
            the 16-bit register word.
        """
        return self._get_driver().led_status()

    def get_io_status(self):
        r"""
        Reads the IO status register.

        Returns
        -------
        int
            The raw IO status value of the controller. On the ``"usb"`` backend this is the
            16-bit register word.
        """
        return self._get_driver().io_status()

    @staticmethod
    def info(verbose=True, backend=None):
        r"""
        List the attached controllers and their serial numbers.

        Each device is opened briefly to read its serial number, so a device that another
        process or instance holds, or whose SD card is not ready, is listed with serial
        ``None``. Nothing is raised for these devices.

        Parameters
        ----------
        verbose : bool
            Whether to print one line per device.
        backend : str OR None
            ``"usb"``, or ``None`` for the platform default. See :class:`.Hamamatsu`.

        Returns
        -------
        list of (int, int, str OR None)
            The USB bus, address and serial number of each device. Pass the first two as
            ``device`` to the constructor.

        Raises
        ------
        NotImplementedError
            If the backend is ``"dll"``.
        ValueError
            If ``backend`` is unknown.
        ImportError
            If pyusb is not installed.
        RuntimeError
            If libusb is missing.
        """
        if backend is None:
            backend = "dll" if sys.platform == "win32" else "usb"
        if backend not in _BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}. Choose 'dll' or 'usb'.")
        driver_class = _HamamatsuDLLDriver if backend == "dll" else _HamamatsuUSBDriver
        return driver_class.list_devices(verbose)
