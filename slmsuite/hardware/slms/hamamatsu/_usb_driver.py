"""
USB driver for the Hamamatsu LCOS-SLM X15213, without the vendor DLL.

The controller is a USB mass-storage device (0661:5101) that accepts vendor SCSI commands over
bulk-only transport. This module talks to it through ``pyusb``. It provides three layers.
:class:`_BulkOnlyTransport` frames commands and recovers from errors. :class:`_Controller`
reads registers, frame memory and the SD card and switches the displayed slot. Its writes go to
frame memory and to the two display-address register words, and no other write is exposed.
:class:`_HamamatsuUSBDriver` opens one controller and exposes the interface that
:class:`.Hamamatsu` shares with the DLL driver. It is selected with ``backend="usb"``.

Linux setup
~~~~~~~~~~~
The driver needs ``libusb-1.0`` (a system package) and ``pyusb``. ``pyusb`` is part of the
``slms`` extra:

.. code-block:: console

    pip install -e ".[slms]"

Or install ``pyusb`` alone with ``pip install pyusb``.

The SLM must be in USB (trigger) mode. Switch modes with Hamamatsu's Windows software. The
driver refuses to open an SLM in DVI mode. Use :class:`.ScreenMirrored` for DVI.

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
The driver never writes the controller's SD card, never reboots the controller, never changes
the mode, and never touches the fan. It writes only frame memory, which is volatile and lost at
power-off, and the two display-address register words.

Testing
~~~~~~~
Tests against a real controller are skipped unless enabled:

.. code-block:: console

    SLMSUITE_TEST_HAMAMATSU_USB=1 pytest tests/hardware -k Hardware
"""

import errno
import operator
import struct
import threading
from typing import NamedTuple, NoReturn

import numpy as np

from slmsuite._logging import make_logger

try:
    import usb.core
    import usb.util
except ImportError:
    usb = None

logger = make_logger(__name__)

VENDOR_ID = 0x0661
PRODUCT_ID = 0x5101
EP_OUT = 0x01
EP_IN = 0x81
BLOCK_SIZE = 512
CBW_SIGNATURE = b"USBC"
CSW_SIGNATURE = b"USBS"
CSW_SIZE = 13
CDB_SIZE = 10
CDB_READ = 0xC0
CDB_WRITE = 0xC1
COMMAND_TIMEOUT_MS = 2000
STATUS_PASSED = 0
STATUS_FAILED = 1
TAG_MASK = 0xFFFFFFFF
SPACE_VERSION = 1
SPACE_REGISTER = 2
SPACE_DDR = 4
SPACE_SD = 5
REG_DISPLAY_ADDRESS = 0x44
WORD_DISPLAY_LOW = REG_DISPLAY_ADDRESS * 4
WORD_DISPLAY_HIGH = WORD_DISPLAY_LOW + 2
WRITABLE_WORDS = (WORD_DISPLAY_LOW, WORD_DISPLAY_HIGH)
WORD_GEOMETRY = 0x13C
WORD_MODE = 0x128
MODE_USB_BIT = 0x10
WORD_SD_STATUS = 0x242
SD_SERIAL_SECTOR = 0x5000
WORD_HEAD_TEMPERATURE = 0x22C
WORD_CONTROLLER_TEMPERATURE = 0x234
WORD_LED = 0x3F4
WORD_IO = 0x3EC


def _cdb(op, space, addr=0, nblocks=1):
    """
    Pack a 10-byte vendor command descriptor block.

    Parameters
    ----------
    op : int
        ``0xC0`` to read, ``0xC1`` to write.
    space : int
        Address space: 1 version, 2 register word, 4 DDR, 5 SD card (read only).
    addr : int
        Address within the space.
    nblocks : int
        Number of 512-byte blocks to transfer.

    Returns
    -------
    bytes
        The CDB, big-endian.
    """
    return struct.pack(">BBIBHB", op, space, addr, 0, nblocks, 0)


class _BulkOnlyTransport:
    """
    USB bulk-only transport (CBW, data, CSW) over an already claimed pyusb device.

    The caller claims interface 0 before constructing this object. :meth:`close` releases it.
    A lock serialises each command cycle, so several threads can share one transport.
    Errors follow the bulk-only recovery rules: a stalled data phase clears the halt and
    reads the CSW, while protocol violations and timeouts trigger Reset Recovery. In both
    cases :meth:`command` raises ``RuntimeError``.
    """

    def __init__(self, device, first_tag=1):
        """
        Wrap a pyusb device.

        Parameters
        ----------
        device
            The pyusb device, with interface 0 claimed.
        first_tag : int
            Tag of the first command. The tag increments and wraps at 2**32.
        """
        self._device = device
        self._tag = first_tag & TAG_MASK
        self._lock = threading.Lock()
        self._closed = False

    def command(self, cdb, data_in=0, data_out=None):
        """
        Run one command cycle.

        Parameters
        ----------
        cdb : bytes
            The command descriptor block, at most 16 bytes.
        data_in : int
            Number of bytes to read in the data phase.
        data_out : bytes, optional
            Bytes to send in the data phase. Mutually exclusive with ``data_in``.

        Returns
        -------
        bytes
            The data read, empty for a write.

        Raises
        ------
        ValueError
            If both ``data_in`` and ``data_out`` are given.
        RuntimeError
            If the transport is closed, the command fails, or the transfer is short.
        """
        if data_in and data_out is not None:
            raise ValueError("A command takes either data_in or data_out, not both.")
        with self._lock:
            if self._closed:
                raise RuntimeError("Failed to send command: the transport is closed.")
            return self._cycle(cdb, data_in, data_out)

    def _cycle(self, cdb, data_in, data_out):
        """Send the CBW, run the data phase and check the CSW. Hold the lock."""
        tag = self._tag
        self._tag = (tag + 1) & TAG_MASK
        outgoing = data_out is not None
        length = len(data_out) if outgoing else data_in
        endpoint = EP_OUT if outgoing else EP_IN
        flags = 0x80 if data_in else 0x00
        cbw = struct.pack("<4sIIBBB", CBW_SIGNATURE, tag, length, flags, 0, len(cdb))
        cbw += cdb.ljust(16, b"\0")
        data_timeout = COMMAND_TIMEOUT_MS + -(-length // BLOCK_SIZE)
        data = b""
        stalled = False
        try:
            sent = self._device.write(EP_OUT, cbw, COMMAND_TIMEOUT_MS)
        except usb.core.USBTimeoutError as error:
            self._reset(f"Failed to send command: timeout ({error})")
        except usb.core.USBError as error:
            self._reset(f"Failed to send command: {error}")
        if sent != len(cbw):
            self._reset(f"Failed to send command: wrote {sent} of {len(cbw)} bytes")
        try:
            if outgoing and length:
                sent = self._device.write(EP_OUT, data_out, data_timeout)
                if sent != length:
                    self._reset(f"Failed to transfer data: wrote {sent} of {length} bytes")
            elif data_in:
                data = bytes(self._device.read(EP_IN, data_in, data_timeout))
        except usb.core.USBTimeoutError as error:
            self._reset(f"Failed to transfer data: timeout ({error})")
        except usb.core.USBError as error:
            logger.warning("Data phase stalled on endpoint 0x%02X: %s", endpoint, error)
            stalled = True
            self._clear_halt(endpoint)
        (signature, csw_tag, _residue, status) = self._read_csw()
        if signature != CSW_SIGNATURE or csw_tag != tag:
            self._reset(
                f"Failed to read status: invalid CSW (signature {signature!r}, tag {csw_tag})"
            )
        if status == STATUS_FAILED:
            raise RuntimeError("Failed to run command: device returned status 1 (command failed).")
        if status != STATUS_PASSED:
            self._reset(f"Failed to run command: device returned status {status} (phase error)")
        if stalled:
            raise RuntimeError("Failed to transfer data: the data phase stalled.")
        # the residue equals the requested length even on success, so it is not checked
        if len(data) != (0 if outgoing else data_in):
            raise RuntimeError(
                f"Failed to read data: short read, got {len(data)} of {data_in} bytes."
            )
        return data

    def _read_csw(self):
        """Read and unpack the CSW, retrying once after a stall."""
        try:
            try:
                raw = bytes(self._device.read(EP_IN, CSW_SIZE, COMMAND_TIMEOUT_MS))
            except usb.core.USBTimeoutError:
                raise
            except usb.core.USBError:
                self._clear_halt(EP_IN)
                raw = bytes(self._device.read(EP_IN, CSW_SIZE, COMMAND_TIMEOUT_MS))
        except usb.core.USBError as error:
            self._reset(f"Failed to read status: {error}")
        if len(raw) != CSW_SIZE:
            self._reset(f"Failed to read status: CSW has {len(raw)} bytes")
        return struct.unpack("<4sIIB", raw)

    def _clear_halt(self, endpoint):
        """Clear a halt condition, tolerating a failure of the clear itself."""
        try:
            self._device.clear_halt(endpoint)
        except usb.core.USBError as error:
            logger.warning("Failed to clear halt on endpoint 0x%02X: %s", endpoint, error)

    def _reset(self, message: str) -> NoReturn:
        """Run bulk-only Reset Recovery, then raise ``RuntimeError(message)``."""
        logger.warning("%s. Resetting the interface.", message)
        try:
            self._device.ctrl_transfer(0x21, 0xFF, 0, 0, None)
        except usb.core.USBError as error:
            logger.warning("Reset Recovery failed: %s", error)
        self._clear_halt(EP_IN)
        self._clear_halt(EP_OUT)
        raise RuntimeError(message)

    def close(self):
        """Release interface 0 and the device resources. Safe to call repeatedly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for release in (
                lambda: usb.util.release_interface(self._device, 0),
                lambda: usb.util.dispose_resources(self._device),
            ):
                try:
                    release()
                except usb.core.USBError as error:
                    logger.warning("Failed to release the USB device: %s", error)


class _Geometry(NamedTuple):
    """Panel size and frame memory layout. Rows are padded to ``row_bytes`` in each slot."""

    width: int
    height: int
    row_bytes: int
    stride: int
    slots: int


GEOMETRY_792 = _Geometry(792, 600, 800, 480256, 2235)
GEOMETRY_1272 = _Geometry(1272, 1024, 1280, 1310720, 819)


class _Controller:
    """
    Register, frame memory and SD card access for the X15213 controller.

    Writes are restricted to whole 512-byte blocks of frame memory and to the register words
    that hold the displayed address (0x110 and 0x112). There is no method that writes the SD
    card, MemCont or any other register.
    """

    def __init__(self, transport):
        """
        Wrap a transport.

        Parameters
        ----------
        transport : _BulkOnlyTransport
            Transport to a claimed device.
        """
        self._transport = transport
        self._geometry = None
        self._pad = None
        self._pad_lock = threading.Lock()

    def version(self):
        """Read the firmware version block (512 bytes, as sent by the device)."""
        return self._transport.command(_cdb(CDB_READ, SPACE_VERSION), data_in=BLOCK_SIZE)

    def read_word(self, address):
        """
        Read the 16-bit register word at a byte address.

        Parameters
        ----------
        address : int
            Byte address of the word.

        Returns
        -------
        int
            The word, big-endian in the first two bytes of the reply.
        """
        cdb = _cdb(CDB_READ, SPACE_REGISTER, address)
        return int.from_bytes(self._transport.command(cdb, data_in=BLOCK_SIZE)[:2], "big")

    def write_word(self, address, value):
        """
        Write a 16-bit word to a display-address register.

        Parameters
        ----------
        address : int
            Byte address. Only 0x110 and 0x112 are accepted.
        value : int
            Value in 0..0xFFFF.

        Raises
        ------
        ValueError
            If the address is not allowed or the value is out of range. Nothing is sent.
        """
        (address, value) = (operator.index(address), operator.index(value))
        if address not in WRITABLE_WORDS:
            raise ValueError(f"Refusing to write register address 0x{address:X}.")
        if not 0 <= value <= 0xFFFF:
            raise ValueError(f"Register value {value} is outside 0..0xFFFF.")
        self._transport.command(
            _cdb(CDB_WRITE, SPACE_REGISTER, address),
            data_out=value.to_bytes(2, "big") + bytes(BLOCK_SIZE - 2),
        )

    def read_register(self, register):
        """Read the 32-bit register ``register``: ``W(r*4+2) << 16 | W(r*4)``."""
        return self.read_word(register * 4 + 2) << 16 | self.read_word(register * 4)

    def read_ddr(self, address, length):
        """
        Read frame memory in one command.

        Parameters
        ----------
        address : int
            Byte address.
        length : int
            Number of bytes, a multiple of 512.

        Returns
        -------
        bytes
            The data.
        """
        self._check_range(address, length)
        cdb = _cdb(CDB_READ, SPACE_DDR, address, length // BLOCK_SIZE)
        return self._transport.command(cdb, data_in=length)

    def write_ddr(self, address, data):
        """
        Write frame memory in one command.

        Parameters
        ----------
        address : int
            Byte address.
        data : bytes
            The data, a multiple of 512 bytes long.
        """
        self._check_range(address, len(data))
        cdb = _cdb(CDB_WRITE, SPACE_DDR, address, len(data) // BLOCK_SIZE)
        self._transport.command(cdb, data_out=data)

    def read_sd(self, sector):
        """Read one 512-byte sector of the SD card."""
        return self._transport.command(_cdb(CDB_READ, SPACE_SD, sector), data_in=BLOCK_SIZE)

    def serial_number(self):
        """
        Read the head serial number from the SD card.

        Returns
        -------
        str OR None
            The NUL-terminated ASCII string in SD sector 0x5000, or None if the SD card is not
            ready (it is ready only when the low nibble of register word 0x242 is 1) or the sector is empty.
        """
        if self.read_word(WORD_SD_STATUS) & 0xF != 1:
            return None
        raw = self.read_sd(SD_SERIAL_SECTOR).split(b"\0", 1)[0]
        return raw.decode("ascii", errors="replace").strip() or None

    def geometry(self):
        """
        Panel geometry, selected by the low word of register 0x4F and cached.

        Returns
        -------
        _Geometry
            792x600 if the word is 0, else 1272x1024.
        """
        if self._geometry is None:
            self._geometry = GEOMETRY_792 if self.read_word(WORD_GEOMETRY) == 0 else GEOMETRY_1272
        return self._geometry

    def is_usb_mode(self):
        """Whether the controller shows USB frame memory (True) or the DVI input (False)."""
        return bool(self.read_word(WORD_MODE) & MODE_USB_BIT)

    def _check_range(self, address, length):
        """Raise ValueError unless a block-aligned transfer lies inside frame memory."""
        if length <= 0 or length % BLOCK_SIZE:
            raise ValueError(f"Invalid length {length}, expected a multiple of {BLOCK_SIZE}.")
        geometry = self.geometry()
        if address < 0 or address + length > geometry.slots * geometry.stride:
            raise ValueError(f"Transfer of {length} bytes at {address} leaves frame memory.")

    def _slot_address(self, slot):
        """Byte address of a slot in frame memory."""
        geometry = self.geometry()
        slot = operator.index(slot)
        if not 0 <= slot < geometry.slots:
            raise ValueError(f"Invalid slot {slot}, expected 0..{geometry.slots - 1}.")
        return slot * geometry.stride

    def write_slot(self, slot, frame):
        """
        Write an 8-bit frame to a slot, padding each row with zeros.

        Parameters
        ----------
        slot : int
            Slot number.
        frame : numpy.ndarray
            ``uint8`` array of shape ``(height, width)``.
        """
        address = self._slot_address(slot)
        geometry = self.geometry()
        if frame.shape != (geometry.height, geometry.width):
            raise ValueError(
                f"Invalid shape {frame.shape}, expected {geometry.height, geometry.width}."
            )
        if frame.dtype != np.uint8:
            raise ValueError(f"Invalid dtype {frame.dtype}, expected uint8.")
        with self._pad_lock:
            if self._pad is None:
                self._pad = np.zeros(geometry.stride, dtype=np.uint8)
            rows = self._pad[: geometry.height * geometry.row_bytes].reshape(geometry.height, -1)
            rows[:, : geometry.width] = frame
            # pyusb converts other buffer types element by element, which is slow
            self.write_ddr(address, self._pad.tobytes())

    def read_slot(self, slot):
        """Read a slot as a ``uint8`` array of shape ``(height, width)``, without the padding."""
        address = self._slot_address(slot)
        geometry = self.geometry()
        raw = self.read_ddr(address, geometry.stride)[: geometry.height * geometry.row_bytes]
        rows = np.frombuffer(raw, dtype=np.uint8).reshape(geometry.height, geometry.row_bytes)
        return rows[:, : geometry.width].copy()

    def display_slot(self, slot):
        """Display a slot by writing its word address, low word first, then high word."""
        address = self._slot_address(slot) // 2
        if self.geometry() is GEOMETRY_792:
            logger.warning("Slot switching is untested on the 792x600 head.")
        self.write_word(WORD_DISPLAY_LOW, address & 0xFFFF)
        self.write_word(WORD_DISPLAY_HIGH, address >> 16)

    def displayed_slot(self):
        """The displayed slot, or None if register 0x44 does not point at the start of a slot."""
        (slot, remainder) = divmod(
            self.read_register(REG_DISPLAY_ADDRESS) * 2, self.geometry().stride
        )
        return None if remainder or slot >= self.geometry().slots else slot


def _access_denied(error):
    """Whether a pyusb error is EACCES, which means missing permissions on the device node."""
    return getattr(error, "errno", None) == errno.EACCES


def _find_devices():
    """List the attached controllers, as unopened pyusb devices."""
    if usb is None:
        raise ImportError(
            "The Hamamatsu USB backend requires pyusb. Install it with `pip install pyusb` or "
            '`pip install -e ".[slms]"`.'
        )
    try:
        return list(usb.core.find(find_all=True, idVendor=VENDOR_ID, idProduct=PRODUCT_ID))
    except usb.core.NoBackendError as error:
        raise RuntimeError("No USB backend found. Install libusb-1.0.") from error


def _claim(device):
    """
    Check that usb-storage has not claimed a device, configure it if needed, and claim it.

    Returns
    -------
    pyusb device
        The device, with interface 0 claimed. Release it with :meth:`_BulkOnlyTransport.close`.

    Raises
    ------
    RuntimeError
        If usb-storage is bound to the device, the user lacks permission, the interface is
        in use, or another USB error occurs. The device is disposed of in each case.
    """
    try:
        if device.is_kernel_driver_active(0):
            raise RuntimeError(
                "The kernel driver usb-storage is bound to the Hamamatsu SLM. Tell it to ignore "
                f"the device with the module option usb-storage quirks={VENDOR_ID:04x}:"
                f"{PRODUCT_ID:04x}:i (merged with any existing quirks), reload the usb_storage "
                "module or write the option to /sys/module/usb_storage/parameters/quirks, "
                "then replug the device."
            )
        try:
            device.get_active_configuration()
        except usb.core.USBError as error:
            if _access_denied(error):
                raise
            device.set_configuration()
        try:
            usb.util.claim_interface(device, 0)
        except usb.core.USBError as error:
            if _access_denied(error):
                raise
            raise RuntimeError(
                f"Failed to claim the Hamamatsu SLM: {error}. It may be in use by another process."
            ) from error
    except BaseException as error:
        try:
            usb.util.dispose_resources(device)
        except Exception:
            logger.warning("Failed to release the USB device.", exc_info=True)
        if isinstance(error, usb.core.USBError):
            if _access_denied(error):
                raise RuntimeError(
                    f"No permission to open the Hamamatsu SLM at /dev/bus/usb/"
                    f"{device.bus:03d}/{device.address:03d}. Install a udev rule that grants "
                    f"your user access to {VENDOR_ID:04x}:{PRODUCT_ID:04x}, then replug the "
                    "device."
                ) from error
            raise RuntimeError(f"Failed to open the Hamamatsu SLM: {error}") from error
        raise
    return device


def _probe_serial(device):
    """
    Open a device briefly to read its serial number, then release it.

    Returns
    -------
    str OR None
        The serial number, or None if the device is busy, unreadable or has no SD card ready.
        Nothing is raised for these.
    """
    try:
        transport = _BulkOnlyTransport(_claim(device))
    except (RuntimeError, usb.core.USBError) as error:
        logger.debug("Could not open the Hamamatsu SLM to read its serial number: %s", error)
        return None
    try:
        return _Controller(transport).serial_number()
    except (RuntimeError, usb.core.USBError) as error:
        logger.debug("Could not read the serial number of the Hamamatsu SLM: %s", error)
        return None
    finally:
        transport.close()


def _serials_match(requested, found):
    """Whether either serial number contains the other, like :class:`.Hamamatsu`."""
    return bool(found) and (requested in found or found in requested)


def _describe(devices, serials):
    """List devices and serial numbers for an error message."""
    return "; ".join(
        f"bus {device.bus} address {device.address}: {serial or 'serial unreadable (busy or no SD card)'}"
        for (device, serial) in zip(devices, serials, strict=True)
    )


def _open_device(serial_number=None, device=None):
    """
    Find a controller, check that usb-storage has not claimed it, and claim it.

    Parameters
    ----------
    serial_number : str OR None
        Pick the device whose serial number contains this string or is contained in it.
    device : (int, int) OR None
        Pick the device at this USB ``(bus, address)``.

    Returns
    -------
    pyusb device
        The device, with interface 0 claimed. Release it with :meth:`_BulkOnlyTransport.close`.

    Raises
    ------
    ImportError
        If pyusb is not installed.
    RuntimeError
        If libusb is missing, no device or no unique device is found, usb-storage is bound to
        the device, the user lacks permission, the interface is in use, or another USB error
        occurs.
    """
    devices = _find_devices()
    if device is not None:
        (bus, address) = device
        devices = [dev for dev in devices if (dev.bus, dev.address) == (bus, address)]
        if not devices:
            raise RuntimeError(f"No Hamamatsu SLM found at USB bus {bus} address {address}.")
    if not devices:
        raise RuntimeError(
            f"No Hamamatsu SLM found ({VENDOR_ID:04x}:{PRODUCT_ID:04x}). Check the USB cable, "
            "the power and the permissions on the device node."
        )
    if serial_number is None and len(devices) == 1:
        return _claim(devices[0])
    serials = [_probe_serial(dev) for dev in devices]
    found = _describe(devices, serials)
    if serial_number is None:
        raise RuntimeError(
            f"Found {len(devices)} Hamamatsu SLMs ({found}). Pass serial_number or device to "
            "choose one."
        )
    matches = [
        dev
        for (dev, serial) in zip(devices, serials, strict=True)
        if _serials_match(serial_number, serial)
    ]
    if len(matches) != 1:
        problem = "Could not find" if not matches else "Found several matches for"
        raise RuntimeError(f"{problem} '{serial_number}'. Found: {found}.")
    return _claim(matches[0])


class _HamamatsuUSBDriver:
    """
    Private driver for one controller: the open sequence, frame memory and status registers.

    It has the same public methods as ``_HamamatsuDLLDriver``. Constructing it makes no USB
    traffic; :meth:`open` claims the device.

    Attributes
    ----------
    serial_number : str OR None
        Serial number of the opened device, ``None`` if its SD card is not ready.
    resolution : (int, int) OR None
        ``(width, height)`` of the frames, read from the controller by :meth:`open`.
    slots : int OR None
        Number of frame-memory slots, set by :meth:`open`.
    """

    def __init__(self, serial_number=None, device=None):
        self._requested = (serial_number, device)
        self._open = False
        self.serial_number = None
        self.resolution = None
        self.slots = None
        self._transport = None
        self._controller = None

    def open(self):
        """
        Claim the device, check that it is in USB mode, and read its geometry.

        Raises
        ------
        ImportError
            If pyusb is not installed.
        RuntimeError
            If the driver is already open, no unique device is found, usb-storage is bound,
            the user lacks permission, the interface is in use, or the device is in DVI mode.
            The interface is released, except when the driver is already open.
        """
        if self._open:
            raise RuntimeError("Failed to open the Hamamatsu SLM: it is already open.")
        self._transport = _BulkOnlyTransport(_open_device(*self._requested))
        try:
            self._controller = _Controller(self._transport)
            self.serial_number = self._controller.serial_number()
            logger.debug(
                "Firmware version %r.",
                self._controller.version().split(b"\0", 1)[0].decode(errors="replace"),
            )
            if not self._controller.is_usb_mode():
                raise RuntimeError(
                    "The Hamamatsu SLM is in DVI mode. Switch it to USB/trigger mode with "
                    "Hamamatsu's software, or use ScreenMirrored to drive it over DVI."
                )
            geometry = self._controller.geometry()
            self.resolution = (geometry.width, geometry.height)
            self.slots = geometry.slots
            self._open = True
        except BaseException:
            self.close()
            raise

    def _get_controller(self):
        """The controller, or a RuntimeError if the driver is not open."""
        if self._controller is None:
            raise RuntimeError("Failed to access the Hamamatsu SLM: it is closed.")
        return self._controller

    def write_slot(self, display, slot_number):
        """
        Write a frame to a frame-memory slot.

        Parameters
        ----------
        display : numpy.ndarray
            ``uint8`` array of shape ``(height, width)``.
        slot_number : int
            Frame-memory slot to write.
        """
        self._get_controller().write_slot(slot_number, display)

    def read_slot(self, slot_number):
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
        """
        return self._get_controller().read_slot(slot_number)

    def display_slot(self, slot_number):
        """
        Show the frame in a frame-memory slot.

        Parameters
        ----------
        slot_number : int
            Frame-memory slot to display.
        """
        self._get_controller().display_slot(slot_number)

    def displayed_slot(self):
        """
        The displayed slot, read from the controller.

        Returns
        -------
        int OR None
            The slot, or ``None`` if the display does not show the start of a slot.
        """
        return self._get_controller().displayed_slot()

    def read_display(self):
        """
        Read the displayed frame.

        Returns
        -------
        numpy.ndarray
            The frame as a ``uint8`` array of shape ``(height, width)``.

        Raises
        ------
        RuntimeError
            If the display address does not point at the start of a slot.
        """
        slot = self.displayed_slot()
        if slot is None:
            raise RuntimeError("Failed to read the display: it does not show a whole slot.")
        return self.read_slot(slot)

    def temperature(self):
        """
        Read the temperatures of the head and the controller.

        Returns
        -------
        (float, float)
            ``(head_temperature, controller_temperature)`` in degrees Celsius.
        """
        controller = self._get_controller()
        head = controller.read_word(WORD_HEAD_TEMPERATURE) / 256
        electronics = controller.read_word(WORD_CONTROLLER_TEMPERATURE)
        return (head, electronics * 503.975 / 4096 - 273.15)

    def led_status(self):
        """
        Read the LED status register.

        Returns
        -------
        int
            The raw 16-bit register word.
        """
        return self._get_controller().read_word(WORD_LED)

    def io_status(self):
        """
        Read the IO status register.

        Returns
        -------
        int
            The raw 16-bit register word.
        """
        return self._get_controller().read_word(WORD_IO)

    @staticmethod
    def list_devices(verbose=True):
        """
        List the attached controllers and their serial numbers.

        Each device is opened briefly to read its serial number, so a device that another
        process or instance holds, or whose SD card is not ready, is listed with serial
        ``None``. Nothing is raised for these devices.

        Parameters
        ----------
        verbose : bool
            Whether to print one line per device.

        Returns
        -------
        list of (int, int, str OR None)
            The USB bus, address and serial number of each device.

        Raises
        ------
        ImportError
            If pyusb is not installed.
        RuntimeError
            If libusb is missing.
        """
        devices = _find_devices()
        listing = [(dev.bus, dev.address, _probe_serial(dev)) for dev in devices]
        if verbose:
            for bus, address, serial in listing:
                print(f"bus {bus} address {address}: {serial}")
        return listing

    def close(self):
        """Release the USB interface. Safe to call repeatedly, and after a failed ``open``."""
        transport = self._transport
        self._transport = None
        self._controller = None
        self._open = False
        if transport is not None:
            transport.close()
