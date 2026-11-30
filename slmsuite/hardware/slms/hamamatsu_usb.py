"""
Linux USB driver for the Hamamatsu LCOS-SLM X15213, without the vendor DLL.

The controller is a USB mass-storage device (0661:5101) that accepts vendor SCSI commands over
bulk-only transport. This module talks to it through ``pyusb``. It currently provides the
transport layer, :class:`_BulkOnlyTransport`, which frames commands and recovers from errors.
"""

import struct
import threading
from typing import NoReturn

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
