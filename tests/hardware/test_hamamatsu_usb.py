"""
Unit tests for the Hamamatsu USB driver, run against a fake pyusb device.
"""

import logging
import os
import re
import statistics
import struct
import threading
import time
from array import array
from types import SimpleNamespace

import numpy as np
import pytest

from slmsuite.hardware.slms.hamamatsu import Hamamatsu, _usb_driver
from slmsuite.hardware.slms.hamamatsu._usb_driver import (
    _BulkOnlyTransport,
    _cdb,
    _Controller,
    _Geometry,
    _HamamatsuUSBDriver,
)

EP_OUT = 0x01
EP_IN = 0x81
BLOCK = 512


class FakeUSBError(Exception):
    """Stands in for ``usb.core.USBError``."""

    errno = None


class FakeUSBTimeoutError(FakeUSBError):
    """Stands in for ``usb.core.USBTimeoutError``."""


class FakeNoBackendError(Exception):
    """Stands in for ``usb.core.NoBackendError``."""


class FakeDevice:
    """
    A pyusb device that speaks bulk-only transport.

    Every CDB, endpoint call, halt clear and control transfer is recorded. Like the real
    controller, the CSW residue always equals the requested length. Set ``fault`` to inject
    one failure: ``stall_data``, ``stall_csw``, ``stall_csw_twice``, ``timeout_cbw``,
    ``timeout_data``, ``timeout_csw``, ``error_cbw``, ``short_write_cbw``, ``bad_signature``,
    ``bad_tag``, ``status_1``, ``status_2`` or ``short_read``. A stalled endpoint raises on
    every transfer until ``clear_halt`` is called on it.
    """

    def __init__(self, fault=None):
        self.fault = fault
        self.cdbs = []
        self.events = []
        self.written = []
        self.bus = 1
        self.address = 4
        self._queue = []
        self._cbw = None
        self._expect_data = False
        self._csw_stalls = 0
        self._halted = set()

    @staticmethod
    def pattern(length):
        """The bytes returned for a read of ``length`` bytes."""
        return bytes(i % 251 for i in range(length))

    def serve(self, cdb, length):
        """The bytes returned for a read command. Subclasses override this."""
        return self.pattern(length)

    def accept(self, cdb, data):
        """Handle the data phase of a write command. Subclasses override this."""

    def _timeout(self, when):
        if self.fault == f"timeout_{when}":
            raise FakeUSBTimeoutError("timed out")

    def _csw(self):
        (sig, tag, length) = (b"USBS", self._cbw["tag"], self._cbw["length"])
        status = {"status_1": 1, "status_2": 2}.get(self.fault, 0)
        if self.fault == "bad_signature":
            sig = b"XXXX"
        if self.fault == "bad_tag":
            tag += 1
        return struct.pack("<4sIIB", sig, tag, length, status)

    def write(self, endpoint, data, timeout=None):
        """Accept a CBW, or the data phase that follows a write command."""
        self.events.append(("write", endpoint, len(data), timeout))
        assert isinstance(data, (bytes, array)), "pyusb converts other buffers slowly"
        self._check_halt(endpoint)
        if self._expect_data:
            self._timeout("data")
            if self.fault == "stall_data":
                self._expect_data = False
                self._queue = [self._csw()]
                self._halted.add(endpoint)
                raise FakeUSBError("stall")
            self.written.append(bytes(data))
            self.accept(self.cdbs[-1], bytes(data))
            self._expect_data = False
            self._queue = [self._csw()]
            return len(data)
        self._timeout("cbw")
        if self.fault == "error_cbw":
            raise FakeUSBError("pipe error")
        (sig, tag, length, flags, _lun, cb_length) = struct.unpack("<4sIIBBB", bytes(data[:15]))
        assert sig == b"USBC"
        assert cb_length == 10
        self.cdbs.append(bytes(data[15 : 15 + cb_length]))
        self._cbw = {"tag": tag, "length": length, "flags": flags, "raw": bytes(data)}
        self.last_cbw = bytes(data)
        sent = len(data) - 1 if self.fault == "short_write_cbw" else len(data)
        if length and flags == 0x00:
            self._expect_data = True
            return sent
        self._queue = ([self.serve(self.cdbs[-1], length)] if length else []) + [self._csw()]
        return sent

    def read(self, endpoint, length, timeout=None):
        """Serve the data phase, then the CSW."""
        self.events.append(("read", endpoint, length, timeout))
        self._check_halt(endpoint)
        if length == 13:
            self._timeout("csw")
            limit = {"stall_csw": 1, "stall_csw_twice": 2}.get(self.fault, 0)
            if self._csw_stalls < limit:
                self._csw_stalls += 1
                self._halted.add(endpoint)
                raise FakeUSBError("stall")
            if self.fault == "stall_data" and len(self._queue) > 1:
                self._queue = self._queue[-1:]
        else:
            self._timeout("data")
            if self.fault == "stall_data":
                self._halted.add(endpoint)
                raise FakeUSBError("stall")
        item = self._queue.pop(0)
        if self.fault == "short_read" and length != 13:
            item = item[:-1]
        return array("B", item)

    def _check_halt(self, endpoint):
        if endpoint in self._halted:
            raise FakeUSBError(f"endpoint 0x{endpoint:02X} is halted")

    def clear_halt(self, endpoint):
        """Record the endpoint and resume it."""
        self.events.append(("clear_halt", endpoint))
        self._halted.discard(endpoint)

    def ctrl_transfer(self, *args):
        """Record a control transfer, such as bulk-only Reset Recovery."""
        self.events.append(("ctrl_transfer", args))
        self._queue = []
        self._cbw = None
        self._expect_data = False
        return 0

    def is_kernel_driver_active(self, interface):
        """No kernel driver is bound."""
        return False

    def get_active_configuration(self):
        """A configuration is already active."""
        return object()

    def set_configuration(self):
        """Nothing to configure."""

    def calls(self, name):
        """All recorded events of one kind."""
        return [event for event in self.events if event[0] == name]


@pytest.fixture
def fake_usb(monkeypatch):
    """Replace the module's ``usb`` with a namespace of fakes, and log the util calls."""
    (released, claimed) = ([], [])
    usb = SimpleNamespace(
        core=SimpleNamespace(
            find=lambda **kwargs: [],
            USBError=FakeUSBError,
            USBTimeoutError=FakeUSBTimeoutError,
            NoBackendError=FakeNoBackendError,
        ),
        util=SimpleNamespace(
            claim_interface=lambda dev, interface: claimed.append(("claim", interface)),
            release_interface=lambda dev, interface: released.append(("release", interface)),
            dispose_resources=lambda dev: released.append(("dispose",)),
        ),
    )
    monkeypatch.setattr(_usb_driver, "usb", usb)
    usb.released = released
    usb.claimed = claimed
    return usb


def make_transport(fake_usb, fault=None, **kwargs):
    """A transport on a fresh fake device."""
    device = FakeDevice(fault)
    return (_BulkOnlyTransport(device, **kwargs), device)


CBW_PREFIX = "55534243"
CDB_READ_HEX = "c0020000011000000100"
CDB_WRITE_HEX = "c1020000011200000100"
CDB_PAD = "000000000000"


class TestBulkOnlyTransport:
    """CBW and CSW framing and error recovery of the bulk-only transport."""

    def test_cdb_layout(self):
        """The CDB is 10 bytes, big-endian, with the block count at bytes 7-8."""
        assert _cdb(0xC0, 2, 0x110, 1).hex() == CDB_READ_HEX

    def test_cbw_layout(self, fake_usb, subtests):
        """The CBW bytes match hand-computed hex, and the tag wraps at 2**32."""
        (transport, device) = make_transport(fake_usb, first_tag=0xFFFFFFFE)

        with subtests.test("read: tag, length 512, IN flag"):
            transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)
            expected = CBW_PREFIX + "feffffff" + "00020000" + "80" + "00" + "0a" + CDB_READ_HEX
            assert device.last_cbw.hex() == expected + CDB_PAD

        with subtests.test("write: next tag, length 512, OUT flag"):
            transport.command(_cdb(0xC1, 2, 0x112, 1), data_out=bytes(BLOCK))
            expected = CBW_PREFIX + "ffffffff" + "00020000" + "00" + "00" + "0a" + CDB_WRITE_HEX
            assert device.last_cbw.hex() == expected + CDB_PAD

        with subtests.test("the tag wraps to zero"):
            transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)
            assert device.last_cbw[4:8] == bytes(4)

    def test_command_returns_data(self, fake_usb, subtests):
        """A read returns the device bytes, and a write sends exactly the given payload."""
        (transport, device) = make_transport(fake_usb)
        payload = bytes(range(256)) * 2

        with subtests.test("read"):
            assert transport.command(_cdb(0xC0, 4, 0, 2), data_in=2 * BLOCK) == device.pattern(
                2 * BLOCK
            )

        with subtests.test("write"):
            transport.command(_cdb(0xC1, 2, 0x110, 1), data_out=payload)
            assert device.written == [payload]

    def test_timeouts(self, fake_usb):
        """CBW and CSW use 2000 ms, and the data phase adds one ms per block."""
        (transport, device) = make_transport(fake_usb)

        transport.command(_cdb(0xC0, 4, 0, 3), data_in=3 * BLOCK)

        assert [event[3] for event in device.calls("write") + device.calls("read")] == [
            2000,
            2003,
            2000,
        ]

    def test_residue_is_ignored(self, fake_usb, subtests):
        """The device reports residue equal to the length on success, which is not an error."""
        (transport, device) = make_transport(fake_usb)

        with subtests.test("read"):
            data = transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)
            assert len(data) == BLOCK

        with subtests.test("write"):
            transport.command(_cdb(0xC1, 2, 0x110, 1), data_out=bytes(BLOCK))
            assert device.calls("ctrl_transfer") == []

    @pytest.mark.parametrize(("direction", "endpoint"), [("in", EP_IN), ("out", EP_OUT)])
    def test_data_stall_clears_halt(self, fake_usb, direction, endpoint):
        """A data-phase stall clears the stalled endpoint, reads the CSW, then raises."""
        (transport, device) = make_transport(fake_usb, "stall_data")
        if direction == "in":
            (cdb, kwargs) = (_cdb(0xC0, 2, 0x110, 1), {"data_in": BLOCK})
        else:
            (cdb, kwargs) = (_cdb(0xC1, 2, 0x110, 1), {"data_out": bytes(BLOCK)})

        with pytest.raises(RuntimeError, match="data phase stalled"):
            transport.command(cdb, **kwargs)

        halt = device.events.index(("clear_halt", endpoint))
        csw = [i for i, e in enumerate(device.events) if e[:3] == ("read", EP_IN, 13)]
        assert csw
        assert halt < csw[0]
        assert device.calls("ctrl_transfer") == []

    def test_csw_stall_is_retried(self, fake_usb):
        """A stalled CSW read clears the IN endpoint and retries once."""
        (transport, device) = make_transport(fake_usb, "stall_csw")

        data = transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)

        assert len(data) == BLOCK
        assert device.calls("clear_halt") == [("clear_halt", EP_IN)]

    @pytest.mark.parametrize(
        ("fault", "message"),
        [
            ("bad_signature", "invalid CSW"),
            ("bad_tag", "invalid CSW"),
            ("status_2", "status 2"),
            ("timeout_csw", "Failed to read status"),
            ("stall_csw_twice", "Failed to read status"),
            ("timeout_data", "Failed to transfer data: timeout"),
            ("timeout_cbw", "Failed to send command: timeout"),
            ("error_cbw", "Failed to send command: pipe error"),
            ("short_write_cbw", "wrote 30 of 31 bytes"),
        ],
    )
    def test_reset_recovery(self, fake_usb, fault, message):
        """Protocol violations and timeouts reset the interface, clear both halts, and raise."""
        (transport, device) = make_transport(fake_usb, fault)

        with pytest.raises(RuntimeError, match=message):
            transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)

        tail = [event for event in device.events if event[0] in ("ctrl_transfer", "clear_halt")]
        assert tail[-3:] == [
            ("ctrl_transfer", (0x21, 0xFF, 0, 0, None)),
            ("clear_halt", EP_IN),
            ("clear_halt", EP_OUT),
        ]

    @pytest.mark.parametrize("fault", ["stall_data", "timeout_data", "error_cbw", "status_2"])
    def test_next_command_succeeds_after_error(self, fake_usb, fault):
        """After a stall or a reset the pipes are usable again."""
        (transport, device) = make_transport(fake_usb, fault)
        with pytest.raises(RuntimeError, match="Failed"):
            transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)
        device.fault = None

        data = transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)

        assert data == device.pattern(BLOCK)

    def test_zero_length_command(self, fake_usb):
        """A command without a data phase sends only the CBW and reads the CSW."""
        (transport, device) = make_transport(fake_usb)

        data = transport.command(_cdb(0xC0, 1, 0, 0))

        assert data == b""
        assert [event[:2] for event in device.events] == [("write", EP_OUT), ("read", EP_IN)]

    def test_command_failed(self, fake_usb):
        """Status 1 raises without resetting the interface."""
        (transport, device) = make_transport(fake_usb, "status_1")

        with pytest.raises(RuntimeError, match="status 1"):
            transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)

        assert device.calls("ctrl_transfer") == []
        assert device.calls("clear_halt") == []

    def test_short_read(self, fake_usb):
        """A data phase shorter than requested raises, even with status 0."""
        (transport, _) = make_transport(fake_usb, "short_read")

        with pytest.raises(RuntimeError, match="short"):
            transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)

    def test_both_directions_rejected(self, fake_usb):
        """A command is either an IN or an OUT transfer."""
        (transport, device) = make_transport(fake_usb)

        with pytest.raises(ValueError, match="data_in or data_out"):
            transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK, data_out=bytes(BLOCK))

        assert device.events == []

    def test_close_is_idempotent(self, fake_usb):
        """Closing releases the interface once, and later commands raise."""
        (transport, _) = make_transport(fake_usb)

        transport.close()
        transport.close()

        assert fake_usb.released == [("release", 0), ("dispose",)]
        with pytest.raises(RuntimeError, match="closed"):
            transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)

    def test_close_disposes_when_release_fails(self, fake_usb):
        """A failing release, such as after an unplug, still disposes the device."""
        (transport, _) = make_transport(fake_usb)

        def unplugged(dev, interface):
            raise FakeUSBError("no device")

        fake_usb.util.release_interface = unplugged

        transport.close()

        assert fake_usb.released == [("dispose",)]


class FakeController(FakeDevice):
    """
    A fake device that also behaves like the controller behind the transport.

    It serves register words, a sparse DDR and SD sector 0x5000. Unwritten DDR reads as zeros
    and unset registers read as 0. ``regs`` maps byte addresses to 16-bit words. The CDB log is
    ``cdbs``, inherited from :class:`FakeDevice`.
    """

    def __init__(self, head_1272=True, fault=None, serial="LSH0000000", address=4):
        super().__init__(fault)
        self.address = address
        self.regs = {0x13C: 1 if head_1272 else 0, 0x128: 0x10, 0x242: 1}
        self.ddr = {}
        self.sd = {0x5000: serial.encode().ljust(BLOCK, b"\0")}

    def serve(self, cdb, length):
        """Answer a read CDB from the registers, DDR or SD card."""
        (_op, space, addr, _zero, nblocks, _zero2) = struct.unpack(">BBIBHB", cdb)
        if space == 1:
            return b"V1.23".ljust(length, b"\0")
        if space == 2:
            return self.regs.get(addr, 0).to_bytes(2, "big").ljust(BLOCK, b"\0")
        if space == 4:
            return b"".join(self.ddr.get(addr + i * BLOCK, bytes(BLOCK)) for i in range(nblocks))
        if space == 5:
            return self.sd[addr]
        raise AssertionError(f"unexpected read of space {space}")

    def accept(self, cdb, data):
        """Store the payload of a write CDB in the registers or DDR."""
        (_op, space, addr, _zero, nblocks, _zero2) = struct.unpack(">BBIBHB", cdb)
        assert len(data) == nblocks * BLOCK
        if space == 2:
            self.regs[addr] = int.from_bytes(data[:2], "big")
        elif space == 4:
            for i in range(nblocks):
                self.ddr[addr + i * BLOCK] = data[i * BLOCK : (i + 1) * BLOCK]
        else:
            raise AssertionError(f"unexpected write to space {space}")


def make_controller(fake_usb, **kwargs):
    """A controller on a fresh fake controller device."""
    device = FakeController(**kwargs)
    return (_Controller(_BulkOnlyTransport(device)), device)


def assert_writes_are_safe(device):
    """No logged CDB writes to the SD card or MemCont, or to a register but 0x110 and 0x112."""
    for cdb in device.cdbs:
        (op, space, addr, *_rest) = struct.unpack(">BBIBHB", cdb)
        if op == 0xC1:
            assert space in (2, 4)
            assert space != 2 or addr in (0x110, 0x112)


class TestController:
    """Register, DDR and SD access, and slot geometry, over the fake controller."""

    def test_cdb_bytes(self, fake_usb, subtests):
        """Each primitive issues the CDB from the protocol table."""
        (controller, device) = make_controller(fake_usb)
        frame = bytes(2 * BLOCK)

        with subtests.test("version"):
            controller.version()
            assert device.cdbs[-1].hex() == "c0010000000000000100"

        with subtests.test("read_word"):
            controller.read_word(0x128)
            assert device.cdbs[-1].hex() == "c0020000012800000100"

        with subtests.test("write_word"):
            controller.write_word(0x112, 0x32)
            assert device.cdbs[-1].hex() == "c1020000011200000100"

        with subtests.test("read_ddr"):
            controller.read_ddr(0x1000, 2 * BLOCK)
            assert device.cdbs[-1].hex() == "c0040000100000000200"

        with subtests.test("write_ddr"):
            controller.write_ddr(0x1000, frame)
            assert device.cdbs[-1].hex() == "c1040000100000000200"

        with subtests.test("read_sd"):
            controller.read_sd(0x5000)
            assert device.cdbs[-1].hex() == "c0050000500000000100"

    def test_write_word_payload(self, fake_usb):
        """A word write sends the big-endian value followed by 510 zero bytes."""
        (controller, device) = make_controller(fake_usb)

        controller.write_word(0x110, 0xABCD)

        assert device.written == [b"\xab\xcd" + bytes(510)]

    def test_read_word_and_register(self, fake_usb, subtests):
        """A 32-bit register is the high word at r*4+2 shifted over the low word at r*4."""
        (controller, device) = make_controller(fake_usb)
        device.regs.update({0x110: 0x0001, 0x112: 0x0032})

        with subtests.test("word"):
            assert controller.read_word(0x112) == 0x32

        with subtests.test("register"):
            assert controller.read_register(0x44) == 0x320001

    @pytest.mark.parametrize(
        "address", [0x1F8, 0x1FA, 0x10E, 0x114, 0x111, 0x0, 0x4A * 4, 0x7E * 4]
    )
    def test_write_word_refuses_other_addresses(self, fake_usb, address):
        """Only 0x110 and 0x112 are writable, and nothing is sent otherwise."""
        (controller, device) = make_controller(fake_usb)

        with pytest.raises(ValueError, match="address"):
            controller.write_word(address, 0)

        assert device.events == []

    @pytest.mark.parametrize("value", [-1, 0x10000])
    def test_write_word_refuses_bad_values(self, fake_usb, value):
        """A value outside 0..0xFFFF raises before any traffic."""
        (controller, device) = make_controller(fake_usb)

        with pytest.raises(ValueError, match="value"):
            controller.write_word(0x110, value)

        assert device.events == []

    def test_no_sd_write_path(self):
        """The controller exposes no method that writes the SD card or MemCont."""
        names = [name for name in dir(_Controller) if not name.startswith("__")]

        assert [n for n in names if "sd" in n.lower() or "memcont" in n.lower()] == ["read_sd"]

    def test_write_ddr_rejects_partial_blocks(self, fake_usb):
        """DDR writes must be whole 512-byte blocks."""
        (controller, device) = make_controller(fake_usb)

        with pytest.raises(ValueError, match="512"):
            controller.write_ddr(0, bytes(100))

        assert device.events == []

    @pytest.mark.parametrize(
        ("reg", "expected"),
        [
            (0, _Geometry(792, 600, 800, 480256, 2235)),
            (1, _Geometry(1272, 1024, 1280, 1310720, 819)),
            (0x1234, _Geometry(1272, 1024, 1280, 1310720, 819)),
        ],
    )
    def test_geometry(self, fake_usb, reg, expected):
        """The low word of register 0x4F selects the panel geometry."""
        (controller, device) = make_controller(fake_usb)
        device.regs[0x13C] = reg

        assert controller.geometry() == expected

    def test_slot_round_trip(self, fake_usb, subtests):
        """A random frame survives write_slot and read_slot, padded in DDR."""
        (controller, device) = make_controller(fake_usb)
        frame = np.random.default_rng(0).integers(0, 256, (1024, 1272), dtype=np.uint8)

        controller.write_slot(3, frame)

        with subtests.test("read back"):
            assert np.array_equal(controller.read_slot(3), frame)

        with subtests.test("one write command of the whole padded frame"):
            assert len(device.written[0]) == 1280 * 1024

        with subtests.test("stride and 8 zero pad bytes per row"):
            raw = np.frombuffer(device.written[0], dtype=np.uint8).reshape(1024, 1280)
            assert not raw[:, 1272:].any()
            writes = [cdb for cdb in device.cdbs if cdb[0] == 0xC1]
            assert writes == [_cdb(0xC1, 4, 3 * 1310720, 2560)]

    def test_slot_round_trip_792(self, fake_usb):
        """The 792x600 head pads rows to 800 and transfers a whole 938 blocks per slot."""
        (controller, device) = make_controller(fake_usb, head_1272=False)
        frame = np.random.default_rng(1).integers(0, 256, (600, 792), dtype=np.uint8)

        controller.write_slot(2, frame)

        assert np.array_equal(controller.read_slot(2), frame)
        assert [cdb for cdb in device.cdbs if cdb[0] == 0xC1] == [_cdb(0xC1, 4, 2 * 480256, 938)]

    @pytest.mark.parametrize(
        ("address", "length"),
        [(-512, 512), (819 * 1310720, 512), (819 * 1310720 - 512, 1024), (0, 0), (0, 100)],
    )
    def test_ddr_range(self, fake_usb, address, length):
        """Transfers that start below 0, leave frame memory, or are not whole blocks raise."""
        (controller, device) = make_controller(fake_usb)

        with pytest.raises(ValueError, match=r"Invalid length|frame memory"):
            controller.read_ddr(address, length)

        assert [cdb for cdb in device.cdbs if cdb[1] == 4] == []

    def test_slot_rejects_bad_input(self, fake_usb, subtests):
        """Wrong dtype and out-of-frame-memory DDR ranges raise before any write."""
        (controller, device) = make_controller(fake_usb)

        with subtests.test("dtype"), pytest.raises(ValueError, match="dtype"):
            controller.write_slot(0, np.zeros((1024, 1272), dtype=np.uint16))

        with subtests.test("range"), pytest.raises(ValueError, match="frame memory"):
            controller.write_ddr(819 * 1310720 - 512, bytes(1024))

        assert device.written == []

    def test_numpy_integers_are_accepted(self, fake_usb):
        """A numpy integer works as a slot number."""
        (controller, device) = make_controller(fake_usb)

        controller.display_slot(np.int64(5))

        assert device.written[-1] == b"\x00\x32" + bytes(510)

    def test_slot_range(self, fake_usb, subtests):
        """Slots outside 0..818 raise, and so does a frame of the wrong shape."""
        (controller, device) = make_controller(fake_usb)
        frame = np.zeros((1024, 1272), dtype=np.uint8)

        for slot in (-1, 819):
            with subtests.test(f"write slot {slot}"), pytest.raises(ValueError, match="slot"):
                controller.write_slot(slot, frame)

        with subtests.test("read slot 819"), pytest.raises(ValueError, match="slot"):
            controller.read_slot(819)

        with subtests.test("display slot 819"), pytest.raises(ValueError, match="slot"):
            controller.display_slot(819)

        with subtests.test("shape"), pytest.raises(ValueError, match="shape"):
            controller.write_slot(0, frame[:, :100])

        assert device.written == []

    def test_display_slot_order(self, fake_usb):
        """The low address word is written to 0x110 before the high word to 0x112."""
        (controller, device) = make_controller(fake_usb)

        controller.display_slot(5)

        assert [c.hex()[:12] for c in device.cdbs[-2:]] == ["c10200000110", "c10200000112"]
        assert device.written == [b"\x00\x00" + bytes(510), b"\x00\x32" + bytes(510)]

    def test_displayed_slot(self, fake_usb, subtests):
        """The displayed slot follows reg 0x44, and is None when it is not slot-aligned."""
        (controller, device) = make_controller(fake_usb)

        with subtests.test("after display_slot"):
            controller.display_slot(5)
            assert controller.displayed_slot() == 5

        with subtests.test("not aligned"):
            device.regs[0x110] = 0x0100
            assert controller.displayed_slot() is None

        with subtests.test("first address past the last slot"):
            end = 819 * 1310720 // 2
            (device.regs[0x110], device.regs[0x112]) = (end & 0xFFFF, end >> 16)
            assert controller.displayed_slot() is None

        with subtests.test("far beyond the last slot"):
            (device.regs[0x110], device.regs[0x112]) = (0, 0x7FFF)
            assert controller.displayed_slot() is None

    @pytest.mark.parametrize(("word", "usb_mode"), [(0x10, True), (0x00, False), (0x1F, True)])
    def test_is_usb_mode(self, fake_usb, word, usb_mode):
        """Bit 4 of the word at 0x128 is set in USB mode and clear in DVI mode."""
        (controller, device) = make_controller(fake_usb)
        device.regs[0x128] = word

        assert controller.is_usb_mode() is usb_mode

    def test_read_sd_returns_block(self, fake_usb):
        """An SD read returns one 512-byte sector."""
        (controller, device) = make_controller(fake_usb)

        assert controller.read_sd(0x5000) == device.sd[0x5000]


class FakeUnit(FakeController):
    """A fake controller that can also have a kernel driver bound or no configuration set."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.kernel_driver = False
        self.configured = True
        self.configuration_calls = 0

    def is_kernel_driver_active(self, interface):
        """Whether usb-storage is bound."""
        return self.kernel_driver

    def get_active_configuration(self):
        """Raise like pyusb does for an unconfigured device."""
        if not self.configured:
            raise FakeUSBError("unconfigured device")
        return object()

    def set_configuration(self):
        """Configure the device."""
        self.configuration_calls += 1
        self.configured = True


FRAME_SHAPE = (1024, 1272)


def random_frame(seed, shape=FRAME_SHAPE):
    """A reproducible uint8 frame."""
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def ddr_write_slots(device, start=0):
    """Slots of the frame memory writes logged after the first ``start`` CDBs."""
    cdbs = [struct.unpack(">BBIBHB", cdb) for cdb in device.cdbs[start:]]
    return [addr // 1310720 for (op, space, addr, *_rest) in cdbs if (op, space) == (0xC1, 4)]


class TestHamamatsuUSBBackend:
    """The SLM class: opening, double buffering, slot control and closing, on a fake unit."""

    @pytest.fixture(autouse=True)
    def devices(self):
        """Every fake unit of a test, whose logged CDBs must all be safe."""
        devices = []
        yield devices
        for device in devices:
            assert_writes_are_safe(device)

    @pytest.fixture
    def open_slm(self, fake_usb, devices):
        """A factory that opens a ``Hamamatsu`` on one fake unit and returns both."""

        def open_slm(*args, device=None, **kwargs):
            device = FakeUnit() if device is None else device
            devices.append(device)
            fake_usb.core.find = lambda **find_kwargs: [device]
            kwargs.setdefault("settle_time_s", 0)
            kwargs.setdefault("gpu", False)
            return (Hamamatsu(*args, backend="usb", **kwargs), device)

        return open_slm

    def test_open_sets_shape_and_shows_zero_phase(self, open_slm, fake_usb, subtests):
        """The resolution comes from the geometry, and zero phase is shown from slot 1."""
        (slm, device) = open_slm()

        with subtests.test("shape and bit depth"):
            assert (slm.shape, slm.bitdepth) == (FRAME_SHAPE, 8)

        with subtests.test("the zero frame is written to the buffer slot that is not displayed"):
            assert ddr_write_slots(device) == [1]
            assert np.array_equal(slm.get_display(), slm.display)

        with subtests.test("interface 0 is claimed once"):
            assert fake_usb.claimed == [("claim", 0)]

    def test_open_792_head(self, open_slm):
        """The resolution of the 792x600 head is taken from the geometry."""
        (slm, _) = open_slm(device=FakeUnit(head_1272=False))

        assert slm.shape == (600, 792)

    @pytest.mark.parametrize("resolution", [(1272, 1024), [1272, 1024]])
    def test_matching_resolution_is_accepted(self, open_slm, resolution):
        """A resolution that equals the geometry, as a tuple or list, is fine."""
        (slm, _) = open_slm(resolution=resolution)

        assert slm.shape == FRAME_SHAPE

    def test_conflicting_resolution_releases(self, open_slm, fake_usb):
        """A resolution that contradicts the geometry raises and leaves nothing claimed."""
        with pytest.raises(ValueError, match="resolution") as excinfo:
            open_slm(resolution=(792, 600))

        # excinfo keeps the half-built object alive, so __del__ cannot be what closed it
        assert excinfo.value is not None
        assert fake_usb.released == [("release", 0), ("dispose",)]

    @pytest.mark.parametrize("buffer_slots", [(), (2, 2), (0, 819), (-1, 0)])
    def test_bad_buffer_slots_release(self, open_slm, fake_usb, buffer_slots):
        """No slots, duplicates, or slots outside frame memory raise ValueError."""
        with pytest.raises(ValueError, match="buffer_slots") as excinfo:
            open_slm(buffer_slots=buffer_slots)

        # excinfo keeps the half-built object alive, so __del__ cannot be what closed it
        assert excinfo.value is not None
        assert fake_usb.released == [("release", 0), ("dispose",)]

    def test_double_buffer(self, open_slm, subtests):
        """Default writes alternate between slots 0 and 1, and the display follows."""
        (slm, device) = open_slm()
        start = len(device.cdbs)
        frames = [random_frame(1), random_frame(2)]

        slm.set_phase(frames[0])
        first = (device.regs[0x110], device.regs[0x112])
        shown = slm.get_display()
        slm.set_phase(frames[1])
        second = (device.regs[0x110], device.regs[0x112])

        with subtests.test("slots 0 then 1"):
            assert ddr_write_slots(device, start) == [0, 1]

        with subtests.test("reg 0x44 alternates between slot 0 and slot 1"):
            assert (first, second) == ((0, 0), (0, 0xA))

        with subtests.test("get_display equals the display"):
            assert np.array_equal(shown, frames[0])
            assert np.array_equal(slm.get_display(), slm.display)

        with subtests.test("the other slot still holds the previous frame"):
            assert np.array_equal(slm._driver.read_slot(0), frames[0])

    @pytest.mark.parametrize(
        ("buffer_slots", "displayed", "expected"),
        [
            ((0,), 0, [0, 0, 0]),
            ((0, 1, 2), 0, [1, 2, 0, 1]),
            ((0, 1, 2), 5, [0, 1, 2, 0]),
        ],
    )
    def test_buffer_rotation(self, open_slm, buffer_slots, displayed, expected):
        """Default writes go to the buffer slot after the displayed one, wrapping."""
        (slm, device) = open_slm(buffer_slots=buffer_slots)
        slm.set_phase(random_frame(0), slot_number=displayed)
        start = len(device.cdbs)

        for seed in expected:
            slm.set_phase(random_frame(seed))

        assert ddr_write_slots(device, start) == expected
        assert slm._driver.displayed_slot() == expected[-1]

    def test_custom_buffer_slots(self, open_slm):
        """The default writes alternate between the requested slots."""
        (slm, device) = open_slm(buffer_slots=(7, 9))
        start = len(device.cdbs)

        for seed in range(3):
            slm.set_phase(random_frame(seed))

        assert ddr_write_slots(device, start) == [9, 7, 9]

    def test_explicit_slot(self, open_slm, subtests):
        """An explicit slot is written and displayed, and the next default goes to a buffer."""
        (slm, device) = open_slm()
        start = len(device.cdbs)
        explicit = random_frame(3)

        slm.set_phase(explicit, slot_number=4)

        with subtests.test("slot 4 is written and displayed"):
            assert ddr_write_slots(device, start) == [4]
            assert slm._driver.displayed_slot() == 4
            assert np.array_equal(slm.get_display(), explicit)

        with subtests.test("the next default write goes to the first buffer slot"):
            slm.set_phase(random_frame(4))
            assert ddr_write_slots(device, start) == [4, 0]
            assert slm._driver.displayed_slot() == 0

    def test_set_slot_number(self, open_slm):
        """Switching slots shows the frame that was written to that slot."""
        (slm, _) = open_slm()
        frame = random_frame(5)
        slm.set_phase(frame, slot_number=5)
        slm.set_phase(random_frame(6))

        slm.set_slot_number(5)

        assert np.array_equal(slm.get_display(), frame)

    def test_preload_writes_without_display(self, open_slm, subtests):
        """A preloaded slot holds the bytes ``set_phase`` would write and nothing is shown."""
        (slm, device) = open_slm()
        phase = np.random.default_rng(7).random(FRAME_SHAPE) * 2 * np.pi
        (state, display) = (slm.phase.copy(), slm.display.copy())
        (phase_before, display_before) = (slm.phase, slm.display)
        (low, high) = (device.regs[0x110], device.regs[0x112])
        start = len(device.cdbs)

        result = slm.preload(phase, 5)

        with subtests.test("returns None and writes only slot 5"):
            assert result is None
            assert ddr_write_slots(device, start) == [5]

        with subtests.test("the display address is unchanged"):
            assert (device.regs[0x110], device.regs[0x112]) == (low, high)
            assert not any(
                struct.unpack(">BBIBHB", cdb)[:2] == (0xC1, 2) for cdb in device.cdbs[start:]
            )

        with subtests.test("phase and display are unchanged"):
            assert slm.phase is phase_before
            assert slm.display is display_before
            assert np.array_equal(slm.phase, state)
            assert np.array_equal(slm.display, display)

        with subtests.test("the bytes equal the ones set_phase writes"):
            preloaded = slm._driver.read_slot(5)
            slm.set_phase(phase, slot_number=6)
            assert np.array_equal(preloaded, slm.display)
            assert np.array_equal(slm._driver.read_slot(6), preloaded)

    def test_preload_phase_correct(self, open_slm, subtests):
        """``phase_correct`` adds the source phase, and defaults to the SLM's setting."""
        (slm, _) = open_slm()
        slm.source["phase"] = np.full(slm.shape, 1.5)
        phase = np.zeros(slm.shape)

        slm.preload(phase, 4, phase_correct=True)
        slm.preload(phase, 5, phase_correct=False)
        slm.preload(phase, 6)
        slm.set_phase(phase, slot_number=7, phase_correct=True)
        slm.set_phase(phase, slot_number=8, phase_correct=False)
        read = slm._driver.read_slot

        with subtests.test("phase_correct=True"):
            assert np.array_equal(read(4), read(7))

        with subtests.test("phase_correct=False"):
            assert np.array_equal(read(5), read(8))

        with subtests.test("the default follows slm.phase_correct"):
            assert np.array_equal(read(6), read(4))

        with subtests.test("the correction changes the frame"):
            assert not np.array_equal(read(4), read(5))

    def test_preload_integer(self, open_slm):
        """Integer data passes through unchanged."""
        (slm, _) = open_slm()
        frame = random_frame(8)

        slm.preload(frame, 5)

        assert np.array_equal(slm._driver.read_slot(5), frame)

    @pytest.mark.parametrize("slot", [0, 1, 2, 819, -1])
    def test_preload_refuses_slots(self, open_slm, slot):
        """Buffer slots and slots outside frame memory raise ValueError before any traffic."""
        (slm, device) = open_slm(buffer_slots=(0, 1, 2))
        start = len(device.cdbs)

        with pytest.raises(ValueError, match="slot"):
            slm.preload(np.zeros(slm.shape), slot)

        assert len(device.cdbs) == start

    def test_preload_refuses_displayed_slot(self, open_slm):
        """The displayed slot raises ValueError before any frame memory write."""
        (slm, device) = open_slm()
        slm.set_phase(random_frame(9), slot_number=5)
        start = len(device.cdbs)

        with pytest.raises(ValueError, match="displayed"):
            slm.preload(np.zeros(slm.shape), 5)

        assert ddr_write_slots(device, start) == []

    def test_preload_restores_state_on_error(self, open_slm):
        """A failing conversion leaves phase and display as they were."""
        (slm, _) = open_slm()
        (state, display) = (slm.phase.copy(), slm.display.copy())
        (phase_before, display_before) = (slm.phase, slm.display)

        with pytest.raises(TypeError, match="integer type"):
            slm.preload(np.zeros(slm.shape, dtype=np.uint16), 5)

        assert slm.phase is phase_before
        assert slm.display is display_before
        assert np.array_equal(slm.phase, state)
        assert np.array_equal(slm.display, display)

    @pytest.mark.parametrize("path", ["preload", "set_phase"])
    def test_failed_write_drops_cache_entry(self, open_slm, monkeypatch, path):
        """A frame memory write that fails leaves no stale cache entry for the slot."""
        (slm, _) = open_slm()
        old = random_frame(30)
        slm.set_phase(old, slot_number=5)

        def fail(*args):
            raise RuntimeError("boom")

        monkeypatch.setattr(slm._driver._controller, "write_ddr", fail)
        write = {
            "preload": lambda: slm.preload(random_frame(31), 6),
            "set_phase": lambda: slm.set_phase(random_frame(31), slot_number=6),
        }[path]
        slm._slot_cache[6] = old.copy()

        with pytest.raises(RuntimeError, match="boom"):
            write()

        assert 6 not in slm._slot_cache

    def test_double_buffer_spares_preloaded(self, open_slm):
        """Default writes after preloads touch only the buffer slots."""
        (slm, device) = open_slm()
        start = len(device.cdbs)
        frames = {slot: random_frame(slot) for slot in (2, 3, 4)}
        for slot, frame in frames.items():
            slm.preload(frame, slot)

        for seed in range(10, 14):
            slm.set_phase(random_frame(seed))

        assert set(ddr_write_slots(device, start)[3:]) == {0, 1}
        for slot, frame in frames.items():
            assert np.array_equal(slm._driver.read_slot(slot), frame)

    def test_set_slot_number_updates_state(self, open_slm, subtests):
        """Switching to a preloaded slot sets ``display`` and the realized ``phase``."""
        (slm, _) = open_slm()
        phase = np.random.default_rng(10).random(slm.shape) * 2 * np.pi
        slm.preload(phase, 5)
        slm.set_phase(random_frame(11))
        expected = slm._gray2phase(np.arange(slm.bitresolution))[slm._driver.read_slot(5)]

        slm.set_slot_number(5)

        with subtests.test("display is the frame"):
            assert np.array_equal(slm.display, slm._driver.read_slot(5))

        with subtests.test("phase is the realized phase"):
            assert np.allclose(slm.phase, expected, atol=1e-5)
            assert slm.phase.min() >= 0
            assert slm.phase.max() < 2 * np.pi

        with subtests.test("the realized phase is close to the request"):
            assert np.abs(np.angle(np.exp(1j * (slm.phase - phase)))).max() < 2 * np.pi / 256

    def test_set_slot_number_renders_viewer(self, open_slm):
        """A viewer, if set, renders the switched frame."""
        (slm, _) = open_slm()
        slm.preload(random_frame(12), 5)
        rendered = []
        slm.viewer = SimpleNamespace(render=rendered.append)

        slm.set_slot_number(5)

        assert len(rendered) == 1

    def test_set_slot_number_cache_miss(self, open_slm, subtests):
        """A slot that this instance did not write is read back once, then cached."""
        device = FakeUnit()
        frame = random_frame(13)
        (writer, _) = open_slm(device=device)
        writer.preload(frame, 5)
        writer.close()
        (slm, _) = open_slm(device=device)
        reads = []
        read_slot = slm._driver.read_slot
        slm._driver.read_slot = lambda slot: reads.append(slot) or read_slot(slot)

        slm.set_slot_number(5)
        slm.set_slot_number(2)
        slm.set_slot_number(5)

        with subtests.test("slot 5 is read once, slot 2 once"):
            assert reads == [5, 2]

        with subtests.test("the frame of the earlier session is used"):
            assert np.array_equal(slm.display, read_slot(5))
            assert np.array_equal(slm.display, frame)

    def test_explicit_slot_updates_cache(self, open_slm, subtests):
        """An explicit write refreshes the cache entry, in place, and a switch needs no read."""
        (slm, _) = open_slm()
        read_slot = slm._driver.read_slot
        reads = []
        slm._driver.read_slot = lambda slot: reads.append(slot) or read_slot(slot)
        slm.set_phase(random_frame(14), slot_number=4)
        entry = slm._slot_cache[4]
        frame = random_frame(15)

        slm.set_phase(frame, slot_number=4)
        slm.set_phase(random_frame(16), slot_number=5)
        slm.set_slot_number(4)

        with subtests.test("the entry is updated in place"):
            assert slm._slot_cache[4] is entry
            assert np.array_equal(entry, frame)

        with subtests.test("the cache is not an alias of display"):
            assert not np.shares_memory(slm._slot_cache[4], slm.display)

        with subtests.test("no readback"):
            assert reads == []
            assert np.array_equal(slm.display, frame)

    def test_default_writes_are_cached(self, open_slm):
        """Slots written by the double buffer are cached too."""
        (slm, _) = open_slm()
        frame = random_frame(17)

        slm.set_phase(frame)

        assert set(slm._slot_cache) == {1, 0}
        assert np.array_equal(slm._slot_cache[0], frame)

    def test_close_clears_cache(self, open_slm):
        """Closing drops the cached frames."""
        (slm, _) = open_slm()
        slm.preload(random_frame(18), 5)

        slm.close()

        assert slm._slot_cache == {}

    def test_set_slot_number_range(self, open_slm):
        """A slot outside frame memory raises ValueError."""
        (slm, _) = open_slm()

        with pytest.raises(ValueError, match="slot"):
            slm.set_slot_number(819)

    def test_get_display_without_slot_raises(self, open_slm):
        """A display address that is not a slot start cannot be read back."""
        (slm, device) = open_slm()
        device.regs[0x110] = 0x0100

        with pytest.raises(RuntimeError, match="slot"):
            slm.get_display()

    def test_refuses_dvi(self, open_slm, fake_usb):
        """DVI mode raises, leaves the mode alone, and releases the interface."""
        device = FakeUnit()
        device.regs[0x128] = 0x00

        with pytest.raises(RuntimeError, match="DVI") as excinfo:
            open_slm(device=device)

        # excinfo keeps the half-built object alive, so __del__ cannot be what closed it
        assert excinfo.value is not None
        assert fake_usb.released == [("release", 0), ("dispose",)]
        assert device.regs[0x128] == 0x00
        assert [cdb for cdb in device.cdbs if cdb[0] == 0xC1] == []

    def test_kernel_driver_bound(self, open_slm, fake_usb):
        """A bound usb-storage raises with the quirk, and is neither detached nor claimed."""
        device = FakeUnit()
        device.kernel_driver = True

        with pytest.raises(RuntimeError, match="quirks=0661:5101:i"):
            open_slm(device=device)

        assert fake_usb.claimed == []
        assert device.cdbs == []

    @pytest.mark.parametrize("configured", [True, False])
    def test_configuration_is_set_only_when_missing(self, open_slm, configured):
        """``set_configuration`` runs only if there is no active configuration."""
        device = FakeUnit()
        device.configured = configured

        open_slm(device=device)

        assert device.configuration_calls == (0 if configured else 1)

    def test_claim_failure_says_in_use(self, open_slm, fake_usb):
        """A busy interface raises an error that says the device is in use."""

        def busy(dev, interface):
            raise FakeUSBError("Resource busy")

        fake_usb.util.claim_interface = busy

        with pytest.raises(RuntimeError, match="in use"):
            open_slm()

        assert fake_usb.released == [("dispose",)]

    def test_close_idempotent(self, open_slm, fake_usb, subtests):
        """Closing twice releases once, later writes raise, and a half-built object is safe."""
        (slm, _) = open_slm()

        slm.close()
        slm.close()

        with subtests.test("released once"):
            assert fake_usb.released == [("release", 0), ("dispose",)]

        with subtests.test("writes after close raise"), pytest.raises(RuntimeError, match="closed"):
            slm.set_phase(random_frame(7))

        with subtests.test("close and __del__ on an object whose init failed"):
            half = Hamamatsu.__new__(Hamamatsu)
            half.close()
            half.__del__()

    def test_driver_attributes(self, fake_usb, devices):
        device = FakeUnit()
        devices.append(device)
        fake_usb.core.find = lambda **kwargs: [device]
        driver = _HamamatsuUSBDriver()

        driver.open()

        assert (driver.serial_number, driver.resolution, driver.slots) == (
            "LSH0000000",
            (1272, 1024),
            819,
        )
        driver.close()

    def test_driver_open_twice_raises(self, fake_usb, devices):
        device = FakeUnit()
        devices.append(device)
        fake_usb.core.find = lambda **kwargs: [device]
        driver = _HamamatsuUSBDriver()
        driver.open()

        with pytest.raises(RuntimeError, match="already open"):
            driver.open()

        driver.close()

    def test_no_device(self, fake_usb):
        """No attached unit raises with a hint about cable, power and permissions."""
        fake_usb.core.find = lambda **kwargs: []

        with pytest.raises(RuntimeError, match="No Hamamatsu"):
            Hamamatsu(backend="usb", gpu=False)

    def test_no_libusb_backend(self, fake_usb):
        """A missing libusb backend raises and names libusb-1.0."""

        def no_backend(**kwargs):
            raise FakeNoBackendError("no backend")

        fake_usb.core.find = no_backend

        with pytest.raises(RuntimeError, match=r"libusb-1\.0"):
            Hamamatsu(backend="usb", gpu=False)

    def test_no_pyusb(self, monkeypatch):
        """Without pyusb the constructor raises an ImportError with the install command."""
        monkeypatch.setattr(_usb_driver, "usb", None)

        with pytest.raises(ImportError, match="pip install pyusb"):
            Hamamatsu(backend="usb", gpu=False)

    @pytest.mark.parametrize("call", ["is_kernel_driver_active", "claim_interface"])
    def test_permission_denied_names_udev(self, open_slm, fake_usb, call):
        """EACCES from the open sequence raises with the device node and the udev hint."""
        error = FakeUSBError("Access denied")
        error.errno = 13
        device = FakeUnit()

        def denied(*args):
            raise error

        if call == "claim_interface":
            fake_usb.util.claim_interface = denied
        else:
            device.is_kernel_driver_active = denied

        with pytest.raises(RuntimeError, match=r"/dev/bus/usb/001/004.*udev"):
            open_slm(device=device)

        assert fake_usb.released == [("dispose",)]

    @pytest.mark.parametrize("call", ["is_kernel_driver_active", "set_configuration"])
    def test_other_usb_errors_become_runtime_errors(self, open_slm, fake_usb, call):
        """A non-EACCES USBError from the open sequence is wrapped, chained and released."""
        error = FakeUSBError("I/O error")
        device = FakeUnit()
        device.configured = False

        def failing(*args):
            raise error

        setattr(device, call, failing)

        with pytest.raises(
            RuntimeError, match="Failed to open the Hamamatsu SLM: I/O error"
        ) as info:
            open_slm(device=device)

        assert (info.value.__cause__, fake_usb.released) == (error, [("dispose",)])

    @pytest.mark.parametrize(
        ("failure", "pattern"), [("kernel_driver", "quirks="), ("busy", "in use")]
    )
    def test_failing_dispose_does_not_mask_the_error(self, open_slm, fake_usb, failure, pattern):
        """A dispose that raises during cleanup leaves the original error visible."""
        device = FakeUnit()

        def busy(dev, interface):
            raise FakeUSBError("Resource busy")

        def broken(dev):
            raise FakeUSBError("dispose failed")

        device.kernel_driver = failure == "kernel_driver"
        if failure == "busy":
            fake_usb.util.claim_interface = busy
        fake_usb.util.dispose_resources = broken

        with pytest.raises(RuntimeError, match=pattern):
            open_slm(device=device)

    @pytest.mark.parametrize(
        "method",
        ["get_temperature", "get_led_status", "get_io_status", "get_display", "set_slot_number"],
    )
    def test_methods_after_close_raise_closed(self, open_slm, method):
        """Calling a hardware method on a closed SLM raises a RuntimeError."""
        (slm, _) = open_slm()
        slm.close()

        with pytest.raises(RuntimeError, match="it is closed"):
            getattr(slm, method)()

    def test_upstream_positional_call(self, open_slm):
        """Upstream's positional call opens on the USB backend."""
        (slm, _) = open_slm(None, 0.759, (1272, 1024))

        assert (slm.wav_um, slm.shape, slm.backend) == (0.759, FRAME_SHAPE, "usb")

    def test_verbose_is_ignored_with_a_warning(self, open_slm):
        """``verbose`` warns, as upstream does, and the SLM opens."""
        with pytest.warns(UserWarning, match="verbose is ignored"):
            (slm, _) = open_slm(verbose=True)

        assert slm.shape == FRAME_SHAPE

    def test_default_write_with_unaligned_display(self, open_slm):
        """If reg 0x44 is not at a slot start, the first buffer slot is written."""
        (slm, device) = open_slm()
        device.regs[0x110] = 0x0100
        start = len(device.cdbs)

        slm.set_phase(random_frame(8))

        assert ddr_write_slots(device, start) == [0]

    @pytest.fixture
    def attach(self, fake_usb, devices):
        """A factory that attaches several fake units, with the given serials, at addresses 4..."""

        def attach(*serials):
            units = [FakeUnit(serial=serial, address=4 + i) for (i, serial) in enumerate(serials)]
            devices.extend(units)
            fake_usb.core.find = lambda **kwargs: list(units)
            return units

        return attach

    def test_two_devices_ask_for_serial_number(self, attach, fake_usb):
        """More than one attached unit raises, listing the serials found, and claims nothing."""
        attach("LSH0805241", "LSH0912345")

        with pytest.raises(RuntimeError, match=r"LSH0805241.*LSH0912345.*serial_number"):
            Hamamatsu(backend="usb", gpu=False)

        assert fake_usb.released.count(("release", 0)) == len(fake_usb.claimed)

    def test_select_by_serial(self, attach, subtests):
        """A serial number picks the unit by the two-way substring rule of the Windows class."""
        units = attach("LSH0805241", "LSH0912345")

        for requested in ("0805241", "LSH0805241", "xxLSH0805241"):
            with subtests.test(requested=requested):
                slm = Hamamatsu(backend="usb", serial_number=requested, gpu=False, settle_time_s=0)

                assert (slm.serial_number, slm.name) == ("LSH0805241", "Hamamatsu")
                assert ddr_write_slots(units[0]) != []
                assert ddr_write_slots(units[1]) == []

                slm.close()
                units[0].cdbs.clear()

    def test_name_can_be_overridden(self, attach):
        """An explicit name wins over the default."""
        attach("LSH0805241")

        slm = Hamamatsu(backend="usb", gpu=False, settle_time_s=0, name="slm_759")

        assert (slm.name, slm.serial_number) == ("slm_759", "LSH0805241")

    def test_wrong_serial_lists_serials(self, attach, fake_usb):
        """An unknown serial number raises, lists the serials found, and leaves nothing claimed."""
        attach("LSH0805241", "LSH0912345")

        with pytest.raises(RuntimeError, match=r"Could not find '999'.*LSH0805241.*LSH0912345"):
            Hamamatsu(backend="usb", serial_number="999", gpu=False)

        assert fake_usb.released.count(("release", 0)) == len(fake_usb.claimed)

    def test_ambiguous_serial_raises(self, attach):
        """A serial number that matches several units raises instead of guessing."""
        attach("LSH0805241", "LSH0805242")

        with pytest.raises(RuntimeError, match="several matches"):
            Hamamatsu(backend="usb", serial_number="LSH08052", gpu=False)

    def test_serial_unavailable_without_sd_card(self, attach, subtests):
        """Without an SD card the serial is None, and asking for one raises."""
        (unit,) = attach("LSH0805241")
        unit.regs[0x242] = 0

        with subtests.test("not requested"):
            slm = Hamamatsu(backend="usb", gpu=False, settle_time_s=0)

            assert slm.serial_number is None

            slm.close()

        with subtests.test("requested"), pytest.raises(RuntimeError, match="serial unreadable"):
            Hamamatsu(backend="usb", serial_number="0805241", gpu=False)

    def test_select_by_address(self, attach, subtests):
        """``device=(bus, address)`` picks the unit at that address."""
        units = attach("LSH0805241", "LSH0912345")

        with subtests.test("second unit"):
            slm = Hamamatsu(backend="usb", device=(1, 5), gpu=False, settle_time_s=0)

            assert slm.serial_number == "LSH0912345"
            assert ddr_write_slots(units[0]) == []

            slm.close()

        with subtests.test("no unit there"), pytest.raises(RuntimeError, match="bus 2 address 5"):
            Hamamatsu(backend="usb", device=(2, 5), gpu=False)

    def test_temperature(self, open_slm):
        """Registers 0x22C and 0x234 convert to degrees Celsius."""
        (slm, device) = open_slm()
        device.regs.update({0x22C: 0x1840, 0x234: 0x0A41})

        (head, controller) = slm.get_temperature()

        assert (head, controller) == (pytest.approx(24.25, abs=0.1), pytest.approx(49.8, abs=0.1))

    def test_led_status(self, open_slm, subtests):
        """The LED and IO status registers are returned as plain integers."""
        (slm, device) = open_slm()
        device.regs.update({0x3F4: 0x0101, 0x3EC: 0x0003})

        with subtests.test("led"):
            assert slm.get_led_status() == 257
            assert type(slm.get_led_status()) is int

        with subtests.test("io"):
            assert slm.get_io_status() == 3

    def test_info(self, fake_usb, subtests):
        """``info`` lists every unit, and a busy one gets serial None without raising."""
        units = [FakeUnit(serial="LSH0805241", address=4), FakeUnit(serial="LSH0912345", address=5)]
        fake_usb.core.find = lambda **kwargs: list(units)

        with subtests.test("both readable"):
            assert Hamamatsu.info(verbose=False, backend="usb") == [
                (1, 4, "LSH0805241"),
                (1, 5, "LSH0912345"),
            ]

        def claim(dev, interface):
            if dev is units[1]:
                raise FakeUSBError("Resource busy")
            fake_usb.claimed.append(("claim", interface))

        fake_usb.util.claim_interface = claim

        with subtests.test("one busy"):
            assert Hamamatsu.info(verbose=False, backend="usb") == [
                (1, 4, "LSH0805241"),
                (1, 5, None),
            ]

        with subtests.test("everything is released"):
            assert fake_usb.released.count(("release", 0)) == len(fake_usb.claimed)
            assert fake_usb.released.count(("dispose",)) == 4

    def test_info_prints_when_verbose(self, fake_usb, capsys):
        """Verbose ``info`` prints one line per unit."""
        fake_usb.core.find = lambda **kwargs: [FakeUnit(serial="LSH0805241")]

        Hamamatsu.info(backend="usb")

        assert "LSH0805241" in capsys.readouterr().out

    def test_info_without_pyusb(self, monkeypatch):
        """Without pyusb, ``info`` raises an ImportError with the install command."""
        monkeypatch.setattr(_usb_driver, "usb", None)

        with pytest.raises(ImportError, match="pip install pyusb"):
            Hamamatsu.info(verbose=False, backend="usb")


hardware = pytest.mark.skipif(
    not os.environ.get("SLMSUITE_TEST_HAMAMATSU_USB"),
    reason="Set SLMSUITE_TEST_HAMAMATSU_USB=1 to test the attached Hamamatsu SLM.",
)
ADDRESS_SLOT_1 = 655360
MAX_SLOT = 5
TIMING_COUNT = 20
TIMING_LIMITS_MS = {"driver": 45, "phase": 60, "switch": 5}


def open_unit(**kwargs):
    """Open the attached SLM without settle time."""
    kwargs.setdefault("settle_time_s", 0)
    kwargs.setdefault("gpu", False)
    return Hamamatsu(backend="usb", **kwargs)


def park(slm):
    """Leave a zero frame displayed from slot 0, as the hardware tests promise."""
    slm.set_phase(np.zeros(slm.shape, dtype=np.uint8), slot_number=0)


def display_address(slm):
    """Register 0x44, the displayed word address, read through the controller."""
    return slm._driver._controller.read_register(0x44)


def median_ms(function):
    """Median wall time of ``TIMING_COUNT`` calls in milliseconds."""
    times = []
    for _ in range(TIMING_COUNT):
        start = time.perf_counter()
        function()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


@hardware
class TestHamamatsuUSBBackendHardware:
    """
    Acceptance checks on the attached X15213, enabled by ``SLMSUITE_TEST_HAMAMATSU_USB``.

    Only slots 0-5 are written, and every test leaves a zero frame displayed from slot 0.
    The timings are logged at info level. Run with ``-s`` to see the temperatures.
    """

    @pytest.fixture(autouse=True)
    def require_pyusb(self):
        """Skip without pyusb."""
        pytest.importorskip("usb")

    @pytest.fixture(autouse=True)
    def cdb_log(self, monkeypatch):
        """Log every CDB of the test and check that all frame memory writes hit slots 0-5."""
        log = []
        command = _BulkOnlyTransport.command

        def logged(self, cdb, *args, **kwargs):
            log.append(cdb)
            return command(self, cdb, *args, **kwargs)

        monkeypatch.setattr(_BulkOnlyTransport, "command", logged)
        yield log
        unit = SimpleNamespace(cdbs=log)
        assert_writes_are_safe(unit)
        assert all(slot <= MAX_SLOT for slot in ddr_write_slots(unit))

    @pytest.fixture
    def slm(self):
        """An open SLM that is parked and closed afterwards."""
        slm = open_unit()
        yield slm
        park(slm)
        slm.close()

    def test_open(self):
        """The SLM opens with the right shape, bit depth and serial, and ``info`` lists it."""
        listed = Hamamatsu.info(verbose=False, backend="usb")
        slm = open_unit()
        try:
            assert slm.shape == (1024, 1272)
            assert slm.bitdepth == 8
            assert re.fullmatch(r"LSH\d{7}", slm.serial_number)
            assert any(serial == slm.serial_number for (_bus, _address, serial) in listed)
        finally:
            park(slm)
            slm.close()

    def test_status(self, slm, subtests):
        """Temperatures are plausible and the status registers are integers."""
        (head, controller) = slm.get_temperature()
        print(f"temperatures: head {head:.2f} C, controller {controller:.2f} C")

        with subtests.test("head temperature"):
            assert 10 <= head <= 50

        with subtests.test("controller temperature"):
            assert 20 <= controller <= 80

        with subtests.test("led and io"):
            assert isinstance(slm.get_led_status(), int)
            assert isinstance(slm.get_io_status(), int)

    def test_readback(self, slm, subtests):
        """Frames written with ``set_phase`` read back identically, in alternating slots."""
        frames = [random_frame(10), random_frame(11)]

        slm.set_phase(frames[0])
        first = display_address(slm)
        shown_first = slm.get_display()
        slm.set_phase(frames[1])
        second = display_address(slm)
        shown_second = slm.get_display()

        with subtests.test("first frame is displayed and identical"):
            assert np.array_equal(shown_first, frames[0])

        with subtests.test("second frame is displayed and identical"):
            assert np.array_equal(shown_second, frames[1])

        with subtests.test("register 0x44 alternates between slots 0 and 1"):
            assert {first, second} == {0, ADDRESS_SLOT_1}

        with subtests.test("the other buffer slot kept the first frame"):
            slm.set_slot_number(0 if second == ADDRESS_SLOT_1 else 1)
            assert np.array_equal(slm.get_display(), frames[0])

    def test_explicit_slot(self, slm, subtests):
        """Slot 5 can be written and displayed, and slot 0 shown again afterwards."""
        buffered = random_frame(12)
        frame = random_frame(13)
        slm.set_phase(buffered, slot_number=0)

        slm.set_phase(frame, slot_number=5)

        with subtests.test("slot 5 is displayed and identical"):
            assert np.array_equal(slm.get_display(), frame)

        slm.set_slot_number(0)

        with subtests.test("slot 0 is displayed again"):
            assert np.array_equal(slm.get_display(), buffered)

    def test_preload(self, slm, subtests):
        """Slots 2-5 can be preloaded, then shown with a cached switch."""
        slots = (2, 3, 4, 5)
        frames = {slot: random_frame(40 + slot) for slot in slots}
        slm.set_phase(random_frame(39))
        before = display_address(slm)

        for slot in slots:
            slm.preload(frames[slot], slot)
        after = display_address(slm)

        with subtests.test("register 0x44 is unchanged by the preloads"):
            assert after == before

        with subtests.test("slots 0 and 1 are refused"):
            for slot in (0, 1):
                with pytest.raises(ValueError, match="slot"):
                    slm.preload(frames[2], slot)

        times = []
        for _ in range(TIMING_COUNT):
            for slot in slots:
                start = time.perf_counter()
                slm.set_slot_number(slot)
                times.append((time.perf_counter() - start) * 1e3)
        median = statistics.median(times)
        logging.getLogger(__name__).info("median cached switch: %.1f ms (limit 5 ms)", median)

        for slot in slots:
            slm.set_slot_number(slot)
            with subtests.test(f"slot {slot} reads back"):
                assert np.array_equal(slm.get_display(), frames[slot])
                assert np.array_equal(slm.display, frames[slot])

        with subtests.test("median cached switch"):
            assert median < 5

    def test_timing(self, slm, subtests):
        """Median driver write, phase write and slot switch stay under their limits."""
        logger = logging.getLogger(__name__)
        integers = random_frame(14)
        phase = np.random.default_rng(15).random(slm.shape) * 2 * np.pi
        # set_phase(uint8) also computes and stores the equivalent float phase, which adds about
        # 13 ms in the base class. It is logged only, and the driver path is asserted instead.
        timings = {
            "set_phase uint8": median_ms(lambda: slm.set_phase(integers)),
            "driver": median_ms(lambda: slm._set_phase_hw(integers)),
            "phase": median_ms(lambda: slm.set_phase(phase, phase_correct=False)),
            "switch": median_ms(lambda: slm.set_slot_number(0)),
        }
        for name, value in timings.items():
            limit = TIMING_LIMITS_MS.get(name)
            logger.info(
                "median %s: %.1f ms%s", name, value, "" if limit is None else f" (limit {limit} ms)"
            )

        for name, limit in TIMING_LIMITS_MS.items():
            with subtests.test(name):
                assert timings[name] < limit

    def test_base_class_self_test(self, slm):
        """The base class hardware self-test passes."""
        assert slm.test() is True

    def test_temperature_polling_during_uploads(self, slm):
        """Polling the temperature from a thread does not corrupt uploads."""
        stop = threading.Event()
        (polls, errors) = ([], [])

        def poll():
            while not stop.is_set():
                try:
                    polls.append(slm.get_temperature())
                except Exception as error:
                    errors.append(error)
                    return

        thread = threading.Thread(target=poll)
        thread.start()
        try:
            for seed in range(20, 30):
                frame = random_frame(seed)
                slm.set_phase(frame)
                assert np.array_equal(slm.get_display(), frame)
        finally:
            stop.set()
            thread.join()

        assert errors == []
        assert len(polls) > 0

    def test_close_and_reopen(self):
        """Closing twice is fine, a reopen works, and a second instance is refused."""
        first = open_unit()
        with pytest.raises(RuntimeError, match="in use"):
            open_unit()
        first.close()
        first.close()

        second = open_unit()
        try:
            assert second.get_display().shape == (1024, 1272)
        finally:
            park(second)
            second.close()
