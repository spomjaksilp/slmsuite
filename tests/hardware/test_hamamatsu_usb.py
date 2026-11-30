"""
Unit tests for the Hamamatsu USB driver, run against a fake pyusb device.
"""

import struct
from array import array
from types import SimpleNamespace

import numpy as np
import pytest

import slmsuite.hardware.slms.hamamatsu_usb as hamamatsu_usb
from slmsuite.hardware.slms.hamamatsu_usb import _BulkOnlyTransport, _cdb, _Controller, _Geometry

EP_OUT = 0x01
EP_IN = 0x81
BLOCK = 512


class FakeUSBError(Exception):
    """Stands in for ``usb.core.USBError``."""


class FakeUSBTimeoutError(FakeUSBError):
    """Stands in for ``usb.core.USBTimeoutError``."""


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
    released = []
    usb = SimpleNamespace(
        core=SimpleNamespace(
            find=lambda **kwargs: None,
            USBError=FakeUSBError,
            USBTimeoutError=FakeUSBTimeoutError,
        ),
        util=SimpleNamespace(
            claim_interface=lambda dev, interface: None,
            release_interface=lambda dev, interface: released.append(("release", interface)),
            dispose_resources=lambda dev: released.append(("dispose",)),
        ),
    )
    monkeypatch.setattr(hamamatsu_usb, "usb", usb)
    usb.released = released
    return usb


def make_transport(fake_usb, fault=None, **kwargs):
    """A transport on a fresh fake device."""
    device = FakeDevice(fault)
    return (_BulkOnlyTransport(device, **kwargs), device)


CBW_PREFIX = "55534243"
CDB_READ = "c0020000011000000100"
CDB_WRITE = "c1020000011200000100"
CDB_PAD = "000000000000"


class TestBulkOnlyTransport:
    """CBW and CSW framing and error recovery of the bulk-only transport."""

    def test_cdb_layout(self):
        """The CDB is 10 bytes, big-endian, with the block count at bytes 7-8."""
        assert _cdb(0xC0, 2, 0x110, 1).hex() == CDB_READ

    def test_cbw_layout(self, fake_usb, subtests):
        """The CBW bytes match hand-computed hex, and the tag wraps at 2**32."""
        (transport, device) = make_transport(fake_usb, first_tag=0xFFFFFFFE)

        with subtests.test("read: tag, length 512, IN flag"):
            transport.command(_cdb(0xC0, 2, 0x110, 1), data_in=BLOCK)
            expected = CBW_PREFIX + "feffffff" + "00020000" + "80" + "00" + "0a" + CDB_READ
            assert device.last_cbw.hex() == expected + CDB_PAD

        with subtests.test("write: next tag, length 512, OUT flag"):
            transport.command(_cdb(0xC1, 2, 0x112, 1), data_out=bytes(BLOCK))
            expected = CBW_PREFIX + "ffffffff" + "00020000" + "00" + "00" + "0a" + CDB_WRITE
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

    def __init__(self, head_1272=True, fault=None):
        super().__init__(fault)
        self.regs = {0x13C: 1 if head_1272 else 0, 0x128: 0x10}
        self.ddr = {}
        self.sd = {0x5000: b"LSH0000000\0".ljust(BLOCK, b"\0")}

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

        with subtests.test("beyond the last slot"):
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
