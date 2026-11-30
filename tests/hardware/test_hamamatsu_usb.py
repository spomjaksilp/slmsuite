"""
Unit tests for the Hamamatsu USB driver, run against a fake pyusb device.
"""

import struct
from array import array
from types import SimpleNamespace

import pytest

import slmsuite.hardware.slms.hamamatsu_usb as hamamatsu_usb
from slmsuite.hardware.slms.hamamatsu_usb import _BulkOnlyTransport, _cdb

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
        self._check_halt(endpoint)
        if self._expect_data:
            self._timeout("data")
            if self.fault == "stall_data":
                self._expect_data = False
                self._queue = [self._csw()]
                self._halted.add(endpoint)
                raise FakeUSBError("stall")
            self.written.append(bytes(data))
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
        self._queue = ([self.pattern(length)] if length else []) + [self._csw()]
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
