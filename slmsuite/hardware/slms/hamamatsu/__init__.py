"""
Hardware control for Hamamatsu SLMs in USB/Trigger mode.
For DVI mode, reset the SLM to DVI mode externally and
project information onto the appropriate screen using
:class:`~slmsuite.hardware.slms.screenmirrored.ScreenMirrored`.
Tested with Hamamatsu LCOS-SLM X15213.

Note
~~~~
On Linux, see :mod:`~slmsuite.hardware.slms.hamamatsu_usb` for a driver that does not need the
vendor DLLs.

Important
~~~~~~~~~
:class:`.Hamamatsu` requires dynamically linked libraries from Hamamatsu to be present in the
runtime directory:

- hpkSLMdaLV.dll
- hpkSLMda.dll

These two files must be in the same directory. The DLL is loaded on first use (when a
:class:`.Hamamatsu` is constructed), not when this module is imported. It is looked up
in the working directory, next to slmsuite's ``slms`` directory, and in this package
directory. On Windows, ctypes also searches the directory of ``python.exe``; ``PATH``
is not searched. A missing DLL raises :class:`ImportError`.

Note
~~~~
Hamamatsu provides base wavefront correction accounting for the curvature of the SLM surface.
Consider loading these files via :meth:`.SLM.load_vendor_phase_correction()`

Note
~~~~
Reading/writing data to a microSD card is currently unsupported.
"""

import warnings

from slmsuite._logging import make_logger
from slmsuite.hardware.slms.hamamatsu._dll_driver import _HamamatsuDLLDriver
from slmsuite.hardware.slms.slm import SLM
from slmsuite.misc.xp import as_numpy

logger = make_logger(__name__)


class Hamamatsu(SLM):
    r"""
    Initializes an instance of a Hamamatsu SLM.

    Attributes
    ----------
    serial_number : str
        Serial number of the connected device.
    """

    def __init__(
        self,
        serial_number=None,
        wav_um=1,
        resolution=(1272, 1024),
        pitch_um=(12.5, 12.5),
        verbose=None,
        **kwargs,
    ):
        r"""
        Initializes an instance of a Hamamatsu SLM.
        Keep in mind that this initializes into USB/Trigger mode.
        For DVI mode, preset the SLM to DVI mode externally and use
        :class:`slmsuite.hardware.slms.screenmirrored.ScreenMirrored`.

        Caution
        ~~~~~~~
        This interface currently supports connecting to only one device.

        Caution
        ~~~~~~~
        The default values of ``resolution`` and ``pitch_um``
        are relative to the model LCOS-SLM X15213-02.

        Parameters
        ----------
        serial_number : str OR None
            Serial number of the connected device.
            If ``None``, the first connected device will be used.
        wav_um : float
            Wavelength of operation in microns. Defaults to 1 um.
        resolution : (int, int)
            SLM resolution as ``(width, height)``. Defaults to ``(1272, 1024)``.
        pitch_um : (float, float)
            Pixel pitch in microns. Defaults to 12.5 micron square pixels.
        verbose : None
            Ignored, with a warning. Use :func:`slmsuite.configure_logging()`
            to see the progress of initialization.
        """
        if verbose is not None:
            warnings.warn(
                "verbose is ignored; set the log level with slmsuite.configure_logging()."
            )
        self._driver = _HamamatsuDLLDriver(serial_number, resolution)
        self._driver.open()
        self.board_id = self._driver.board_id
        self.serial_number = self._driver.serial_number

        # Use the superclass to construct the other variables.
        super().__init__(
            resolution=resolution,
            bitdepth=8,  # SDK only supports 8-bit, so we're hardcoding.
            wav_um=wav_um,
            pitch_um=pitch_um,
            **kwargs,
        )

        # Zero the display using the superclass `set_phase()` function.
        self.set_phase(None)

    def _set_phase_hw(self, display, slot_number=0):
        r"""
        Hardware-specific implementation for Hamamatsu SLM devices.

        See :meth:`SLM._set_phase_hw` for the base class documentation.

        Parameters
        ----------
        display
            Integer data to display on the SLM. See :meth:`.SLM._set_phase_hw`.
        slot_number : int
            Hardware-specific implementation. The number of the frame memory
            slot where to write the pattern. The default value is 0.
            This can be passed as a ``**kwargs``argument to :meth:`set_phase()`;
            this variable may be renamed in a future slmsuite release to
            conform with eventual implementation of this feature in other SLMs.
        """
        display = as_numpy(display)  # The driver needs host memory.
        self._driver.write_slot(display, slot_number)
        # TODO: is this necessary to call every frame?
        self._driver.display_slot(slot_number)

    def set_slot_number(self, slot_number=0):
        r"""
        Switches the displayed pattern to the one in the specified slot number, from the
        frame memory. This function may be deprecated in the future.

        Parameters
        ----------
        slot_number : int
            The number of the frame memory slot. The default value is 0.
        """
        self._driver.display_slot(slot_number)

    def get_display(self):
        r"""
        Reads the current displayed pattern from the SLM.
        """
        return self._driver.read_display()

    def close(self) -> None:
        """
        Closes the connection to the SLM device.
        """
        driver = getattr(self, "_driver", None)
        if driver is not None:
            driver.close()

    def get_temperature(self):
        r"""
        Reads the temperature of the LCOS-SLM head and controller.

        Returns
        -------
        (head_temperature, controller_temperature) : (float, float)
            The temperatures of the SLM's head and controller.
        """
        return self._driver.temperature()

    def get_led_status(self):
        r"""
        Checks the lighting status of the LED.

        Returns
        -------
        led_status : list of int
            List of 10 integers representing the LED status.
        """
        return self._driver.led_status()
