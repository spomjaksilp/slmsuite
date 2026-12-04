"""
SLM interface for SLMs shared via `HEROS <https://gitlab.com/atomiq-project/heros>`_.

This module wraps a remote SLM HERO, for instance the Hamamatsu running in a BOSS
container, such that it can be used as a drop-in :class:`~slmsuite.hardware.slms.slm.SLM`,
e.g. inside a :class:`~slmsuite.hardware.cameraslms.FourierSLM`. It is the SLM counterpart
of :class:`~slmsuite.hardware.cameras.heros.HerosCamera`.

Why not use the RemoteHERO directly
-----------------------------------
A ``RemoteHERO`` passed to :class:`~slmsuite.hardware.cameraslms.FourierSLM` fails in
three ways. ``slm.xp`` and ``slm.aperture`` arrive as opaque references, so routines such
as :class:`~slmsuite.holography.algorithms.CompressedSpotHologram` fail on
``slm.aperture``. Every read of ``slm.grid`` moves several megabytes. Item assignment such
as ``slm.source["phase"] = x`` changes a local copy of the dictionary, not the remote.

Model
-----
:class:`HerosSLM` is a local :class:`~slmsuite.hardware.slms.slm.SLM` that keeps all
slmsuite state: grid, aperture, source, ``xp``, ``phase`` and ``display``. The remote is
only a frame sink. The geometry is read from the remote once, in the constructor. Each
:meth:`~slmsuite.hardware.slms.slm.SLM.set_phase` call computes the integer ``display``
locally and sends it to the remote's ``_set_phase_hw``. This is the same contract as
:class:`~slmsuite.hardware.slms.remote.RemoteSLM`, with HEROS as the transport.

Deployment
----------
The remote forwards ``_set_phase_hw`` only if the BOSS configuration marks it with
``force_remote``. Append this entry to the existing ``extra_decorators`` list of the device JSON:

.. code-block:: json

    ["_set_phase_hw", "heros.inspect.force_remote"]

The geometry is read from class-level annotated attributes of the remote's slmsuite
(``shape``, ``bitdepth``, ``pitch_um``, ``wav_um``, ``wav_design_um``, ``settle_time_s``,
and ``name`` if the HERO has no ``_name``). A remote without annotations needs these
passed to the constructor. :meth:`~HerosSLM.set_slot_number` also reads ``display``, see
below.

Corrections
-----------
Corrections live on the local object, not on the remote. Set the vendor correction with
``load_vendor_phase_correction``, assign ``slm.source["phase"] = ...``, or call
``slm.update_source({...})`` where the slmsuite version has it. The local correction is
applied to every frame before it is sent. The remote's own ``source`` is never read or
used, so changing it, for instance with ``slm.remote.update_source``, has no effect on the
frames that :class:`HerosSLM` sends.

Hamamatsu calls
---------------
:meth:`~HerosSLM.preload`, :meth:`~HerosSLM.set_slot_number`,
:meth:`~HerosSLM.get_display`, :meth:`~HerosSLM.get_temperature`,
:meth:`~HerosSLM.get_led_status` and :meth:`~HerosSLM.get_io_status` are passed through to
a remote that provides them. Each is an explicit method, and calling one on a remote
without it raises :class:`NotImplementedError`. This module does not import the Hamamatsu
driver.

:meth:`~HerosSLM.set_slot_number` needs more than the method. The remote's
``set_slot_number`` must refresh a ``display`` attribute that the remote exposes, so a
Hamamatsu driver needs a ``set_slot_number`` that updates ``display`` and, for
:meth:`~HerosSLM.preload`, a ``preload`` method.

:meth:`~HerosSLM.preload` computes the frame locally, so the local correction applies, and
sends it to the remote. :meth:`~HerosSLM.set_slot_number` switches the remote and then copies
the remote's ``display`` (one frame transfer) to the local :attr:`~HerosSLM.display`, from
which :attr:`~HerosSLM.phase` follows. If the remote's ``display`` is stale, the local one is
too. :meth:`~HerosSLM.get_display` reads the frame back from the hardware.

Settling
--------
:meth:`~slmsuite.hardware.slms.slm.SLM.set_phase` waits for ``settle_time_s`` locally,
after the remote write has returned.

.. important::
    ``heros`` is an optional dependency. It is only needed to construct a
    :class:`HerosSLM` from a HERO name. Passing a ``RemoteHERO`` object works without it.
"""

import numpy as np

from slmsuite._logging import make_logger
from slmsuite.hardware.slms.slm import SLM
from slmsuite.misc.xp import as_numpy

logger = make_logger(__name__)

try:
    from heros import RemoteHERO
except ImportError:
    # No module-level warning: a missing heros only matters if the user passes a HERO
    # name instead of a proxy object, which raises an ImportError in __init__.
    RemoteHERO = None

_FORCE_REMOTE_LINE = '["_set_phase_hw", "heros.inspect.force_remote"]'


class HerosSLM(SLM):
    """
    Wraps a remote SLM HERO as a local :mod:`slmsuite` SLM.

    Attributes
    ----------
    remote : heros.RemoteHERO
        The remote SLM proxy. Device-specific functionality of the remote remains
        directly accessible through this attribute.
    """

    ### Initialization and termination

    def __init__(
        self,
        slm,
        name: str | None = None,
        resolution: tuple[int, int] | None = None,
        bitdepth: int | None = None,
        pitch_um: float | tuple[float, float] | None = None,
        wav_um: float | None = None,
        wav_design_um: float | None = None,
        settle_time_s: float | None = None,
        gpu: bool | None = None,
    ):
        """
        Initializes a local SLM that drives a remote SLM HERO.

        The geometry arguments left as ``None`` are read once from the remote.

        Parameters
        ----------
        slm : heros.RemoteHERO OR str
            Either a ``RemoteHERO`` proxy of an SLM, or the HERO name as a string, in
            which case the proxy is constructed here.
        name : str OR None
            Name of this SLM. Defaults to the HERO name.
        resolution : (int, int) OR None
            ``(width, height)`` of the SLM. Defaults to ``shape[::-1]`` of the remote.
        bitdepth : int OR None
            Bit depth of the SLM. Defaults to the remote value.
        pitch_um : float OR (float, float) OR None
            Pixel pitch in microns. Defaults to the remote value.
        wav_um : float OR None
            Wavelength of operation in microns. Defaults to the remote value.
        wav_design_um : float OR None
            Design wavelength in microns. Defaults to the remote value.
        settle_time_s : float OR None
            Settle time in seconds. Defaults to the remote value.
        gpu : bool OR None
            See :meth:`~slmsuite.hardware.slms.slm.SLM.__init__`.

        Raises
        ------
        ImportError
            If ``slm`` is a name and ``heros`` is not installed.
        AttributeError
            If a geometry value is neither passed nor exposed by the remote, or if the
            remote does not forward ``_set_phase_hw``.
        """
        if isinstance(slm, str):
            if RemoteHERO is None:
                raise ImportError(
                    "heros is required to construct a RemoteHERO from a name. "
                    "Install via `pip install heros`, or pass a proxy object directly."
                )
            logger.debug("Connecting to remote SLM HERO '%s'...", slm)
            slm = RemoteHERO(slm)
        self.remote = slm

        if not callable(getattr(slm, "_set_phase_hw", None)):
            raise AttributeError(
                "The remote SLM does not forward '_set_phase_hw'. Add the line "
                f"{_FORCE_REMOTE_LINE} to the 'extra_decorators' of the device JSON."
            )

        def read(attribute, value):
            if value is not None:
                return value
            try:
                return getattr(slm, attribute)
            except AttributeError as error:
                raise AttributeError(
                    f"The remote SLM does not expose '{attribute}'. Its slmsuite must "
                    "expose class-level annotations, or the value must be passed explicitly."
                ) from error

        if name is None:
            try:
                name = slm._name
            except AttributeError:
                name = read("name", None)
        if resolution is None:
            resolution = tuple(int(n) for n in read("shape", None))[::-1]

        super().__init__(
            resolution,
            bitdepth=int(read("bitdepth", bitdepth)),
            name=name,
            wav_um=read("wav_um", wav_um),
            wav_design_um=read("wav_design_um", wav_design_um),
            pitch_um=read("pitch_um", pitch_um),
            settle_time_s=read("settle_time_s", settle_time_s),
            gpu=gpu,
        )
        # scratch phase and display buffers for preload, allocated on first use
        self._scratch = None

    def close(self):
        """
        Does nothing. The remote HERO is shared, so it is neither closed nor changed.
        """

    ### Hardware interface

    def _set_phase_hw(self, display, **kwargs):
        """
        Sends the integer ``display`` to the remote's ``_set_phase_hw``.

        Parameters
        ----------
        display : numpy.ndarray OR cupy.ndarray
            Integer data to display on the SLM. See
            :meth:`~slmsuite.hardware.slms.slm.SLM._set_phase_hw`.
        **kwargs
            Forwarded to the remote, e.g. ``slot_number`` for a Hamamatsu.
        """
        self.remote._set_phase_hw(as_numpy(display), **kwargs)

    ### Hamamatsu pass-through

    def _remote_method(self, name):
        """
        Returns the method ``name`` of the remote.

        Raises
        ------
        NotImplementedError
            If the remote does not provide the method.
        """
        try:
            return getattr(self.remote, name)
        except AttributeError as error:
            raise NotImplementedError(
                f"The remote SLM does not provide '{name}'. It needs a remote that "
                "provides it, such as a Hamamatsu."
            ) from error

    def preload(self, phase, slot_number, phase_correct=None):
        """
        Writes a frame to a slot of the remote's frame memory without displaying it.

        The frame is computed locally, exactly as :meth:`~slmsuite.hardware.slms.slm.SLM.set_phase`
        computes it, including the local correction. Only the finished integer frame is sent
        to the remote's ``preload``. The remote writes the frame to the slot. The remote keeps
        showing the same slot, and its ``phase`` and ``display`` do not change. Neither do
        the local :attr:`phase` and :attr:`display`.

        Parameters
        ----------
        phase : numpy.ndarray OR cupy.ndarray OR None
            Phase in radians, or integer data of :attr:`dtype` to write directly. See
            :meth:`~slmsuite.hardware.slms.slm.SLM.set_phase`.
        slot_number : int
            The slot to write.
        phase_correct : bool OR None
            Whether to add the local wavefront correction. See
            :meth:`~slmsuite.hardware.slms.slm.SLM.set_phase`.

        Raises
        ------
        ValueError
            From the remote, if the slot is outside the frame memory, a buffer slot or the
            displayed slot. Nothing is written.
        NotImplementedError
            If the remote has no ``preload``.
        """
        method = self._remote_method("preload")
        (phase_state, display_state) = (self.phase, self.display)
        if self._scratch is None:
            self._scratch = (self.xp.empty_like(phase_state), self.xp.empty_like(display_state))
        (self.phase, self.display) = self._scratch
        try:
            frame = as_numpy(self._set_phase_sw(phase, phase_correct))
        finally:
            (self.phase, self.display) = (phase_state, display_state)
        method(frame, slot_number)

    def set_slot_number(self, slot_number=0):
        """
        Displays the frame stored in a slot of the remote's frame memory.

        The remote switches its display to the slot and updates its own ``phase`` and
        ``display``. Then :attr:`display` is copied from the remote's ``display``, which
        transfers one frame, and :attr:`phase` is set to the phase that the frame
        realizes. This is the quantized phase from ``_gray2phase``, which can differ by one
        grayscale level from the phase that
        :meth:`~slmsuite.hardware.slms.slm.SLM.set_phase` stores. The viewer is rendered if
        there is one. If the remote's ``display`` is stale, the local state is stale too.

        The remote must provide ``set_slot_number``, and that method must refresh an
        exposed ``display`` attribute.

        Parameters
        ----------
        slot_number : int
            The number of the frame memory slot. Defaults to 0.

        Raises
        ------
        ValueError
            From the remote, if the slot is outside the frame memory.
        NotImplementedError
            If the remote has no ``set_slot_number``, or if it has one but exposes no
            readable ``display``. In the second case the slot has already been switched on
            the remote, and the local state is unchanged.
        """
        self._remote_method("set_slot_number")(slot_number)
        xp = self.xp
        try:
            remote_display = self.remote.display
        except AttributeError as error:
            raise NotImplementedError(
                "The slot was switched on the remote, but its display could not be read. "
                "The remote must expose a 'display' attribute that its set_slot_number "
                "refreshes."
            ) from error
        self.display = xp.array(remote_display, dtype=self.dtype)
        table = self._gray2phase(xp.arange(self.bitresolution))
        self.phase = table[self.display]
        if self.viewer is not None:
            self.viewer.render(self._viewer_frame)

    def get_display(self):
        """
        Reads the displayed pattern back from the remote SLM. No state changes.

        Returns
        -------
        numpy.ndarray
            A writable copy of the integer frame, of shape :attr:`shape`.

        Raises
        ------
        NotImplementedError
            If the remote has no ``get_display``.
        """
        return np.array(self._remote_method("get_display")())

    def get_temperature(self):
        """
        Reads the temperature of the remote SLM head and controller.

        Returns
        -------
        (float, float)
            Head and controller temperature in degrees Celsius.

        Raises
        ------
        NotImplementedError
            If the remote has no ``get_temperature``.
        """
        return tuple(float(t) for t in self._remote_method("get_temperature")())

    def get_led_status(self):
        """
        Reads the raw LED status value of the remote controller.

        Returns
        -------
        int
            The status bits as an integer.

        Raises
        ------
        NotImplementedError
            If the remote has no ``get_led_status``.
        """
        return int(self._remote_method("get_led_status")())

    def get_io_status(self):
        """
        Reads the raw IO status value of the remote controller.

        Returns
        -------
        int
            The status bits as an integer.

        Raises
        ------
        NotImplementedError
            If the remote has no ``get_io_status``.
        """
        return int(self._remote_method("get_io_status")())
