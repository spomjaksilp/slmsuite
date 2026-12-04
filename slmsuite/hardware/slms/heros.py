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
``force_remote``. Add this line to the ``extra_decorators`` of the device JSON:

.. code-block:: json

    "extra_decorators": [["_set_phase_hw", "heros.inspect.force_remote"]]

The geometry is read from class-level annotated attributes of the remote's slmsuite
(``shape``, ``bitdepth``, ``pitch_um``, ``wav_um``, ``wav_design_um``, ``settle_time_s``,
and ``name`` if the HERO has no ``_name``). A remote without annotations needs these
passed to the constructor.

Corrections
-----------
Corrections live on the local object, not on the remote. Set the vendor correction with
``load_vendor_phase_correction`` or assign ``slm.source["phase"]``. The local correction
is applied to every frame before it is sent. The remote's own ``source`` is never read or
used.

Settling
--------
:meth:`~slmsuite.hardware.slms.slm.SLM.set_phase` waits for ``settle_time_s`` locally,
after the remote write has returned.

.. important::
    ``heros`` is an optional dependency. It is only needed to construct a
    :class:`HerosSLM` from a HERO name. Passing a ``RemoteHERO`` object works without it.
"""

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
            See :meth:`.SLM.__init__`.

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
            Integer data to display on the SLM. See :meth:`.SLM._set_phase_hw`.
        **kwargs
            Forwarded to the remote, e.g. ``slot_number`` for a Hamamatsu.
        """
        self.remote._set_phase_hw(as_numpy(display), **kwargs)
