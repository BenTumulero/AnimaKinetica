"""Schematic of the modelled reactor, drawn as SVG from the chosen settings.

:func:`draw_reactor_setup` shows a part only when the model uses it, so the
drawing is also a check of what a simulation includes. It works in three steps:

* :func:`_describe` translates parameters and strategies into a plain list of
  parts (:class:`_Scene`), without any drawing;
* one function per reactor type draws the vessel (``_VESSELS``);
* shared parts, such as inlets, gas supply, outlets and controls, are placed
  around the vessel.

To support a new reactor type, add its name to ``_REACTOR_NAMES`` and its
drawing function to ``_VESSELS``.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, List, NamedTuple, Optional, Tuple

from animakinetica.analysis._plot_style import COLORS, INK
from animakinetica.core.parameters import SimulationParameters
from animakinetica.models.feed_strategies import FeedStrategy
from animakinetica.models.gas_controllers import (
    GasController,
    cascade_order,
    default_gas_controller,
)
from animakinetica.models.mass_transfer import ReactorType
from animakinetica.models.odesystems import OperatingMode
from animakinetica.models.perfusion_strategies import PerfusionStrategy

__version__ = "1.0.0"

__all__ = ["draw_reactor_setup"]

_NOTE, _WALL, _CHANGED, _GAS = "#6b6b6b", "#5b6670", "#c0303f", "#6b7785"
_STREAMS = {"feed": COLORS["feed"], "medium": COLORS["batch_medium"],
            "base": COLORS["base"], "acid": COLORS["acid"],
            "harvest": COLORS["harvest"], "permeate": COLORS["permeate"]}
_LIQUID, _LIQUID_LATER = "#f3c9c4", "#fbebe8"

# Canvas (px), and the box that every cylindrical vessel fills in height.
_WIDTH, _HEIGHT = 960, 670
_CENTER, _TOP, _BOTTOM = 470, 235, 500

_REACTOR_NAMES = {
    ReactorType.STIRRED_TANK: "Stirred tank",
    ReactorType.BUBBLE_COLUMN: "Bubble column",
    ReactorType.AIRLIFT: "Airlift",
    ReactorType.ROCKING_BAG: "Rocking bag",
    ReactorType.SHAKE_FLASK: "Shake flask",
}
_FEED_WORDS = {
    FeedStrategy.CONSTANT: "constant rate",
    FeedStrategy.EXPONENTIAL: "exponential rate",
    FeedStrategy.LINEAR: "linear rate",
    FeedStrategy.CSFR: "fixed rate per cell",
    FeedStrategy.GLUCOSE_SETPOINT: "holds a glucose setpoint",
}
_PERFUSION_WORDS = {
    PerfusionStrategy.CONSTANT: "constant rate",
    PerfusionStrategy.TOXICITY_BASED_STEP: "steps with toxicity",
    PerfusionStrategy.TOXICITY_BASED_PROPORTIONAL: "proportional to toxicity",
    PerfusionStrategy.CSPR: "fixed rate per cell",
    PerfusionStrategy.GLUCOSE_SETPOINT: "holds a glucose setpoint",
}


# ------------------------------------------------------------------ description
class _Text(NamedTuple):
    """A line of text, marked when one of its parameters was changed."""

    text: str
    changed: bool = False


@dataclass
class _Part:
    """A labelled part: an inlet bottle, the gas supply, or an outlet."""

    kind: str
    title: str
    lines: List[_Text]
    hint: str
    badge: str = ""


@dataclass
class _Scene:
    """Everything the drawing shows, without positions. Volumes are in L."""

    reactor: str
    title: str
    phases: List[str]
    triggers: List[str]
    inlets: List[_Part]
    outlets: List[_Part]
    separator: Optional[_Part]
    gas: List[Tuple[str, _Text, str]]  # (name, value, badge); empty for a flask
    gas_model: str  # "well_mixed", "plug_flow", or "unlimited"
    drives: List[Tuple[_Text, str]]  # (value, badge)
    controls: List[Tuple[_Text, List[Tuple[str, str]]]]  # (title, [(badge, name)])
    probes: List[str]
    size: List[_Text]
    pressure: _Text
    incubator: _Text
    v_total: float
    v_max: float
    v_start: float
    max_label: _Text
    start_label: _Text
    grows: bool
    diameter: float
    impeller: float
    riser_fraction: float
    angle: float
    any_changed: bool = field(default=False)


def _number(value: float) -> str:
    return f"{value:,.3g}" if abs(value) < 1000 else f"{value:,.0f}"


def _volume(litres: float) -> str:
    return f"{_number(litres * 1000)} mL" if litres < 1 else f"{_number(litres)} L"


def _describe(parameters: SimulationParameters, mode: OperatingMode,
              feed: Optional[FeedStrategy], perfusion: Optional[PerfusionStrategy],
              controller: Optional[GasController], changed: frozenset) -> _Scene:
    """Translate the settings into the parts to draw."""
    marked = []

    def optional(path: str) -> Optional[float]:
        section, name = path.split(".")
        value = getattr(getattr(parameters, section, None), name, None)
        value = getattr(value, "value", value)
        return None if value is None else float(value)

    def value(path: str) -> float:
        result = optional(path)
        if result is None:
            raise ValueError(f"The reactor drawing needs the parameter '{path}'")
        return result

    def line(text: str, *paths: str) -> _Text:
        hit = not changed.isdisjoint(paths)
        marked.append(hit)
        return _Text(text, hit)

    reactor = parameters.reactor.reactor_type
    if reactor not in _VESSELS:
        raise ValueError(f"No drawing for reactor type '{reactor}'")
    flask, bag = reactor == ReactorType.SHAKE_FLASK, reactor == ReactorType.ROCKING_BAG
    order = cascade_order(controller) if controller is not None else ()
    steps = {name: str(number) for number, name in enumerate(order, 1)}

    # Phases, as create_ode_systems and the simulation loop run them.
    glucose = optional("fed_batch.C_Glc_batch_trigger")
    last = {OperatingMode.CHEMOSTAT: "Chemostat",
            OperatingMode.CONCENTRATED_FEDBATCH: "Perfusion",
            OperatingMode.CONTINUOUS_PERFUSION: "Continuous perfusion"}.get(mode)
    if mode is OperatingMode.BATCH:
        phases = ["Batch"]
    elif mode is OperatingMode.PERFUSION:
        phases, last = ["Perfusion"], "Perfusion"
    elif mode is OperatingMode.BATCH_WITH_STARTUP_FEDBATCH:
        phases = ["Batch", "Fed-batch", "Batch"]
    else:
        phases = ["Batch"] if glucose is not None else []
        phases += ["Fed-batch"] + ([last] if last else [])
    triggers = []
    for phase in phases[1:]:  # fed-batch ends when full, or earlier at a trigger
        if phase == "Fed-batch":
            triggers.append("low glucose" if glucose is None
                            else f"glucose below {_number(glucose)} mmol/L")
        elif phase == "Batch":
            triggers.append("when full, then batch after batch")
        elif phase == "Chemostat":
            cells = optional("chemostat.Xv_chemostat_trig")
            triggers.append("when full" if cells is None else
                            f"full, or cells above {_number(cells / 1e9)}\u00b710\u2079/L")
        else:
            names = [name for name, key in (("lactate", "C_Lac_pf_trig"),
                                            ("ammonia", "C_Amm_pf_trig"),
                                            ("cell", "Xv_pf_trig"))
                     if optional(f"perfusion.{key}") is not None]
            triggers.append(f"full, or {' / '.join(names)} trigger" if names
                            else "when full")

    def during(phase: str) -> List[_Text]:
        if len(phases) == 1:
            return []
        return [_Text(f"phase {'ABC'[phases.index(phase)]}")]

    def glucose_in(section: str) -> _Text:
        path = f"{section}.C_Glc_feed"
        return line(f"glucose {_number(value(path))} mmol/L", path)

    inlets, outlets, separator = [], [], None
    if "Fed-batch" in phases:
        inlets.append(_Part(
            "feed", "Feed",
            [_Text(_FEED_WORDS.get(feed, "strategy not stored")), glucose_in("fed_batch"),
             *during("Fed-batch")],
            "Fed during the fed-batch phase. The culture volume rises."))
    if "Chemostat" in phases:
        inlets.append(_Part(
            "medium", "Chemostat medium",
            [line(f"dilution {_number(value('chemostat.D'))} 1/h", "chemostat.D"),
             glucose_in("chemostat"), *during("Chemostat")],
            "Constant dilution rate. The culture volume stays constant."))
        outlets.append(_Part("harvest", "Outflow",
                             [_Text("cells and medium"), *during("Chemostat")],
                             "Leaves at the rate at which medium, base and acid enter."))
    if last in ("Perfusion", "Continuous perfusion"):
        inlets.append(_Part(
            "medium", "Perfusion medium",
            [_Text(_PERFUSION_WORDS.get(perfusion, "strategy not stored")),
             glucose_in("perfusion"), *during(last)],
            "Replaces spent medium. The culture volume stays constant."))
        kept = 100 * value("perfusion.eff_separator")
        separator = _Part(
            "permeate", "Cell separator",
            [line(f"keeps {kept:.3g} % of cells", "perfusion.eff_separator"), *during(last)],
            "Returns cells to the vessel. Spent medium leaves as permeate.")
        if last == "Continuous perfusion":
            outlets.append(_Part(
                "harvest", "Bleed",
                [line(f"{_number(value('perfusion.B'))} 1/h", "perfusion.B"), *during(last)],
                "Removes culture, with its cells, during perfusion."))
    outlets.append(_Part("harvest", "Harvest", [_Text("whole volume, end of batch")],
                         "The culture that is left at the end of the batch."))

    # pH control: inlet CO2 first, then base or acid.
    co2_low, co2_high = value("reactor.y_CO2_min"), value("reactor.y_CO2_max")
    ph_steps = [("a", "CO2 fraction")] if co2_high > co2_low else []
    base_path, acid_path = "acid_base_properties.D_base_max", "acid_base_properties.D_acid_max"
    base, acid = value(base_path), value(acid_path)
    if base > 0 or acid > 0:
        names = [name for name, rate in (("base", base), ("acid", acid)) if rate > 0]
        rates = list(dict.fromkeys(_number(rate) for rate in (base, acid) if rate > 0))
        mark = "b" if ph_steps else "a"
        inlets.append(_Part(
            names[0], " and ".join(names).capitalize(),
            [line(f"up to {' and '.join(rates)} 1/h", base_path, acid_path),
             *([_Text("only when CO2 is not enough")] if ph_steps else [])],
            "Added to hold the pH. It dilutes the culture.", mark))
        ph_steps.append((mark, " or ".join(names)))

    # Oxygen control and the gas supply. Actuators outside the cascade stay at
    # their minimum.
    def setting(name: str, unit: str, scale: float = 1.0) -> _Text:
        low_path, high_path = f"reactor.{name}_min", f"reactor.{name}_max"
        low, high = scale * value(low_path), scale * value(high_path)
        if name in steps and high > low:
            return line(f"{_number(low)}\u2013{_number(high)}{unit}", low_path, high_path)
        held = "" if flask or controller is None else " (held)"
        return line(f"{_number(low)}{unit}{held}", low_path)

    gas = []
    if not flask:
        co2 = f"{_number(100 * co2_low)}"
        if co2_high > co2_low:
            co2 += f"\u2013{_number(100 * co2_high)}"
        gas = [("flow", setting("Fg", " L/L/h"), steps.get("Fg", "")),
               ("O2", setting("y_O2", " %", 100), steps.get("y_O2", "")),
               ("CO2", line(f"{co2} %", "reactor.y_CO2_min", "reactor.y_CO2_max"),
                "a" if co2_high > co2_low else "")]

    drives, angle = [], 0.0
    drive = {ReactorType.STIRRED_TANK: "Stirrer", ReactorType.ROCKING_BAG: "Rocking",
             ReactorType.SHAKE_FLASK: "Shaking"}.get(reactor)
    if drive:
        speed = setting("N", " rpm")
        words = f"{drive} {speed.text}"
        hit = speed.changed
        if flask:
            orbit = line(f", {_number(value('reactor.shaking_diameter'))} cm orbit",
                         "reactor.shaking_diameter")
            words, hit = words + orbit.text, hit or orbit.changed
        drives.append((_Text(words, hit), steps.get("N", "")))
    if bag:
        tilt = setting("angle", "\u00b0")
        drives.append((_Text(f"Angle {tilt.text}", tilt.changed), steps.get("angle", "")))
        angle = value("reactor.angle_max" if "angle" in steps else "reactor.angle_min")

    names = {"N": "rocking rate" if bag else "stirrer speed", "Fg": "gas flow",
             "y_O2": "O2 fraction", "angle": "rocking angle"}
    controls, probes = [], []
    if order:
        setpoint = value("reactor.DO_setpoint")
        share = 100 * setpoint / value("shared_medium_properties.C_O2")
        controls.append((line(f"Oxygen, setpoint {_number(setpoint)} mmol/L "
                              f"({share:.2g} % of air saturation)", "reactor.DO_setpoint"),
                         [(steps[name], names[name]) for name in order]))
        probes.append("DO")
    elif controller is None:
        controls.append((_Text("Oxygen control was not stored with this result"), []))
    elif ph_steps:
        controls.append((_Text("Oxygen is not controlled"), []))
    if ph_steps:
        controls.append((line(f"pH, setpoint {_number(value('reactor.pH_setpoint'))}",
                              "reactor.pH_setpoint"), ph_steps))
        probes.append("pH")
    elif order or controller is None:
        controls.append((_Text("pH is not controlled"), []))
    else:
        controls.append((_Text("Nothing is controlled: oxygen and pH follow from the "
                               "culture"), []))

    # Vessel and volumes. A batch starts full.
    v_total, fill = value("reactor.V_reactor"), value("reactor.max_fill_fraction")
    v_max = v_total * fill
    start_paths = ["reactor.V_reactor", "reactor.max_fill_fraction"]
    v_start = v_max
    if mode is not OperatingMode.BATCH:
        v_start *= value("reactor.batch_init_fraction")
        start_paths.append("reactor.batch_init_fraction")
    grows = "Fed-batch" in phases and v_start < v_max * (1 - 1e-9)
    diameter = value("reactor.D_reactor")
    noun = {ReactorType.ROCKING_BAG: " bag", ReactorType.SHAKE_FLASK: " flask"}.get(reactor, "")
    size = [line(f"{_volume(v_total)}{noun}", "reactor.V_reactor")]
    if reactor in ReactorType.SPARGED:
        height = _height(v_total, diameter)
        size.append(line(f"{_number(diameter)} m wide, {_number(height)} m high",
                         "reactor.D_reactor", "reactor.V_reactor"))
    impeller = 0.0
    if reactor == ReactorType.STIRRED_TANK:
        impeller = value("reactor.d_impeller")
        size.append(line(f"impeller {_number(impeller)} m", "reactor.d_impeller"))
    riser = 0.0
    if reactor == ReactorType.AIRLIFT:
        riser = value("reactor.riser_area_fraction")
        size.append(line(f"riser {_number(100 * riser)} % of the area",
                         "reactor.riser_area_fraction"))

    balance = optional("gas_transfer.gas_balance")
    phase = getattr(parameters.gas_transfer.gas_phase, "value", None)
    gas_model = "unlimited" if balance == 0 else str(phase or "well_mixed")
    mode_name = {OperatingMode.BATCH_WITH_STARTUP_FEDBATCH: "batch with startup fed-batch",
                 OperatingMode.FEDBATCH: "fed-batch",
                 OperatingMode.CONCENTRATED_FEDBATCH: "concentrated fed-batch",
                 }.get(mode, mode.value.replace("-", " "))
    pressure = value("reactor.P_operating")
    if v_start >= v_max * (1 - 1e-9):
        start = f"full, {_volume(v_start)}"
    else:
        start = f"{'starts' if grows else 'stays'} at {_volume(v_start)}"
    scene = _Scene(
        reactor=reactor, title=f"{_REACTOR_NAMES[reactor]}, {mode_name}",
        phases=phases, triggers=triggers, inlets=inlets, outlets=outlets,
        separator=separator, gas=gas, gas_model=gas_model, drives=drives,
        controls=controls, probes=probes, size=size,
        pressure=line(f"headspace {_number(pressure)} atm", "reactor.P_operating"),
        incubator=line(f"{_number(100 * co2_low)} % CO2", "reactor.y_CO2_min"),
        v_total=v_total, v_max=v_max, v_start=v_start,
        max_label=line(f"max {_volume(v_max)}", "reactor.V_reactor",
                       "reactor.max_fill_fraction"),
        start_label=line(start, *start_paths),
        grows=grows, diameter=diameter, impeller=impeller, riser_fraction=riser,
        angle=angle)
    scene.any_changed = any(marked)
    return scene


def _height(volume: float, diameter: float) -> float:
    """Return the vessel height (m) for a volume (L) and diameter (m)."""
    return 4 * volume / 1000 / (math.pi * diameter ** 2)


# ------------------------------------------------------------------ SVG pieces
def _escape(text: str) -> str:
    text = html.escape(text)
    return text.replace("CO2", "CO\u2082").replace("O2", "O\u2082")


def _label(x: float, y: float, text: str, size: int = 13, fill: str = INK,
           anchor: str = "start", weight: int = 400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{_escape(text)}</text>')


def _heading(x: float, y: float, text: str) -> str:
    return _label(x, y, text, 14, weight=600)


def _value(x: float, y: float, item: _Text, size: int = 13, fill: str = _NOTE,
           weight: int = 400) -> str:
    if item.changed:
        return _label(x, y, f"\u25cf {item.text}", size, _CHANGED, weight=600)
    return _label(x, y, item.text, size, fill, weight=weight)


def _line(points: list, color: str, width: float = 3, arrow: bool = False,
          both: bool = False) -> str:
    path = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in points)
    marker = f"url(#setup-arrow-{color[1:]})"
    ends = f' marker-end="{marker}"' if arrow or both else ""
    ends += f' marker-start="{marker}"' if both else ""
    return (f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round"{ends}/>')


def _badge(x: float, y: float, mark: str) -> str:
    """Filled circle for an oxygen step (1, 2, 3), open for a pH step (a, b)."""
    fill, ink = (INK, "#ffffff") if mark.isdigit() else ("#ffffff", INK)
    return (f'<circle cx="{x}" cy="{y}" r="9" fill="{fill}" stroke="{INK}" '
            f'stroke-width="1.5"/>' + _label(x, y + 4.3, mark, 12, ink, "middle", 700))


def _box(x: float, y: float, width: float, height: float, color: str,
         changed: bool) -> str:
    edge, stroke = (_CHANGED, 2) if changed else ("#c9ced3", 1.2)
    return (f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="7" '
            f'fill="#ffffff" stroke="{edge}" stroke-width="{stroke}"/>'
            f'<rect x="{x}" y="{y + 7}" width="5" height="{height - 14}" rx="2.5" '
            f'fill="{color}"/>')


def _group(hint: str, body: str) -> str:
    return f"<g><title>{_escape(hint)}</title>{body}</g>"


# ------------------------------------------------------------------ vessels
class _Frame(NamedTuple):
    """Where shared parts attach to a vessel (px)."""

    left: float
    right: float
    top: float
    start_y: float
    max_y: float
    note: str = ""  # says when the proportions are not kept


def _bubbles(scene: _Scene, left: float, right: float, top: float) -> str:
    """Bubbles above the sparger. The fill stands for the oxygen left in the gas."""
    count, bottom, circles = 26, _BOTTOM - 24, []
    for index in range(count):
        rise = (index + 0.5) / count
        x = left + 8 + (index * 0.618) % 1 * (right - left - 16)
        shade = {"plug_flow": 1 - 0.92 * rise, "unlimited": 1.0}.get(scene.gas_model, 0.35)
        circles.append(f'<circle cx="{x:.1f}" cy="{bottom - rise * (bottom - top):.1f}" '
                       f'r="4" fill="{COLORS["feed"]}" fill-opacity="{shade:.2f}" '
                       f'stroke="{COLORS["feed"]}"/>')
    return "".join(circles)


def _sparger(half_width: float) -> str:
    y = _BOTTOM - 13
    return (_line([(_CENTER, _BOTTOM + 28), (_CENTER, y)], _GAS)
            + f'<path d="M{_CENTER - half_width:.1f} {y} H{_CENTER + half_width:.1f}" '
              f'stroke="{_GAS}" stroke-width="5" stroke-linecap="round"/>')


def _filled(shape: str, scene: _Scene, left: float, width: float, start_y: float,
            max_y: float, transform: str = "") -> str:
    """A vessel outline with its liquid. The paler part fills during feeding."""
    later = (f'<rect x="{left:.1f}" y="{max_y:.1f}" width="{width:.1f}" height="300" '
             f'fill="{_LIQUID_LATER}"/>' if scene.grows else "")
    return (f'<clipPath id="setup-inside"><path d="{shape}"{transform}/></clipPath>'
            f'<path d="{shape}"{transform} fill="#ffffff"/>'
            f'<g clip-path="url(#setup-inside)">{later}'
            f'<rect x="{left:.1f}" y="{start_y:.1f}" width="{width:.1f}" height="300" '
            f'fill="{_LIQUID}"/></g>'
            f'<path d="{shape}"{transform} fill="none" stroke="{_WALL}" stroke-width="3"/>')


def _cylinder(scene: _Scene, slimmest: float) -> Tuple[str, _Frame]:
    """A cylinder in proportion, up to ``slimmest`` times as high as wide."""
    ratio = _height(scene.v_total, scene.diameter) / scene.diameter
    height = _BOTTOM - _TOP
    width = height / min(max(ratio, 0.9), slimmest)
    left, right = _CENTER - width / 2, _CENTER + width / 2
    start_y = _BOTTOM - height * scene.v_start / scene.v_total
    max_y = _BOTTOM - height * scene.v_max / scene.v_total
    shape = (f"M{left:.1f} {_TOP + 14} Q{left:.1f} {_TOP} {left + 14:.1f} {_TOP} "
             f"H{right - 14:.1f} Q{right:.1f} {_TOP} {right:.1f} {_TOP + 14} "
             f"V{_BOTTOM - 22} Q{right:.1f} {_BOTTOM} {right - 26:.1f} {_BOTTOM} "
             f"H{left + 26:.1f} Q{left:.1f} {_BOTTOM} {left:.1f} {_BOTTOM - 22} Z")
    note = ("drawn wider than it is" if ratio > slimmest
            else "drawn narrower than it is" if ratio < 0.9 else "")
    return (_filled(shape, scene, left, width, start_y, max_y),
            _Frame(left, right, _TOP, start_y, max_y, note))


def _surface(scene: _Scene, frame: _Frame) -> float:
    return frame.max_y if scene.grows else frame.start_y


def _draw_stirred_tank(scene: _Scene) -> Tuple[str, _Frame]:
    body, frame = _cylinder(scene, 2.0)
    width = frame.right - frame.left
    half = min(width * scene.impeller / scene.diameter, width - 12) / 2
    y = _BOTTOM - 38
    blades = "".join(f'<rect x="{x - 4:.1f}" y="{y - 9}" width="8" height="18" fill="{INK}"/>'
                     for x in (_CENTER - half + 4, _CENTER + half - 4))
    motor = (f'<rect x="{_CENTER - 17}" y="{_TOP - 36}" width="34" height="26" rx="4" '
             f'fill="{INK}"/>' + _label(_CENTER, _TOP - 18.5, "M", 13, "#ffffff", "middle", 700))
    body += (_sparger(width * 0.2)
             + _bubbles(scene, frame.left + 8, frame.right - 8, _surface(scene, frame) + 8)
             + _line([(_CENTER, _TOP - 14), (_CENTER, y)], INK, 4)
             + _line([(_CENTER - half, y), (_CENTER + half, y)], INK) + blades + motor)
    return body, frame


def _draw_bubble_column(scene: _Scene) -> Tuple[str, _Frame]:
    body, frame = _cylinder(scene, 2.3)
    body += _sparger((frame.right - frame.left) / 2 - 18)
    body += _bubbles(scene, frame.left + 4, frame.right - 4, _surface(scene, frame) + 8)
    return body, frame


def _draw_airlift(scene: _Scene) -> Tuple[str, _Frame]:
    """A central riser; as in the model, the downcomer holds no bubbles."""
    body, frame = _cylinder(scene, 2.3)
    width, surface = frame.right - frame.left, _surface(scene, frame)
    half = width * math.sqrt(scene.riser_fraction) / 2
    body += _sparger(half * 0.7)
    body += _bubbles(scene, _CENTER - half, _CENTER + half, surface + 8)
    low, high = _BOTTOM - 26, min(surface + 18, _BOTTOM - 40)
    for side in (-1, 1):
        x = _CENTER + side * half
        body += _line([(x, high), (x, low)], _WALL)
        x = _CENTER + side * (half + width / 2) / 2
        if _BOTTOM - 66 > high + 20 and width / 2 - half > 10:
            body += _line([(x, high + 4), (x, _BOTTOM - 66)], INK, 2, arrow=True)
    return body, frame


def _draw_rocking_bag(scene: _Scene) -> Tuple[str, _Frame]:
    center, middle, width, height = _CENTER + 20, 380, 290, 118
    left, right = center - width / 2, center + width / 2
    top, bottom, plate = middle - height / 2, middle + height / 2, middle + height / 2 + 8
    shape = (f"M{left + 56} {top} H{right - 56} C{right + 8} {top} {right + 8} {bottom} "
             f"{right - 56} {bottom} H{left + 56} C{left - 8} {bottom} {left - 8} {top} "
             f"{left + 56} {top} Z")
    turn = f' transform="rotate({-scene.angle:.2f} {center} {middle})"'
    start_y = bottom - height * scene.v_start / scene.v_total
    max_y = bottom - height * scene.v_max / scene.v_total
    body = _filled(shape, scene, left - 20, width + 40, start_y, max_y, turn)
    body += (f'<path d="M{left} {plate} H{right}"{turn} stroke="{INK}" stroke-width="7" '
             f'stroke-linecap="round"/>'
             f'<path d="M{center} {plate + 4} L{center - 24} {plate + 42} '
             f'H{center + 24} Z" fill="{INK}"/>')
    body += _line([(left - 12, plate + 12), (left - 12, plate + 60)], INK, 2, both=True)
    return body, _Frame(left + 62, right - 20, top - 2, start_y, max_y)


def _draw_shake_flask(scene: _Scene) -> Tuple[str, _Frame]:
    top, base, neck, half = 268, 480, 24, 92
    shoulder = top + 55
    shape = (f"M{_CENTER - neck} {top} V{shoulder} L{_CENTER - half} {base - 16} "
             f"Q{_CENTER - half - 4} {base} {_CENTER - half + 14} {base} "
             f"H{_CENTER + half - 14} Q{_CENTER + half + 4} {base} {_CENTER + half} "
             f"{base - 16} L{_CENTER + neck} {shoulder} V{top}")
    # Liquid height at which a cone holds this share of the flask volume.
    full = 1 - (neck / half) ** 3
    share = min(scene.v_start / scene.v_total, 1.0)
    depth = (1 - (1 - share * full) ** (1 / 3)) / (1 - neck / half)
    max_share = min(scene.v_max / scene.v_total, 1.0)
    max_depth = (1 - (1 - max_share * full) ** (1 / 3)) / (1 - neck / half)
    start_y, max_y = (base - (base - shoulder) * part for part in (depth, max_depth))
    left = _CENTER - 170
    body = (f'<rect x="{left}" y="208" width="340" height="318" rx="12" fill="#f7f8f9" '
            f'stroke="{_GAS}" stroke-width="2" stroke-dasharray="7 5"/>'
            + _heading(left + 12, 228, "Incubator")
            + _value(left + 12, 245, scene.incubator)
            + _label(_CENTER + 60, 245, "closure", fill=_NOTE)
            + _filled(shape, scene, _CENTER - half - 5, 2 * half + 10, start_y, max_y)
            + f'<rect x="{_CENTER - neck - 6}" y="{top - 16}" width="{2 * neck + 12}" '
              f'height="18" rx="3" fill="{_WALL}"/>'
              f'<path d="M{_CENTER - 110} {base + 8} H{_CENTER + 110}" stroke="{INK}" '
              f'stroke-width="7" stroke-linecap="round"/>')
    body += _line([(_CENTER - 62, base + 19), (_CENTER + 62, base + 19)], INK, 2, both=True)
    body += _line([(_CENTER + 48, top + 6), (_CENTER + 48, top - 34)], _GAS, 2, arrow=True)
    body += _line([(_CENTER - 48, top - 34), (_CENTER - 48, top + 6)], _GAS, 2, arrow=True)
    return body, _Frame(_CENTER - neck, _CENTER + half, top - 16, start_y, max_y)


_VESSELS = {
    ReactorType.STIRRED_TANK: _draw_stirred_tank,
    ReactorType.BUBBLE_COLUMN: _draw_bubble_column,
    ReactorType.AIRLIFT: _draw_airlift,
    ReactorType.ROCKING_BAG: _draw_rocking_bag,
    ReactorType.SHAKE_FLASK: _draw_shake_flask,
}


# ------------------------------------------------------------------ shared parts
def _draw_header(scene: _Scene) -> str:
    out = _label(30, 34, scene.title, 20, weight=700)
    if scene.any_changed:
        out += _label(_WIDTH - 30, 34, "\u25cf changed from the preset", 13, _CHANGED,
                      "end", 600)
    x = 30.0
    for index, phase in enumerate(scene.phases):
        name = phase if len(scene.phases) == 1 else f"{'ABC'[index]}  {phase}"
        width = 22 + 7.6 * len(name)
        out += (f'<rect x="{x:.1f}" y="50" width="{width:.0f}" height="26" rx="13" '
                f'fill="#eef0f2"/>' + _label(x + width / 2, 67.5, name, 13, INK, "middle", 600))
        x += width
        if index < len(scene.triggers):
            text = scene.triggers[index]
            out += _label(x + 10, 67.5, text, 12, _NOTE)
            x += 6 * len(text) + 40
            out += _line([(x - 22, 63), (x - 8, 63)], INK, 1.6, arrow=True)
    return out


def _draw_inlets(scene: _Scene, frame: _Frame) -> str:
    """Bottles on the left. Each pipe has its own lane, so that none cross."""
    flask, bag = (scene.reactor == ReactorType.SHAKE_FLASK,
                  scene.reactor == ReactorType.ROCKING_BAG)
    count = len(scene.inlets) + bag
    first = frame.left + (0.46 if bag else 0.40) * (frame.right - frame.left)
    if scene.reactor == ReactorType.STIRRED_TANK:
        first = min(first, _CENTER - 28)  # clear of the motor
    step = min(26.0, (first - frame.left - 10) / max(count - 1, 1))
    if flask:
        first, step = _CENTER + 12, 12.0
    end = frame.top + (0 if flask else 24)

    def pipe(index: int, start_y: float, color: str) -> str:
        entry, riser, lane = first - index * step, 246 + 14 * index, 140 + 16 * index
        points = [(232, start_y)]
        if index:
            points += [(riser, start_y), (riser, lane), (entry, lane)]
        else:
            points += [(entry, start_y)]
        return _line([*points, (entry, end)], color, arrow=True)

    out, y = "", 100.0
    for index, part in enumerate(scene.inlets):
        height, color = 28 + 17 * len(part.lines), _STREAMS[part.kind]
        body = _box(30, y, 200, height, color, any(t.changed for t in part.lines))
        body += _heading(46, y + 20, part.title)
        body += "".join(_value(46, y + 38 + 17 * row, text)
                        for row, text in enumerate(part.lines))
        if part.badge:
            body += _badge(214, y + 16, part.badge)
        out += _group(part.hint, body + pipe(index, y + height / 2, color))
        y += height + 9
    if not scene.gas:
        return out

    y = 452
    body = _box(30, y, 200, 92, _GAS, any(text.changed for _, text, _ in scene.gas))
    body += _heading(46, y + 20, "Gas to headspace" if bag else "Gas supply")
    for row, (name, text, mark) in enumerate(scene.gas):
        body += _label(46, y + 41 + 19 * row, name) + _value(80, y + 41 + 19 * row, text)
        if mark:
            body += _badge(214, y + 36.5 + 19 * row, mark)
    body += (pipe(count - 1, y + 46, _GAS) if bag
             else _line([(232, _BOTTOM + 28), (_CENTER, _BOTTOM + 28)], _GAS))
    return out + _group("Inlet gas. Settings marked (held) stay at their minimum.", body)


def _draw_drives(scene: _Scene) -> str:
    x, y = {ReactorType.STIRRED_TANK: (_CENTER + 26, _TOP - 20),
            ReactorType.ROCKING_BAG: (330, 528),
            ReactorType.SHAKE_FLASK: (_CENTER - 84, 518)}.get(scene.reactor, (0, 0))
    out = ""
    for row, (text, mark) in enumerate(scene.drives):
        if mark:
            out += _badge(x + 9, y - 4.5 + 22 * row, mark)
        out += _value(x + (24 if mark else 0), y + 22 * row, text)
    return out


def _draw_levels(scene: _Scene, frame: _Frame) -> str:
    """Maximum and starting volume, labelled right of the wall."""
    flask, bag = (scene.reactor == ReactorType.SHAKE_FLASK,
                  scene.reactor == ReactorType.ROCKING_BAG)
    wall = _CENTER + 168 if bag else frame.right
    x = _CENTER + 184 if flask else wall + 10
    # The separator pipes leave below y = 446.
    start_y = min(frame.start_y, 440 if scene.separator and not bag else _BOTTOM - 12)
    out = _line([(wall - 6, frame.start_y), (wall + 3, frame.start_y), (x - 1, start_y)],
                _NOTE, 1.5) + _value(x + 3, start_y + 4, scene.start_label)
    if scene.v_max > scene.v_start * (1 + 1e-9):
        max_y = min(frame.max_y, start_y - 19)
        left = _CENTER - 95 if bag else _CENTER - (_CENTER - frame.left) * (0.8 if flask else 1)
        out += (f'<path d="M{left:.1f} {frame.max_y:.1f} H{wall + 3:.1f} L{x - 1:.1f} '
                f'{max_y:.1f}" fill="none" stroke="{_NOTE}" stroke-width="1.5" '
                f'stroke-dasharray="4 4"/>' + _value(x + 3, max_y + 4, scene.max_label))
    return out


def _draw_probes(scene: _Scene, frame: _Frame) -> str:
    out = ""
    bag = scene.reactor == ReactorType.ROCKING_BAG
    wall = _CENTER - 125 if bag else _CENTER - 92 if not scene.gas else frame.left
    for index, name in enumerate(reversed(scene.probes)):
        if bag:
            x, y, reach = wall - 26, 442 - 34 * index, (38, 28)[index]
        else:
            x, y = wall - 30 - 40 * index, _BOTTOM - 44
            reach = 9 if scene.reactor == ReactorType.AIRLIFT else 16
        tip = wall + reach if bag or index == 0 else x + 25
        out += (_line([(x + 15, y), (tip, y)], INK)
                + f'<circle cx="{x:.1f}" cy="{y}" r="15" fill="#ffffff" stroke="{INK}" '
                  f'stroke-width="1.8"/>' + _label(x, y + 4.3, name, 12, INK, "middle", 700))
    return out


def _draw_outlets(scene: _Scene, frame: _Frame) -> str:
    flask, bag = (scene.reactor == ReactorType.SHAKE_FLASK,
                  scene.reactor == ReactorType.ROCKING_BAG)
    out = ""
    if scene.gas:
        route = ([(frame.right - 60, frame.top + 6), (frame.right - 60, 172)] if bag else
                 [(frame.right - 8, frame.top + 17), (665, frame.top + 17), (665, 172)])
        out += _line([*route, (735, 172)], _GAS, arrow=True)
        out += _heading(745, 169, "Off-gas") + _value(745, 186, scene.pressure)

    if scene.separator:
        part, y = scene.separator, 262 if bag else 440
        upper, lower = y + 14, y + 38
        if bag:  # through the top of the bag, above the volume labels
            body = _line([(576, 402), (576, upper), (735, upper)], INK, 2.5, arrow=True)
            body += _line([(742, lower), (596, lower), (596, 350)], INK, 2.5, arrow=True)
        else:
            body = _line([(frame.right - 14, upper), (735, upper)], INK, 2.5, arrow=True)
            body += _line([(742, lower), (frame.right - 8, lower)], INK, 2.5, arrow=True)
        body += _box(742, y, 190, 28 + 17 * len(part.lines), _STREAMS[part.kind],
                     any(text.changed for text in part.lines))
        body += _heading(758, y + 20, part.title)
        body += "".join(_value(758, y + 38 + 17 * row, text)
                        for row, text in enumerate(part.lines))
        body += _line([(837, y), (837, y - 30)], _STREAMS[part.kind], arrow=True)
        out += _group(part.hint, body + _heading(850, y - 14, "Permeate"))

    lanes = [_BOTTOM + 22, _BOTTOM + 60] if len(scene.outlets) > 1 else [_BOTTOM + 28]
    for index, (part, lane) in enumerate(zip(scene.outlets, lanes)):
        text = _Text(", ".join(item.text for item in part.lines),
                     any(item.changed for item in part.lines))
        if flask:
            x, lane, body = _CENTER + 190, 503, ""
        elif bag:
            x, start = 745, _CENTER + 146 - 16 * index
            body = _line([(start, 410), (start, lane), (735, lane)],
                         _STREAMS["harvest"], arrow=True)
        else:
            x = 745
            start = frame.right - (frame.right - frame.left) * (0.16 + 0.13 * index)
            body = _line([(start, _BOTTOM - 6), (start, lane), (735, lane)],
                         _STREAMS["harvest"], arrow=True)
        body += _heading(x, lane - 1, part.title) + _value(x, lane + 15, text, 12)
        out += _group(part.hint, body)
    return out


def _draw_notes(scene: _Scene, frame: _Frame) -> str:
    """Vessel size and gas model, in words."""
    x = 745 if scene.gas else _CENTER + 190
    y = 432 if scene.separator and scene.reactor == ReactorType.ROCKING_BAG else 236
    sizes = [*scene.size, *([_Text(frame.note)] if frame.note else [])]
    out = _heading(x, y, "Vessel")
    y += 17
    for item in sizes:
        out += _value(x, y, item, 12)
        y += 16
    if scene.gas:
        title = "Gas in the model"
        words = {"well_mixed": "well mixed, one composition",
                 "plug_flow": "bubbles lose O2 as they rise",
                 "unlimited": "unlimited, inlet composition"}[scene.gas_model]
    else:
        title, words = "Gas transfer", "through the closure and the liquid surface"
    return out + _heading(x, y + 12, title) + _label(x, y + 29, words, 12, _NOTE)


def _draw_controls(scene: _Scene) -> str:
    out = f'<path d="M30 598 H{_WIDTH - 30}" stroke="#d9dde1"/>'
    y = 622
    for title, steps in scene.controls:
        out += _value(30, y, title, fill=INK, weight=600)
        x = 440.0
        for index, (mark, name) in enumerate(steps):
            if index:
                out += _label(x, y, "then", 12, _NOTE)
                x += 34
            out += _badge(x + 9, y - 4.5, mark) + _label(x + 23, y, name)
            x += 33 + 6.9 * len(name)
        y += 28
    return out


def _render(scene: _Scene) -> str:
    vessel, frame = _VESSELS[scene.reactor](scene)
    colors = sorted({INK, _GAS, *_STREAMS.values()})
    arrows = "".join(
        f'<marker id="setup-arrow-{color[1:]}" viewBox="0 0 10 10" refX="7" refY="5" '
        f'markerWidth="11" markerHeight="11" markerUnits="userSpaceOnUse" '
        f'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z" fill="{color}"/></marker>'
        for color in colors)
    body = "".join([_draw_header(scene), vessel, _draw_inlets(scene, frame),
                    _draw_drives(scene), _draw_levels(scene, frame),
                    _draw_probes(scene, frame), _draw_outlets(scene, frame),
                    _draw_notes(scene, frame), _draw_controls(scene)])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDTH} {_HEIGHT}" '
            f'width="{_WIDTH}" height="{_HEIGHT}" role="img" '
            f'aria-label="{_escape(scene.title)}" '
            f'font-family="Source Sans, Source Sans Pro, Arial, sans-serif">'
            f'<defs>{arrows}</defs>'
            f'<rect width="{_WIDTH}" height="{_HEIGHT}" fill="#ffffff"/>{body}</svg>')


# ------------------------------------------------------------------ public API
def _stored(enum: Any, text: Any) -> Any:
    """Return the enum member that a result stored as text, or ``None``."""
    return next((member for member in enum if text in (str(member), member.value)), None)


def draw_reactor_setup(
    source: Any,
    operating_mode: Optional[OperatingMode] = None,
    feed_strategy: Optional[FeedStrategy] = None,
    perfusion_strategy: Optional[PerfusionStrategy] = None,
    gas_controller: Optional[GasController] = None,
    changed: Iterable[str] = (),
) -> str:
    """Draw the modelled reactor, its flows, and its controls.

    The drawing follows the settings: the reactor type sets the vessel, the
    operating mode sets the inlets and outlets, and only parts that the model
    uses are shown. Cylindrical vessels keep their proportions, except very
    slim or wide ones, which say so. All vessels have the same
    height on the page, so sizes cannot be compared between drawings.

    Parameters
    ----------
    source : SimulationParameters, CellCultureSimulation, or SimulationData
        What to draw. A simulation or result brings its own settings; the other
        arguments, except ``changed``, then have no effect.
    operating_mode : OperatingMode, optional
        Operating mode to draw. Required when ``source`` is a parameter set.
    feed_strategy : FeedStrategy, optional
        Feed strategy to name beside the feed.
    perfusion_strategy : PerfusionStrategy, optional
        Perfusion strategy to name beside the perfusion medium.
    gas_controller : GasController, optional
        Oxygen control cascade. Defaults to the one for the reactor type.
    changed : iterable of str, optional
        Dotted parameter paths to mark in red, for example
        ``["reactor.Fg_max"]``.

    Returns
    -------
    str
        A standalone SVG image. Write it to a ``.svg`` file, or show it in a
        notebook with ``IPython.display.SVG``.

    Raises
    ------
    ValueError
        If the operating mode or a parameter that the drawing needs is missing.
    """
    parameters = source
    if not isinstance(source, SimulationParameters):
        if hasattr(source, "batches"):  # SimulationData
            parameters = source.parameters
            operating_mode = _stored(OperatingMode, source.simulation_type)
            feed_strategy = _stored(FeedStrategy, source.feed_strategy)
            perfusion_strategy = _stored(PerfusionStrategy, source.perfusion_strategy)
            # Older results do not name their controller.
            gas_controller = _stored(GasController, getattr(source, "gas_controller", None))
        else:
            parameters = source.parameters
            operating_mode = source.operating_mode
            feed_strategy = source.feed_strategy
            perfusion_strategy = source.perfusion_strategy
            gas_controller = source.gas_controller
        if parameters is None:
            raise ValueError("The result holds no parameters to draw")
    elif gas_controller is None:
        gas_controller = default_gas_controller(parameters)
    if operating_mode is None:
        raise ValueError("operating_mode is required to draw the reactor setup")
    return _render(_describe(parameters, operating_mode, feed_strategy,
                             perfusion_strategy, gas_controller, frozenset(changed)))
