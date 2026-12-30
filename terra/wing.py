"""Finite, clamped NACA 0012 in ASTRA's physical-time 3-D moving-wall LES."""

from __future__ import annotations

import hashlib
import importlib
import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from . import excitation, pockets, refinement
from .coupling import Controls, Coupled, Region
from .interface import Interface, vectors
from .layup import clamped_wing, material_records, material_summary, physical_density
from .mesh import _section_scales, wing
from .mount import LinearCoordinates, MountedWing, MountState, RigidVolume
from .output import save_json, sha256, write_vtu
from .profile import sharp_skin, wall_archive
from .sharp import LinkBoundary, score_wall, wall_diagnostics
from .solid import Newmark, State
from .span import IntegratedBoundary, SectionTransfer, integrated_diagnostics
from .wake import Wake
from .wing_clearance import WingClearance
from .wing_cut import archived_cut

# Increment on changes to force transfer, damping, state layout, or the
# stepping scheme that would alter a continuation from the same inputs.
_RESTART_SCHEME = 2


def astra_module():
    """Use ASTRA's Python entry point on PYTHONPATH. No download at run time."""
    try:
        return importlib.import_module("astra_les")
    except ModuleNotFoundError as e:
        if e.name != "astra_les":
            raise
        raise RuntimeError(
            "Build ASTRA with 'make les' and add its les directory to PYTHONPATH"
        ) from e


@dataclass(frozen=True)
class WingCase:
    chord_m: float
    span_m: float
    alpha_deg: float
    material: Optional[Union[str, dict, list]]
    shape: tuple  # solid cells along chord, span, thickness
    modes: int  # zero requests full dynamics
    zeta_first: float
    rho_kg_m3: float
    nu_m2_s: float
    speed_m_s: float
    cells_per_chord: int
    lattice_speed: float
    clearance: tuple  # upstream, downstream, each side, above/below
    cs: float
    ib_iterations: int
    steps: int  # total physical steps, including any ramp
    ramp_steps: int
    controls: dict
    threads: int = 1
    snapshots: int = 16
    gust_amplitude_m_s: float = 0.0
    gust_frequency_Hz: float = 0.0
    gust_cycles: int = 0
    displaced_mass: bool = True
    checkpoint_every: int = 0
    save_volume: bool = False
    marker_dx: float = 1.0
    offset_dx: float = 0.0
    cosine: float = 1.0
    mount: dict = None
    boundary: str = "open"
    collision: str = "regularized"
    mechanics: str = "linear"
    enrich: int = 0
    wall: str = "diffuse"
    section_only: bool = False
    enhanced_strain: Optional[Union[bool, str]] = None
    wake_interval: int = 0
    thickness_ratio: float = 0.12
    marker_kernel: str = "roma"
    support_motion: str = "linear"
    skin_panels: int = 0
    link_retry: bool = False
    track_extrema: bool = False
    fine_box: Optional[tuple] = None
    pockets: tuple = ()
    root_pulse: Optional[dict] = None
    outer_time_scheme: str = "endpoint"
    sgs: str = "smagorinsky"
    cw: Optional[float] = None
    hrr: Optional[str] = None
    section_thickness_scale: Optional[tuple] = None

    @property
    def generalized_state(self):
        return self.mount is not None

    @property
    def rigid_support(self):
        return self.mount is not None and self.modes == 0

    def __post_init__(self):
        if self.sgs not in ("smagorinsky", "wale"):
            raise ValueError("choose smagorinsky or wale for the exterior LES closure")
        if self.hrr is not None and (
            self.hrr != "defect" or self.collision != "recursive" or self.sgs != "wale"
        ):
            raise ValueError("the experimental hrr='defect' requires recursive WALE")
        if self.sgs == "wale":
            if self.fine_box is not None:
                raise ValueError("WALE requires a uniform exterior lattice")
            if (
                any(
                    not np.isscalar(v) or np.asarray(v).dtype.kind not in "iuf"
                    for v in (self.cw, self.cs)
                )
                or self.cs != 0
                or not 0 < self.cw <= 1
                or float(self.cw) ** 2 == 0
            ):
                raise ValueError("WALE requires cs=0 and 0 < cw <= 1 with representable square")
        elif self.cw is not None:
            raise ValueError("cw requires sgs='wale'")
        if self.outer_time_scheme not in ("endpoint", "impulse") or (
            self.outer_time_scheme == "impulse"
            and (
                self.wall != "sharp"
                or self.section_only
                or self.support_motion != "linear"
                or self.mechanics != "linear"
            )
        ):
            raise ValueError(
                "outer_time_scheme must be endpoint or, for a linear 3-D sharp wall, impulse"
            )
        if type(self.track_extrema) is not bool or (
            self.track_extrema and (self.rigid_support or self.material is None)
        ):
            raise ValueError("track_extrema requires an elastic wing")
        object.__setattr__(self, "fine_box", refinement.bounds(self.fine_box))
        if type(self.link_retry) is not bool or (
            self.link_retry and (self.wall != "sharp" or self.section_only)
        ):
            raise ValueError("link_retry requires a three-dimensional sharp wing")
        if (
            type(self.wake_interval) is not int
            or self.wake_interval < 0
            or (self.wake_interval and (self.section_only or self.wake_interval > self.steps))
        ):
            raise ValueError("wake_interval needs a 3-D wing and a valid step interval")
        if self.enhanced_strain is not None and (
            not (
                type(self.enhanced_strain) is bool
                or (isinstance(self.enhanced_strain, str) and self.enhanced_strain == "centered")
            )
            or self.rigid_support
            or self.mechanics != "linear"
        ):
            raise ValueError(
                "enhanced_strain must be boolean or 'centered' for linear elastic wings"
            )
        if not 0 < self.thickness_ratio < 1:
            raise ValueError("thickness_ratio must lie between zero and one")
        if self.marker_kernel not in ("roma", "linear", "bao5") or (
            self.wall == "sharp" and self.marker_kernel != "roma"
        ):
            raise ValueError(
                "use roma, linear or bao5 on diffuse walls and no kernel on sharp walls"
            )
        if type(self.skin_panels) is not int or (
            self.skin_panels != 0 and (self.wall != "sharp" or self.skin_panels < 4)
        ):
            raise ValueError("skin_panels requires a sharp wall and at least four chord panels")
        if self.wall not in ("sharp", "diffuse"):
            raise ValueError("choose the diffuse or sharp wing wall")
        if self.wall == "sharp" and self.displaced_mass:
            raise ValueError("set displaced_mass=false for the sharp wall without interior fluid")
        if self.wall == "sharp" and self.marker_dx != 1.0:
            raise ValueError("marker_dx is available only for diffuse walls")
        if self.boundary not in ("open", "radiation"):
            raise ValueError("choose the open or radiation wing boundary")
        if self.collision not in ("regularized", "recursive"):
            raise ValueError("choose the regularized or recursive collision")
        if self.mechanics not in ("linear", "finite"):
            raise ValueError("choose linear or finite wing mechanics")
        if (
            type(self.enrich) is not int
            or not 0 <= self.enrich <= self.modes
            or (self.enrich and self.mechanics != "finite")
        ):
            raise ValueError("enrich selects up to the requested number of finite wing modes")
        if self.mechanics == "finite" and self.mount is not None:
            raise ValueError("finite wing mechanics currently requires a clamped root")
        ints = (self.steps, self.cells_per_chord, self.snapshots, self.threads, self.ib_iterations)
        counts = (self.modes, self.ramp_steps, self.gust_cycles, self.checkpoint_every)
        if any(type(i) is not int or i < 1 for i in ints) or any(
            type(i) is not int or i < 0 for i in counts
        ):
            raise ValueError("invalid wing step, resolution or mode count")
        scalars = (self.chord_m, self.span_m, self.rho_kg_m3, self.nu_m2_s)
        if (
            not np.isfinite(
                (
                    *scalars,
                    self.alpha_deg,
                    self.offset_dx,
                    *self.clearance,
                    self.gust_frequency_Hz,
                    self.gust_amplitude_m_s,
                )
            ).all()
            or min(scalars) <= 0
            or not 0 <= self.cs <= 1
            or min(self.gust_amplitude_m_s, self.gust_frequency_Hz) < 0
        ):
            raise ValueError("check physical inputs and SGS coefficient")
        if (
            len(self.clearance) != 4
            or min(self.clearance) <= 0
            or not 0 < self.lattice_speed <= 0.1
            or not 0 < self.speed_m_s < np.inf
            or not 0 < self.marker_dx <= 2
            or not 0 <= self.cosine <= 1
            or not 0 <= self.zeta_first < 1
        ):
            raise ValueError("invalid flow extent, resolution, speed or structural damping")
        if (
            self.gust_amplitude_m_s or self.gust_cycles
        ) and not 0 < self.gust_frequency_Hz * self.dt < 0.5:
            raise ValueError("resolve a positive gust frequency below Nyquist")
        if np.hypot(1, self.gust_amplitude_m_s / self.speed_m_s) * self.lattice_speed > 0.1:
            raise ValueError("peak lattice speed must be <= 0.1 including gust")
        if (
            len(self.shape) != 3
            or any(type(n) is not int or n <= 0 for n in self.shape)
            or self.threads > 96
        ):
            raise ValueError("invalid mesh or thread count")
        if self.section_thickness_scale is not None:
            if self.material is None or self.generalized_state or self.section_only:
                raise ValueError("section_thickness_scale requires a clamped 3-D elastic wing")
            object.__setattr__(
                self,
                "section_thickness_scale",
                _section_scales(self.section_thickness_scale, self.shape[1], self.thickness_ratio),
            )
        if self.support_motion not in ("linear", "rotating") or (
            self.support_motion == "rotating" and self.mount is None
        ):
            raise ValueError("rotating support motion requires a spring mount")
        if self.mount is not None and not isinstance(self.mount, dict):
            raise ValueError("mount parameters must form an object")
        if type(self.displaced_mass) is not bool or type(self.save_volume) is not bool:
            raise ValueError("displaced_mass and save_volume must be boolean")
        if self.rigid_support and (self.material is not None or self.zeta_first != 0.0):
            raise ValueError("rigid support-only motion requires material=null and zeta_first=0")
        if type(self.section_only) is not bool or (
            self.section_only and (not self.rigid_support or self.shape[1] != 1)
        ):
            raise ValueError("section_only requires rigid spring motion and one span cell")
        object.__setattr__(self, "pockets", pockets.parse(self))
        object.__setattr__(self, "root_pulse", excitation.parse(self))
        Controls(**self.controls)

    @property
    def dx(self):
        return self.chord_m / self.cells_per_chord

    @property
    def dt(self):
        return self.dx * self.lattice_speed / self.speed_m_s

    @property
    def flow_options(self):
        up, down, side, vertical = self.clearance
        c, span, dx = self.chord_m, self.span_m, self.dx
        nx, ny, nz = [
            int(np.ceil(q - 1e-10))
            for q in (
                (up + 1 + down) * self.cells_per_chord + 1,
                (span + 2 * c * side) / dx,
                2 * vertical * self.cells_per_chord,
            )
        ]
        if self.section_only:
            ny = 1
        return dict(
            shape=(nx, ny, nz),
            **({"fine_box": self.fine_box} if self.fine_box is not None else {}),
            dx=dx,
            dt=self.dt,
            rho=self.rho_kg_m3,
            nu=self.nu_m2_s,
            velocity=(self.speed_m_s, 0.0, 0.0),
            origin=(-up * c, 0.5 * (span - (ny - 1) * dx), (self.offset_dx - 0.5 * (nz - 1)) * dx),
            cs=self.cs,
            boundary=self.boundary,
            ib_iterations=self.ib_iterations,
            threads=self.threads,
            ramp_steps=self.ramp_steps,
            gust_amplitude=self.gust_amplitude_m_s,
            gust_frequency=self.gust_frequency_Hz,
            gust_cycles=self.gust_cycles,
            **({"collision": self.collision} if self.collision != "regularized" else {}),
            **(
                {"marker_kernel": self.marker_kernel}
                if self.marker_kernel != "roma" or self.sgs == "wale"
                else {}
            ),
            **({"sgs": self.sgs, "cw": self.cw} if self.sgs == "wale" else {}),
            **({"hrr": self.hrr} if self.hrr is not None else {}),
        )

    @property
    def structural_geometry(self):
        return wing(
            self.chord_m,
            self.span_m,
            self.alpha_deg,
            self.shape,
            cosine=self.cosine,
            thickness_ratio=self.thickness_ratio,
            section_thickness_scale=self.section_thickness_scale,
        )


def wetted_surface(mesh, spacing):
    """Midpoint subdivision on all six patches, resolved independently of the FE basis."""
    faces = np.vstack(list(mesh.patches.values()))
    x = mesh.points[faces]
    edges = np.linalg.norm(x - np.roll(x, -1, axis=1), axis=-1)
    sizes = np.maximum(1, np.rint(np.maximum(edges[:, :2], edges[:, 2:]) / spacing)).astype(int)
    quad = []
    for i, (p, q) in enumerate(sizes):
        quad.extend(
            (i, (j + 0.5) / p, (k + 0.5) / q, 1.0 / (p * q)) for j in range(p) for k in range(q)
        )
    return Interface(mesh.points, faces, quadrature=quad)


def _clearance(c, mesh, periodic_span=False):
    _point_clearance(c, mesh.points, periodic_span)


def _point_clearance(c, points, periodic_span=False):
    options = c.flow_options
    x = (points - options["origin"]) / c.dx
    axes = [0, 2] if periodic_span else [0, 1, 2]
    if np.minimum(x, np.array(options["shape"]) - 1 - x)[:, axes].min() < 3.0:
        raise ValueError("increase clearance around wing")


def _cut_at_incidence(c, design, mesh, data):
    """Use the same retained cells after a rigid incidence change.

    Coordinates in an archive are never accepted on ID correspondence alone.
    Verify the input geometry at the recorded angle, using the dimensions
    and mesh distribution of the target. Reconstruct all analysis points
    and material frames at the new angle from logical IDs.
    """
    compact = archived_cut(c, mesh, design, data)
    points = data["points"]
    if points.dtype.kind != "f" or points.shape != compact.points.shape:
        raise ValueError("design does not match wing geometry")
    if not np.array_equal(points, compact.points):
        marker = Path(design) / "metadata.json"
        source = json.loads(marker.read_text()).get("case", {}) if marker.is_file() else {}
        angle = source.get("alpha_deg")
        if (
            type(angle) not in (float, int)
            or not np.isfinite(angle)
            or angle == c.alpha_deg
            or tuple(source.get("shape", ())) != tuple(c.shape)
        ):
            raise ValueError("design does not match wing geometry")
        reference = wing(
            c.chord_m,
            c.span_m,
            angle,
            c.shape,
            cosine=c.cosine,
            thickness_ratio=c.thickness_ratio,
            section_thickness_scale=c.section_thickness_scale,
        )
        if not np.array_equal(points, reference.points[compact.node_ids]):
            raise ValueError("design does not match wing geometry at its original incidence")
    return compact


def build_wing(c, design=None):
    mesh = c.structural_geometry
    if c.rigid_support and design is not None:
        raise ValueError("a rigid support model has no elastic design cells")
    if design is not None:
        with np.load(Path(design) / "binary.npz", allow_pickle=False) as data:
            mesh = _cut_at_incidence(c, design, mesh, data)
    else:
        mesh = pockets.carve(c, mesh)

    def make_surface(m):
        return sharp_skin(m, c) if c.wall == "sharp" else wetted_surface(m, c.marker_dx * c.dx)

    surface = SectionTransfer(c, mesh, make_surface) if c.section_only else make_surface(mesh)
    _clearance(c, mesh, periodic_span=c.section_only)
    if c.section_thickness_scale is not None and c.skin_panels:
        # The untrimmed profile can extend beyond a coarse structural mesh.
        _point_clearance(c, surface.reference)
    if c.rigid_support:
        return mesh, surface, RigidVolume(mesh, c.rho_kg_m3)
    solid = clamped_wing(c, mesh)
    if c.displaced_mass:
        # Leading-order co-moving internal fluid approximation for a sealed body.
        correction = 1.0 - c.rho_kg_m3 / physical_density(solid)
        if np.any(correction <= 0):
            raise ValueError("co-moving correction requires a solid heavier than the fluid")
        one = np.ones(len(solid.cells))
        solid = solid.scaled(one, correction)
    return mesh, surface, solid


def _signature(c, solid):
    params = asdict(c)
    if not c.pockets:
        del params["pockets"]
    else:
        for pocket in params["pockets"]:
            if pocket["cell_ids"] is None:
                del pocket["cell_ids"]  # pre-irregular chamber signatures
            if pocket["lattice"] is None:
                del pocket["lattice"]
            else:
                if pocket["lattice"]["time_scheme"] == "endpoint":
                    del pocket["lattice"]["time_scheme"]  # original exchange and v6 restarts
                if pocket["lattice"]["mass_rule"] == "reference":
                    del pocket["lattice"]["mass_rule"], pocket["lattice"]["bulk_tau"]  # v5
    if c.outer_time_scheme == "endpoint":
        del params["outer_time_scheme"]
    if c.root_pulse is None:
        del params["root_pulse"]
    if c.boundary == "open":  # compatible with scheme 2 before outlet selection
        del params["boundary"]
    del params["wake_interval"], params["track_extrema"]
    if c.support_motion == "linear":
        del params["support_motion"]
    if params.get("beam_motion") == "linear":
        del params["beam_motion"]
    if not c.skin_panels:
        del params["skin_panels"]
    if c.fine_box is None:
        del params["fine_box"]
    if not c.link_retry:
        del params["link_retry"]
    if c.thickness_ratio == 0.12:
        del params["thickness_ratio"]
    if c.section_thickness_scale is None:
        del params["section_thickness_scale"]
    if c.marker_kernel == "roma":
        del params["marker_kernel"]
    if c.sgs == "smagorinsky":
        del params["sgs"], params["cw"]
    if c.hrr is None:
        del params["hrr"]
    if c.enhanced_strain is None:
        del params["enhanced_strain"]
    if not c.section_only:
        del params["section_only"]
    if c.wall == "diffuse":
        del params["wall"]
    if c.collision == "regularized":
        del params["collision"]
    if c.mechanics == "linear":
        del params["mechanics"], params["enrich"]
    params["restart_scheme"] = _RESTART_SCHEME
    for name in ("steps", "snapshots", "threads", "checkpoint_every", "save_volume"):
        del params[name]
    params["material_SI"] = material_records(solid)
    params["grid"] = hashlib.sha256(solid.points.tobytes() + solid.cells.tobytes()).hexdigest()
    # Use the same representation after a round trip through JSON.
    return json.loads(json.dumps(params, allow_nan=False))


def _checkpoint(path, c, system, flow, last_force, basis):
    """Publish a pair only after both immutable state files have been written."""
    root = path / "restart"
    root.mkdir(exist_ok=True)
    stem = f"{system.step:09d}"
    fluid, structure = (root / f"{stem}-{part}.npz" for part in ("fluid", "solid"))
    flow.save(fluid)
    lattices = pockets.lattice_files(system.regions[1:], root, system.step)
    for r in system.regions[1:]:
        if r.name in lattices:
            r.flow.flow.save(lattices[r.name])
    s = system.state
    extra = dict(q=s.q, qv=s.qv, qa=s.qa) if c.generalized_state else {}
    extra.update(pockets.checkpoint(system.regions[1:]))
    if c.outer_time_scheme == "impulse":
        extra["outer_interval_force"] = system.regions[0].flow.forces()
    np.savez(
        structure,
        step=system.step,
        u=s.u,
        v=s.v,
        a=s.a,
        force=last_force,
        freq=basis[0],
        shapes=basis[1],
        **extra,
    )
    manifest = dict(
        step=system.step,
        signature=_signature(c, system.dynamics.solid),
        sha256={p.name: sha256(p) for p in (fluid, structure, *lattices.values())},
    )
    save_json(root / "index.json", manifest)
    for p in root.glob("?????????-*.npz"):
        if p.name not in manifest["sha256"] and p.name[:9].isdigit():
            p.unlink()


def _restart(root, c, solid, Flow, inner=()):
    root = Path(root)
    manifest = json.loads((root / "index.json").read_text())
    step = manifest["step"]
    if (
        type(step) is not int
        or not 0 < step < c.steps
        or manifest["signature"] != _signature(c, solid)
    ):
        raise ValueError("incompatible restart, case, material or time horizon")
    fluid, structure = (root / f"{step:09d}-{part}.npz" for part in ("fluid", "solid"))
    lattices = pockets.lattice_files(inner, root, step)
    for p in (fluid, structure, *lattices.values()):
        if sha256(p) != manifest["sha256"].get(p.name):
            raise ValueError(f"checkpoint hash mismatch for {p.name}")
    with np.load(structure, allow_pickle=False) as data:
        if data["step"].item() != step:
            raise ValueError("structural clock mismatch")
        s = State(*(vectors(data[k], len(solid.points), k) for k in ("u", "v", "a")))
        if c.generalized_state:
            s = MountState(s.u, s.v, s.a, data["q"], data["qv"], data["qa"])
        last = vectors(data["force"], len(solid.points), "forces")
        basis = (data["freq"], data["shapes"])
        preceding = data["outer_interval_force"] if c.outer_time_scheme == "impulse" else None
        pockets.restore(
            inner, data, step, lattices=lattices, displacement=s.u, controls=Controls(**c.controls)
        )
    flow = Flow.load(fluid, threads=c.threads)
    actual = asdict(flow.config)
    if actual.get("collision") == "regularized":
        del actual["collision"]
    if flow.step != step or actual != c.flow_options:
        flow.close()
        raise ValueError("fluid configuration or clock mismatch")
    return flow, s, last, basis, preceding


def _markers(c, mesh):
    # Average the through-thickness line, then sample a material chord station.
    ids = mesh.indices[:, -1, :]
    a = np.deg2rad(c.alpha_deg)
    xyz = mesh.points[ids].mean(axis=1)
    x = (xyz[:, 0] * np.cos(a) - xyz[:, 2] * np.sin(a)) / c.chord_m + 0.25 * (1 - np.cos(a))

    def tip(u):
        d = u[ids].mean(axis=1)
        fore = d[0]
        aft = d[-1]
        twist = np.dot(fore - aft, [np.sin(a), 0.0, np.cos(a)]) / ((x[-1] - x[0]) * c.chord_m)
        if c.support_motion == "rotating":
            chord = xyz[-1] + aft - xyz[0] - fore
            twist = np.arctan2(-chord[2], chord[0]) - a
        return float(np.interp(0.25, x, d[:, 2])), float(np.rad2deg(twist))

    return tip


def _flow_slice(flow, c):
    if c.fine_box is not None:
        u, p, sgs, diag = refinement.slice_fields(flow, c)
    else:
        fields = flow.fields()
        j = flow.shape[1] // 2
        u = fields["velocity"][:, j]
        p, sgs = fields["pressure"][:, j], fields["nu_sgs"][:, j]
        lattice = np.max(np.sum(fields["velocity"] ** 2, axis=-1)) ** 0.5 * c.dt / c.dx
        diag = dict(
            max_lattice_mach=np.sqrt(3.0) * lattice,
            peak_density_departure=float(np.max(abs(fields["density"] / c.rho_kg_m3 - 1.0))),
            max_sgs_ratio=float(fields["nu_sgs"].max() / c.nu_m2_s),
        )
        if c.hrr is not None:
            beta = flow.hrr_weights()
            if beta.shape != tuple(flow.shape) or not (0 <= beta.min() <= beta.max() <= 1):
                raise ValueError("invalid ASTRA stress blend weights")
            diag.update(max_hrr_weight=float(beta.max()), peak_mean_hrr_weight=float(beta.mean()))
    vort = np.gradient(u[:, :, 0], c.dx, axis=1) - np.gradient(u[:, :, 2], c.dx, axis=0)
    return (vort.astype("f4"), p.astype("f4"), sgs.astype("f4")), diag


def _probe_indices(flow, c):
    # Nearest sites in the midspan plane. The first is upstream, the
    # second is in the wake and the third is above the quarter chord.
    # The last two probe pressure at the inlet and 0.5c before the exit.
    up, down, *_ = c.clearance
    sites = (
        np.array([[-0.5, 0.0], [1.5, 0.0], [0.25, 0.30], [-up, 0.0], [0.5 + down, 0.0]]) * c.chord_m
    )
    xyz = np.insert(sites, 1, 0.5 * c.span_m, axis=1)
    return np.clip(np.rint((xyz - flow.origin) / flow.dx).astype(int), 0, np.array(flow.shape) - 1)


def _rotating_inertia(c):
    return c.support_motion == "rotating" or getattr(c, "beam_motion", "linear") == "rotating"


def _displaced_inertia(c, solid):
    """Force and moment maps for the numerical interior fluid.

    Rotating systems need the full mass operator at the current lever arms.

    Only the first two moments are needed. Precompute six rows of the
    consistent mass operator so the diagnostic has O(nodes) cost per step.
    This approximation never changes the actual force used by the coupling.
    """
    if not c.displaced_mass:
        return None
    mass = (
        solid.fluid_inertia
        if isinstance(solid, RigidVolume)
        else solid.scaled(np.ones(len(solid.cells)), c.rho_kg_m3 / physical_density(solid)).M
    )
    if _rotating_inertia(c):
        return mass
    relative = solid.points - [0.25 * c.chord_m, 0.0, 0.0]
    translations = np.broadcast_to(np.eye(3)[:, None, :], (3, len(relative), 3))
    rotations = np.cross(translations, relative)
    rigid = np.concatenate([translations, rotations]).reshape(6, -1)
    return np.asarray(mass @ rigid.T).T.copy()


def _record(
    c, system, flow, mesh, tip, result, last, old, probes, displaced, pulse=None, external=None
):
    state = result.state
    # Only exterior reactions contribute to reported aerodynamic coefficients.
    f = (
        system.regions[0].surface.distribute(result.marker_forces["outer"])
        if len(system.regions) > 1 or pulse is not None
        else result.force
    )
    diag = integrated_diagnostics(c, flow.diagnostics())
    dyn = system.dynamics
    normalizer = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * c.span_m * c.chord_m
    totals = f.sum(axis=0)
    moment = np.cross(mesh.points + state.u - [0.25 * c.chord_m, 0.0, 0.0], f).sum(axis=0)
    tz, tw = tip(state.u)
    sampled = flow.probes(probes)
    ek, es = dyn.energy(state)
    v = 0.5 * (state.v + old.v).ravel()
    # beta is the stiffness-proportional damping time in seconds.
    dissipated = (
        dyn.dissipation(old, state)
        if c.mount is not None or isinstance(dyn, LinearCoordinates)
        else dyn.beta * c.dt * (v @ (dyn.solid.K @ v))
    )
    work = result.work(old, last)
    it = result.history[-1]
    res = it["regions"]["outer"]
    row = dict(
        step=result.step,
        time_s=result.time,
        time_chords=result.time * c.speed_m_s / c.chord_m,
        iterations=len(result.history),
        ratio=it["ratio"],
        residual_m=res["u_m"],
        residual_m_s=res["v_m_s"],
        residual_N=res["f_N"],
        omega=it["omega"],
        inlet_m_s=flow.inlet_velocity[0],
        gust_m_s=flow.inlet_velocity[2],
        upstream_z_m_s=sampled["velocity"][0, 2],
        wake_z_m_s=sampled["velocity"][1, 2],
        upper_p_Pa=sampled["pressure"][2],
        inlet_p_Pa=sampled["pressure"][3],
        downstream_p_Pa=sampled["pressure"][4],
        tip_z_m=tz,
        twist_deg=tw,
        drag_N=totals[0],
        side_N=totals[1],
        lift_N=totals[2],
        CL=totals[2] / normalizer,
        CD=totals[0] / normalizer,
        CM=moment[1] / (normalizer * c.chord_m),
        root_bending_Nm=moment[0],
        **wall_diagnostics(diag),
        ib_body_J=diag["ib_body_work"],
        coupling_power_gap_W=result.power_defect["outer"],
        kinetic_J=ek,
        elastic_J=es,
        damping_J=dissipated,
        work_J=work,
    )

    if pulse is not None:
        # Keep total work for the energy equation and fluid work for
        # aerodynamic and generalized force diagnostics.
        previous, drive_record = pulse.observe(result, mesh.points, old, external)
        row.update(drive_record)
        last = last - previous
        work = (
            np.sum(f * (state.u - old.u))
            if c.outer_time_scheme == "impulse"
            else 0.5 * np.sum((last + f) * (state.u - old.u))
        )
        row["outer_work_J"] = work
    if c.wall == "diffuse":
        row["ib_fluid_J"] = diag["ib_fluid_energy_change"]
    if displaced is not None:
        if _rotating_inertia(c):
            inertia = (displaced @ state.a.ravel()).reshape(-1, 3)
            axis = mesh.points + state.u - [0.25 * c.chord_m, 0.0, 0.0]
            correction = np.r_[inertia.sum(axis=0), np.cross(axis, inertia).sum(axis=0)]
        else:
            correction = np.einsum("ij,j->i", displaced, state.a.ravel())
        row.update(
            interior_inertia_lift_N=correction[2],
            CL_exterior_estimate=(totals[2] + correction[2]) / normalizer,
            CD_exterior_estimate=(totals[0] + correction[0]) / normalizer,
            CM_exterior_estimate=(moment[1] + correction[4]) / (normalizer * c.chord_m),
        )
    if c.mount is not None:
        # Generalized forces use the same virtual displacements as the
        # structural equation. CM above always uses the deformed geometry.
        if c.support_motion == "rotating":
            drive = dyn.generalized_load(state, f)
            work_parts = 0.5 * (drive + dyn.generalized_load(old, last)) * (state.q - old.q)
            support_work = work_parts[:2]
            elastic_work = work_parts[2:].sum()
            row["work_quadrature_gap_J"] = work - work_parts.sum()
        else:
            drive = np.einsum("kij,ij->k", dyn.phi[:2], f)
            average = (
                drive
                if c.outer_time_scheme == "impulse"
                else 0.5 * (drive + np.einsum("kij,ij->k", dyn.phi[:2], last))
            )
            support_work = average * (state.q[:2] - old.q[:2])
            elastic_work = work - support_work.sum()
        row.update(
            plunge_m=state.q[0] * dyn.b,
            pitch_deg=np.rad2deg(state.q[1]),
            elastic_twist_deg=tw - np.rad2deg(state.q[1]),
            generalized_plunge_J=drive[0],
            generalized_pitch_Nm=drive[1],
            plunge_work_J=support_work[0],
            pitch_work_J=support_work[1],
            elastic_work_J=elastic_work,
        )
    return row


def _astra_sources(astra, c=None):
    root = Path(astra.__file__).resolve().parent
    names = ["astra_les.py", "flow.cpp", "lattice.h", "build/libastra_les.so"]
    names.extend(sorted(p.name for p in root.glob("*.h") if p.name not in names))
    if c is not None and c.fine_box is not None:
        names.append("refined_les.py")
    return {name: sha256(root / name) for name in names}


def _dry_frequency(c, solid, effective_hz):
    """Set structural damping on the physical specimen, before displaced mass."""
    if not c.displaced_mass:
        return float(effective_hz)
    rho = physical_density(solid)
    if np.ptp(rho) == 0.0:
        return float(effective_hz * np.sqrt(1.0 - c.rho_kg_m3 / rho[0]))
    one = np.ones(len(rho))
    return float(solid.scaled(one, one).modes(1)[0][0])


def run_wing(config, run, *, restart=None, design=None):
    with ExitStack() as resources:
        return _run_wing(config, run, restart, design, resources)


def _run_wing(config, run, restart, design, resources):
    c = WingCase(**config)
    astra = astra_module()
    Flow = refinement.flow_class(c, astra)
    mesh, surface, solid = build_wing(c, design)
    inner = pockets.regions(c, mesh, resources=resources)
    if design is not None:
        run.metadata["design_sha256"] = sha256(Path(design) / "binary.npz")
    if restart is None:
        basis = solid.modes(0 if c.rigid_support else max(c.modes, 1))
        flow = Flow(**c.flow_options)
        state, last, preceding = None, np.zeros_like(mesh.points), None
        for r in inner:
            last += pockets.force(r)
    else:
        flow, state, last, basis, preceding = _restart(restart, c, solid, Flow, inner)
    if c.pockets:
        run.metadata["pockets"] = pockets.metadata(c, inner)
        if any(p.lattice for p in c.pockets):
            run.metadata["joint_energy_scope"] = (
                "Solid and acoustic chambers, with work from each ASTRA grid"
            )
    with flow:
        dry_hz = None if c.rigid_support else _dry_frequency(c, solid, basis[0][0])
        beta = 0.0 if c.rigid_support else 2 * c.zeta_first / (2 * np.pi * dry_hz)
        modes = basis if c.modes else None
        extra_modes = {}
        if c.mechanics == "finite":
            from .finite_dynamics import FiniteNewmark

            dyn = FiniteNewmark(solid, c.dt, beta=beta, modes=modes, enrich=c.enrich)
            if c.enrich:
                run.metadata["ritz_frequencies_Hz"] = dyn.frequencies
                extra_modes = dict(ritz_frequency=dyn.frequencies, ritz_shapes=dyn.basis)
        elif c.mount is None:
            dyn = Newmark(solid, c.dt, beta=beta, modes=modes)
        else:
            if c.support_motion == "rotating":
                from .rotating import RotatingWing

                dyn = RotatingWing(c, solid, basis, beta)
                run.metadata.update(support_motion="rotating", strain_axes="body")
            else:
                dyn = MountedWing(c, solid, basis, beta)
            run.metadata.update(
                mounted_frequencies_Hz=dyn.frequencies,
                ballast_kg=dyn.ballast_kg,
                total_dry_mass_kg=dyn.dry_mass_kg,
                rig=dyn.rig_properties(),
            )
        if state is None:
            state = dyn.initial(force=last) if inner else dyn.initial()
        system = _couple(c, run, astra, dyn, flow, mesh, surface, state, last, inner, preceding)
        run.metadata.update(
            mechanics=c.mechanics,
            enhanced_strain=solid.enhanced,
            markers=surface.count,
            material=(
                {"name": "Rigid apparatus", "condition": "Prescribed dry mass and inertia"}
                if c.rigid_support
                else material_summary(solid)
            ),
            structural_mass_kg=dyn.dry_mass_kg
            if c.rigid_support
            else solid.volumes @ physical_density(solid),
            effective_mass_kg=dyn.effective_solid_mass_kg if c.rigid_support else solid.mass,
            frequencies_Hz=basis[0],
            dry_clamped_first_Hz=dry_hz,
            rayleigh_s=beta,
        )
        save_json(run.path / "metadata.json", run.metadata)
        np.savez_compressed(
            run.path / "modes.npz", frequency=basis[0], shapes=basis[1], **extra_modes
        )
        return _advance(c, run, mesh, surface, flow, system, last)


def _couple(c, run, astra, dyn, flow, mesh, surface, state, last, inner=(), preceding=None):
    """Connect each independent flow region to the same structural clock."""
    solver = Coupled
    timing = dict(time_scheme=c.outer_time_scheme, previous=preceding)
    if c.outer_time_scheme == "impulse":
        run.metadata["outer_time_scheme"] = "impulse"
    if c.link_retry:
        from .link_retry import MAX_GAP_DX, EventBoundary, EventCoupled

        boundary = EventBoundary(flow, surface, **timing)
        solver = EventCoupled
        run.metadata["geometry_gap_limit_dx"] = MAX_GAP_DX
    elif c.section_only:
        boundary = IntegratedBoundary(c, flow, surface)
    else:
        boundary = LinkBoundary(flow, surface, **timing) if c.wall == "sharp" else flow
    system = solver(
        dyn,
        state,
        [Region("outer", boundary, surface), *inner],
        step=flow.step,
        predictor_force=last if inner else None,
        controls=Controls(**c.controls),
        validate_displacement=WingClearance(mesh, surface) if mesh.cell_ids is not None else None,
    )
    run.metadata.update(
        astra_sha256=_astra_sources(astra, c),
        astra=flow.config,
        restart_step=system.step,
        cells=len(mesh.cells),
        reynolds=c.chord_m * c.speed_m_s / c.nu_m2_s,
        lattice_dt_s=c.dt,
        probe_xyz_m=flow.origin + _probe_indices(flow, c) * c.dx,
        slice_y_m=flow.origin[1] + c.dx * (flow.shape[1] // 2),
        reference_area_m2=c.chord_m * c.span_m,
    )
    return system


def _advance(c, run, mesh, surface, flow, system, last, *, recorder=None):
    tip = _markers(c, mesh)
    wake = Wake(c) if c.wake_interval else None
    dyn = system.dynamics
    kinematics_only = isinstance(dyn.solid, RigidVolume)
    displaced = _displaced_inertia(c, dyn.solid)
    probes = _probe_indices(flow, c)
    score = {
        k: 0.0
        for k in (
            "peak_tip_m",
            "peak_twist_deg",
            "peak_stress_Pa",
            "max_ratio",
            "max_iterations",
            "max_energy_error_J",
            "max_lattice_mach",
            "peak_density_departure",
            "max_sgs_ratio",
            "peak_mean_cell_strain",
            "peak_motion_over_chord",
        )
    }
    if kinematics_only:
        del score["peak_stress_Pa"], score["peak_mean_cell_strain"]
    frames = []
    inner = (
        pockets.Recorder(system.regions[1:], last, outer_impulse=c.outer_time_scheme == "impulse")
        if len(system.regions) > 1
        else None
    )
    targets = set(
        np.linspace(system.step + 1, c.steps, min(c.snapshots, c.steps - system.step), dtype=int)
    ) | {c.steps}
    e0 = sum(dyn.energy(system.state))
    net = 0.0
    second_piola = None
    from .harmonic_design import LoadProjection, load_timing

    projection = LoadProjection.start(c, system.step, mesh.points.shape)
    timing = load_timing(c)
    has_impulse = timing != "endpoint"
    if has_impulse:
        run.metadata.update(
            load_timing=timing,
            force_basis="end equilibrium",
            increment_force_basis="work over accepted step",
        )
    envelope = None
    if c.track_extrema:
        from .envelope import CellEnvelope

        envelope = CellEnvelope(dyn.solid, mesh.cell_ids)
    pulse = excitation.SupportPulse(c, mesh) if c.root_pulse is not None else None
    for i in range(system.step + 1, c.steps + 1):
        old = system.state
        external = None if pulse is None else pulse.load(i)
        result = (
            system.advance(external, path=run.path) if c.link_retry else system.advance(external)
        )
        row = _record(
            c, system, flow, mesh, tip, result, last, old, probes, displaced, pulse, external
        )
        if c.link_retry:
            system.record(row, score)
        if system.validate_displacement is not None:
            gap = system.validate_displacement(result.state.u)
            row["min_separation_ratio"] = gap
            if gap < score.get("min_separation_ratio", np.inf):
                score["min_separation_ratio"] = gap
                score["min_separation_step"] = i
        if has_impulse != (result.interval_change is not None):
            raise ValueError("coupled load timing disagrees with the wing configuration")
        increment = (
            result.work_force(last)
            if has_impulse and (projection is not None or i in targets)
            else None
        )
        last = result.force
        if projection is not None:
            projection.add(i, last, work_force=increment)
        net += row["work_J"] - row["damping_J"]
        row["energy_error_J"] = row["kinetic_J"] + row["elastic_J"] - e0 - net
        if inner is not None:
            outer = surface.distribute(result.marker_forces["outer"])
            inner.observe(result, old, outer, row, score)
        if envelope is not None:
            row.update(
                envelope.observe(
                    i,
                    result.state.u,
                    last,
                    elastic=dyn.elastic(result.state) if c.support_motion == "rotating" else None,
                    finite=dyn.finite if c.mechanics == "finite" else None,
                )
            )
        if recorder is not None:
            recorder.observe(result, old, row, score)
        refinement.record(c, flow, row, score)
        run.record(row)
        score_wall(score, row)
        if wake:
            wake.observe(flow)
        for field, src in [
            ("peak_tip_m", "tip_z_m"),
            ("peak_twist_deg", "twist_deg"),
            ("max_ratio", "ratio"),
            ("max_iterations", "iterations"),
            ("max_energy_error_J", "energy_error_J"),
        ]:
            score[field] = max(score[field], abs(row[src]))
        if i in targets:
            fields = None
            rotating = c.support_motion == "rotating" and not kinematics_only
            elastic = dyn.elastic(result.state) if rotating else result.state.u
            if not kinematics_only:
                if c.mechanics == "finite":
                    from .statics import finite_fields

                    fields, second_piola = finite_fields(dyn.finite.gauss(result.state.u))
                else:
                    fields = dyn.solid.fields(elastic)
                k = int(fields.peak_von_mises.argmax())
                peak = float(fields.peak_von_mises[k])
                if "stress_step" not in score or peak > score["peak_stress_Pa"]:
                    score.update(
                        peak_stress_Pa=peak,
                        stress_step=i,
                        stress_cell_id=k if mesh.cell_ids is None else int(mesh.cell_ids[k]),
                    )
                score["peak_mean_cell_strain"] = max(
                    score["peak_mean_cell_strain"], float(abs(fields.strain).max())
                )
            score["peak_motion_over_chord"] = max(
                score["peak_motion_over_chord"],
                np.linalg.norm(result.state.u, axis=1).max() / c.chord_m,
            )
            slice_xz, diag = _flow_slice(flow, c)
            for k, val in diag.items():
                score[k] = max(score.get(k, 0.0), val)
            if inner is not None:
                inner.snapshot(i)
            frames.append(
                (
                    i,
                    result.state.u,
                    result.state.v,
                    result.state.a,
                    *((elastic,) if rotating else ()),
                    *((fields.peak_von_mises, fields.energy_density) if fields is not None else ()),
                    last,
                    *((increment,) if has_impulse else ()),
                    *((outer,) if inner is not None else ()),
                    *((external,) if pulse is not None else ()),
                    *slice_xz,
                )
            )
        if c.checkpoint_every and (i % c.checkpoint_every == 0 or i == c.steps):
            _checkpoint(run.path, c, system, flow, last, _saved_basis(run.path))
    names = (
        "step",
        "u",
        "v",
        "a",
        *(("u_elastic",) if c.support_motion == "rotating" and not kinematics_only else ()),
        *(("peak_von_mises", "energy_density") if not kinematics_only else ()),
        "force",
        *(("increment_force",) if has_impulse else ()),
        *(("force_outer",) if inner is not None else ()),
        *(("force_pulse",) if pulse is not None else ()),
        "vorticity_y",
        "pressure",
        "nu_sgs",
    )
    if not kinematics_only:
        score["snapshot_peak_stress_Pa"] = score["peak_stress_Pa"]
        score["stress_samples"] = len(frames)
    if envelope is not None:
        extrema = envelope.write(run.path)
        score["envelope"] = extrema
        score["stress_samples"] = extrema["accepted_steps"]
        for key in ("peak_stress_Pa", "stress_step", "stress_cell_id"):
            score[key] = extrema[key]
    if projection is not None:
        np.savez_compressed(run.path / "harmonic-load.npz", **projection.result())
    axes = {} if dyn.solid.orientations is None else {"orientations": dyn.solid.orientations}
    np.savez_compressed(
        run.path / "fields.npz",
        points=mesh.points,
        cells=mesh.cells,
        volume=dyn.solid.volumes,
        material_ids=np.asarray([m.id for m in dyn.solid.materials]),
        **axes,
        node_ids=(np.arange(len(mesh.points)) if mesh.node_ids is None else mesh.node_ids),
        cell_ids=(np.arange(len(mesh.cells)) if mesh.cell_ids is None else mesh.cell_ids),
        faces=surface.faces,
        **wall_archive(surface),
        **{k: np.asarray(v) for k, v in zip(names, zip(*frames))},
    )
    if inner is not None:
        inner.write(run.path)
    if wake:
        wake.write(run.path)
    end = system.state
    write_vtu(
        run.path / "last.vtu",
        dyn.solid,
        end.u,
        velocity=end.v,
        force=last,
        computed=fields,
        kinematics_only=kinematics_only,
        body_axes=c.support_motion == "rotating",
        second_piola=second_piola,
    )
    if c.save_volume:
        np.savez_compressed(run.path / "flow.npz", origin=flow.origin, dx=flow.dx, **flow.fields())
    return score


def _saved_basis(path):
    with np.load(path / "modes.npz", allow_pickle=False) as data:
        return data["frequency"], data["shapes"]
