"""Fixed six-forwarder, four-lane illustration used in Figure 1."""
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
from src.core.ffcp_solver import Forwarder
from src.paths import OUTPUT

ROLE_COLOR = {"Large": "#2166ac", "Mid": "#4dac26", "Small": "#b2182b"}
# Every lane gets its own colour (its square + the arcs feeding it). Hubs use a
# saturated palette so the busy lanes stand out; niche lanes use a second
# palette. Both are chosen distinct from the blue/green/red role fills so arcs
# never read as nodes.
HUB_PALETTE = ["#E69F00", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
NICHE_PALETTE = ["#1b9e77", "#d95f02", "#7570b3", "#66a61e", "#e6ab02",
                 "#a6761d", "#666666", "#1f78b4", "#fb9a99", "#6a3d9a"]
HUB_MIN = 5  # a lane with >= HUB_MIN agents is drawn as a "hub"

plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "axes.titlesize": 10,
    "legend.fontsize": 7,
    "figure.dpi": 150,
    # keep text as real <text> elements in the SVG (not outlined paths) so it
    # stays editable in Inkscape / Illustrator
    "svg.fonttype": "none",
})



plt.rcParams["pdf.fonttype"] = 42

def save_figure(fig, filename):
    out = OUTPUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / filename, bbox_inches="tight", metadata={"CreationDate": None})

def lane_members(forwarders):
    """tradelane id -> set of agent indices operating on it.

    Lanes are inserted in sorted order so the dict key order (and hence the graph
    node order and every downstream layout) is independent of ``PYTHONHASHSEED``
    -- set iteration of the lane strings would otherwise vary across processes and
    make the figures non-reproducible."""
    tl = defaultdict(set)
    for i, fwd in enumerate(forwarders):
        for lane in sorted(set(fwd.shipments) | set(fwd.services)):
            tl[lane].add(i)
    return dict(tl)


def build_bipartite(forwarders):
    """Bipartite graph with ("a", i) agent nodes and ("l", lane) lane nodes."""
    tls = lane_members(forwarders)
    B = nx.Graph()
    B.add_nodes_from(("a", i) for i in range(len(forwarders)))
    for lane, members in tls.items():
        B.add_node(("l", lane))
        for i in members:
            B.add_edge(("a", i), ("l", lane))
    return B, tls


def lane_color_map(tls):
    """Assign every lane its own colour: hubs (>= HUB_MIN agents) from the hub
    palette, niche lanes from the niche palette. Lanes are ordered by size (then
    name) within each group so colours are deterministic. Returns (cmap, hubs,
    niches)."""
    hubs = sorted((l for l in tls if len(tls[l]) >= HUB_MIN),
                  key=lambda l: (-len(tls[l]), l))
    niches = sorted((l for l in tls if len(tls[l]) < HUB_MIN),
                    key=lambda l: (-len(tls[l]), l))
    cmap = {l: HUB_PALETTE[k % len(HUB_PALETTE)] for k, l in enumerate(hubs)}
    cmap.update({l: NICHE_PALETTE[k % len(NICHE_PALETTE)]
                 for k, l in enumerate(niches)})
    return cmap, hubs, niches


def edge_volume_map(forwarders):
    """(agent_idx, lane) -> total shipment volume the agent moves on that lane."""
    vol = {}
    for i, fwd in enumerate(forwarders):
        for lane, vols in fwd.shipments.items():
            vol[(i, lane)] = float(sum(vols))
    return vol


def draw_bipartite(ax, B, tls, roles, pos, forwarders, title=None,
                   label_lanes=True, vmax=None, agent_sizes=None,
                   agent_fontsize=8, lane_labels=None, lane_fontsize=6,
                   lane_label_inside=False, lane_size_mult=1.0,
                   agent_label_pos=None, edge_alpha=None):
    """Draw a laid-out bipartite agent-lane graph onto ``ax``.

    Every arc is coloured by the lane it connects to (each lane its own colour)
    and its width scales with the agent's shipment volume on that lane. Pass
    ``vmax`` to normalise widths against a shared maximum across figures (global
    normalisation); if ``None`` the per-panel maximum is used.

    ``edge_alpha`` sets the arc opacity; ``None`` keeps the default 0.8 (hub) /
    0.6 (niche), which stops dense figures turning into a solid mat but leaves
    each arc a washed-out version of its lane's colour. Pass ``1.0`` on sparse
    figures so an arc renders in exactly the colour of the square it feeds.

    ``agent_sizes`` optionally maps role name -> marker size (defaults to a
    uniform 175 for every agent). ``lane_labels`` optionally maps lane code ->
    display label (defaults to the lane code itself). ``lane_label_inside``
    centres the label on the lane square (like the agent labels) instead of the
    default white-backed box below it -- used by the compact schematic figure.
    ``lane_size_mult`` scales the lane-square marker area. ``agent_label_pos``
    moves the F# labels off their markers -- ``"above"`` or ``"right"`` -- so the
    label size stops being capped by the role-encoding circle radius (a Small
    circle cannot hold readable text); ``None`` centres them on the marker."""
    lcolor, _, _ = lane_color_map(tls)
    vol = edge_volume_map(forwarders)
    if vmax is None:
        vmax = max(vol.values()) if vol else 1.0

    for u, v in B.edges():
        lane = u[1] if u[0] == "l" else v[1]
        agent = u[1] if u[0] == "a" else v[1]
        is_hub = len(tls[lane]) >= HUB_MIN
        w = min(1.0, vol.get((agent, lane), 0.0) / vmax)  # 0..1 volume fraction
        lw = 0.5 + 3.3 * w
        a = edge_alpha if edge_alpha is not None else (0.8 if is_hub else 0.6)
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color=lcolor[lane], lw=lw, alpha=a,
                zorder=1, solid_capstyle="round")

    lane_nodes = [n for n in B if n[0] == "l"]
    lcolors = [lcolor[n[1]] for n in lane_nodes]
    lsizes = [lane_size_mult * (200 + 65 * len(tls[n[1]])) for n in lane_nodes]
    ax.scatter([pos[n][0] for n in lane_nodes], [pos[n][1] for n in lane_nodes],
               s=lsizes, c=lcolors, marker="s", edgecolors="white",
               linewidths=1.0, zorder=2)
    if label_lanes and lane_label_inside:
        # lane code centred on the square itself (like the agent labels).
        for n in lane_nodes:
            label = lane_labels[n[1]] if lane_labels else n[1]
            ax.text(pos[n][0], pos[n][1], label, ha="center", va="center",
                    fontsize=lane_fontsize, color="white", zorder=6)
    elif label_lanes:
        # lane code in a small white-backed box just below the square, so long
        # codes never overflow the marker onto the background (white-on-white).
        yspan = float(np.ptp([pos[n][1] for n in B])) or 1.0
        dy = 0.028 * yspan
        for n in lane_nodes:
            label = lane_labels[n[1]] if lane_labels else n[1]
            ax.annotate(label, (pos[n][0], pos[n][1] - dy), ha="center",
                        va="top", fontsize=lane_fontsize, color="black", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                  ec="none", alpha=0.75))

    agent_nodes = [n for n in B if n[0] == "a"]
    acolors = [ROLE_COLOR[roles[n[1]]] for n in agent_nodes]
    asizes = ([agent_sizes[roles[n[1]]] for n in agent_nodes] if agent_sizes
              else [175] * len(agent_nodes))
    ax.scatter([pos[n][0] for n in agent_nodes], [pos[n][1] for n in agent_nodes],
               s=asizes, c=acolors, marker="o", edgecolors="white", linewidths=0.8,
               zorder=4)
    if agent_label_pos is None:
        for n in agent_nodes:
            ax.text(pos[n][0], pos[n][1], f"F{n[1] + 1}", fontsize=agent_fontsize,
                    ha="center", va="center", color="white", zorder=5)
    else:
        # Offset in points, so the gap tracks each marker's own radius (scatter
        # sizes are areas in points^2) without any data-unit conversion.
        ux, uy, ha, va = {"above": (0.0, 1.0, "center", "bottom"),
                          "right": (1.0, 0.0, "left", "center")}[agent_label_pos]
        for n, size in zip(agent_nodes, asizes):
            gap = np.sqrt(size / np.pi) + 2.0
            ax.annotate(f"F{n[1] + 1}", pos[n], textcoords="offset points",
                        xytext=(ux * gap, uy * gap), ha=ha, va=va,
                        fontsize=agent_fontsize, color="#222222", zorder=5)
    if title:
        ax.set_title(title, fontsize=10)
    ax.margins(0.12)  # headroom so peripheral lane labels are not clipped
    ax.set_axis_off()


def build_schematic_scenario():
    """A tiny hand-built scenario for the paper's formulation figure: six
    forwarders (two Large, two Mid, two Small) meeting on one busy hub lane, two
    secondary lanes, and one niche lane. Small enough to read at a glance while
    illustrating the paper's key structural fact --- two agents affect each
    other's cost only when they share a lane. Volumes/rates are illustrative."""
    specs = {
        # name: (role, {lane: (shipment_volumes, (svc_cost, svc_boxes))})
        "F1": ("Large", {"HKG-LAX": ([28, 24, 20], (550, 3)),
                         "SIN-RTM": ([18, 12], (600, 2))}),
        "F2": ("Large", {"HKG-LAX": ([26, 22, 19], (560, 3)),
                         "SHA-LAX": ([17, 13], (610, 2))}),
        "F3": ("Mid",   {"HKG-LAX": ([16, 12], (900, 2)),
                         "SIN-RTM": ([14, 9], (950, 2))}),
        "F4": ("Mid",   {"HKG-LAX": ([15, 11], (910, 2)),
                         "SHA-LAX": ([13, 10], (940, 2))}),
        "F5": ("Small", {"HKG-LAX": ([10, 7], (1100, 1)),
                         "BKK-DXB": ([8, 5], (1150, 1))}),
        "F6": ("Small", {"SIN-RTM": ([9, 6], (1120, 1)),
                         "SHA-LAX": ([8, 7], (1130, 1)),
                         "BKK-DXB": ([7, 4], (1160, 1))}),
    }
    forwarders, roles = [], {}
    for idx, (name, (role, lanes)) in enumerate(specs.items()):
        fwd = Forwarder(name=name)
        for lane, (vols, (cost, boxes)) in lanes.items():
            fwd.add_shipments(lane, vols)
            fwd.add_service(lane, cost, boxes)
        forwarders.append(fwd)
        roles[idx] = role
    return forwarders, roles


def render_schematic(filename="fig_platform_schematic.pdf", figsize=(7.2, 2.2),
                     agent_label_pos="right"):
    """Render the small, flat agent-lane schematic for the formulation section.
    Cleaner than ``render_single``: no global-scale subtitle and a compact
    role-only legend, so it stays illustrative and space-efficient.

    Fonts are sized for the ~0.46 downscale this canvas takes when included at
    the paper's ``\\columnwidth``, hence the large-looking values here."""
    forwarders, roles = build_schematic_scenario()
    B, tls = build_bipartite(forwarders)
    n_ag = len(forwarders)
    print(f"{filename}: n={n_ag}, lanes={len(tls)}, "
          f"edges={B.number_of_edges()}")
    # Clean two-row bipartite layout (agents on top, lanes on the bottom), with a
    # one-pass barycentre ordering to keep crossings low --- clearer than a spring
    # layout for a small illustrative schematic, and genuinely "flat".
    lanes = sorted(tls, key=lambda l: (-len(tls[l]), l))
    span = max(len(lanes) - 1, 1)
    lane_x = {l: (i / span) * max(n_ag - 1, 1) for i, l in enumerate(lanes)}
    agent_lanes = {i: sorted(set(forwarders[i].shipments) | set(forwarders[i].services))
                   for i in range(n_ag)}
    bary = {i: float(np.mean([lane_x[l] for l in agent_lanes[i]])) for i in range(n_ag)}
    order = sorted(range(n_ag), key=lambda i: (bary[i], i))
    pos = {("a", i): (k, 1.0) for k, i in enumerate(order)}
    pos.update({("l", l): (lane_x[l], 0.0) for l in lanes})
    fig, ax = plt.subplots(figsize=figsize)
    # Agent circles scaled by role (Large > Mid > Small) and enlarged overall,
    # with generic L1, L2, ... lane labels in place of real lane codes, since
    # this schematic illustrates structure, not the actual scenario data.
    agent_sizes = {"Large": 1200, "Mid": 600, "Small": 350}
    lane_labels = {l: f"L{i + 1}" for i, l in enumerate(lanes)}
    draw_bipartite(ax, B, tls, roles, pos, forwarders, title=None,
                   agent_sizes=agent_sizes, agent_fontsize=16,
                   lane_labels=lane_labels, lane_fontsize=13,
                   lane_label_inside=True, lane_size_mult=2.0,
                   agent_label_pos=agent_label_pos, edge_alpha=1.0)
    # Markers are sized in points, so the shorter canvas leaves them too little
    # vertical data space and draw_bipartite's default margin clips them into
    # half-circles. Override it here rather than in draw_bipartite, whose default
    # still suits the taller connectivity figures.
    ax.margins(x=0.06, y=0.30)
    role_handles = [Line2D([0], [0], marker="o", color="w", label=r,
                           markerfacecolor=c, markersize=8)
                    for r, c in ROLE_COLOR.items()]
    role_handles.append(Line2D([0], [0], marker="s", color="w",
                               label="Trade Lane", markerfacecolor="#888888",
                               markersize=9))
    ax.legend(handles=role_handles, loc="upper center", ncol=4, frameon=False,
              fontsize=14, markerscale=2.0, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    save_figure(fig, filename)
    plt.close(fig)


if __name__ == "__main__":
    render_schematic()
